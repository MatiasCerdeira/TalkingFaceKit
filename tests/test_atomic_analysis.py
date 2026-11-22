import time
from pathlib import Path

import pytest

from talkingfacekit.io import analysis


class WindowsFileLock(PermissionError):
    winerror = 32


def test_atomic_json_retries_transient_windows_file_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "result.json"
    destination.write_text("previous", encoding="utf-8")
    original = Path.replace
    calls: list[Path] = []
    sleeps: list[float] = []

    def replace(source: Path, target: Path) -> Path:
        calls.append(source)
        if len(calls) < 3:
            assert destination.read_text(encoding="utf-8") == "previous"
            raise WindowsFileLock("file busy")
        return original(source, target)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    analysis._write_json({"complete": True}, destination, overwrite=True)
    assert sleeps == [0.01, 0.03]
    assert '"complete": true' in destination.read_text(encoding="utf-8")
    assert not list(tmp_path.glob(".result.json.*"))


@pytest.mark.parametrize("transient", [False, True])
def test_atomic_json_preserves_previous_file_when_replacement_remains_denied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transient: bool,
) -> None:
    destination = tmp_path / "result.json"
    destination.write_text("previous", encoding="utf-8")
    sleeps: list[float] = []

    def denied(source: Path, target: Path) -> Path:
        raise WindowsFileLock("locked") if transient else PermissionError("permanent denial")

    monkeypatch.setattr(Path, "replace", denied)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    with pytest.raises(PermissionError):
        analysis._write_json({"complete": True}, destination, overwrite=True)
    assert len(sleeps) == (5 if transient else 0)
    assert destination.read_text(encoding="utf-8") == "previous"
    assert not list(tmp_path.glob(".result.json.*"))
