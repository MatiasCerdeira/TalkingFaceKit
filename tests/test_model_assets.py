import sys
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs
from urllib.request import Request
from zipfile import ZipFile

import pytest

from talkingfacekit.integrations import model_assets


def test_only_verified_model_is_published_and_reused_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"test weights"
    cache = tmp_path / "cache"
    model = model_assets.ModelAsset(
        tmp_path / "source" / "model.bin",
        "https://example.test/model",
        len(payload),
        sha256(payload).hexdigest(),
    )
    monkeypatch.setenv("TALKINGFACEKIT_MODEL_CACHE", str(cache))
    monkeypatch.delenv("TALKINGFACEKIT_OFFLINE", raising=False)
    with pytest.raises(FileNotFoundError, match="Offline mode"):
        model_assets.require_model(model, offline=True)

    monkeypatch.setattr(model_assets, "urlopen", lambda *a, **kw: BytesIO(b"x" * len(payload)))
    with pytest.raises(OSError, match="SHA-256"):
        model_assets.require_model(model)
    assert not any(path.is_file() for path in cache.rglob("*"))

    monkeypatch.setattr(model_assets, "urlopen", lambda *a, **kw: BytesIO(payload))
    path = model_assets.require_model(model)
    assert path.read_bytes() == payload
    monkeypatch.setattr(model_assets, "urlopen", lambda *a, **kw: pytest.fail("network"))
    assert model_assets.require_model(model, offline=True) == path


def test_flame2020_download_authenticates_and_caches_only_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"test FLAME model"
    archive = BytesIO()
    with ZipFile(archive, "w") as package:
        package.writestr("generic_model.pkl", payload)
        package.writestr("female_model.pkl", b"unused")
    model = replace(
        model_assets.FLAME2020,
        local_path=tmp_path / "generic_model.pkl",
        size=len(payload),
        sha256=sha256(payload).hexdigest(),
    )
    cache = tmp_path / "cache"
    monkeypatch.setenv("TALKINGFACEKIT_MODEL_CACHE", str(cache))
    monkeypatch.delenv("TALKINGFACEKIT_OFFLINE", raising=False)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda _: "reader@example.test")
    monkeypatch.setattr(model_assets, "getpass", lambda _: "fake&password")

    def download(request: Request, *, timeout: int) -> BytesIO:
        assert request.full_url == model.url and request.get_method() == "POST"
        assert isinstance(request.data, bytes)
        assert parse_qs(request.data.decode()) == {
            "username": ["reader@example.test"],
            "password": ["fake&password"],
        }
        return BytesIO(archive.getvalue())

    monkeypatch.setattr(model_assets, "urlopen", lambda *a, **kw: BytesIO(b"Sign in to FLAME"))
    with pytest.raises(OSError, match="Invalid FLAME2020 archive"):
        model_assets.require_model(model)
    assert not any(file.is_file() for file in cache.rglob("*"))

    monkeypatch.setattr(model_assets, "urlopen", download)
    path = model_assets.require_model(model)
    assert path.read_bytes() == payload
    assert [file for file in cache.rglob("*") if file.is_file()] == [path]
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("unexpected sign-in"))
    assert model_assets.require_model(model) == path
