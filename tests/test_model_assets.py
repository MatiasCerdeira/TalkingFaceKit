from hashlib import sha256
from io import BytesIO
from pathlib import Path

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
