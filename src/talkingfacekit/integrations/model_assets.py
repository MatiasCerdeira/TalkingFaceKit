"""Resolve verified upstream weights for the default inference workflows."""

from __future__ import annotations

import os
from dataclasses import dataclass
from hashlib import file_digest
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


@dataclass(frozen=True, slots=True)
class ModelAsset:
    """Identify one upstream binary by repository path, URL, size and SHA-256."""

    local_path: Path
    url: str
    size: int
    sha256: str


SMIRK = ModelAsset(
    Path("models/smirk/SMIRK_em1.pt"),
    "https://drive.usercontent.google.com/download?"
    "id=1T65uEd9dVLHgVw5KiUYL66NUee-MCzoE&export=download&confirm=t",
    140495895,
    "26b234e3cc31a5de226bcba4321bb5d7343a2ad48234c028b57a1c2f8c2d22d0",
)
FACE_LANDMARKER = ModelAsset(
    Path("models/face_landmarker.task"),
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task",
    3758596,
    "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
)
SYNCNET = ModelAsset(
    Path("models/syncnet_v2.model"),
    "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model",
    54573114,
    "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442",
)


def require_model(
    asset: ModelAsset, *, offline: bool = False, local_path: Path | None = None
) -> Path:
    """Return a verified default model, downloading it only when needed.

    Parameters
    ----------
    asset
        Release binary with its expected size and digest.
    offline
        Require a preexisting copy. The ``TALKINGFACEKIT_OFFLINE`` environment variable also
        disables downloads.
    local_path
        Optional checkout-relative or absolute location to check before the user cache.

    Returns
    -------
    pathlib.Path
        Verified file from the checkout or the user cache.

    Raises
    ------
    OSError
        If the file cannot be obtained or its content differs from the pinned release.
    """
    local = asset.local_path if local_path is None else local_path
    if _matches(local, asset):
        return local.resolve()
    configured = os.environ.get("TALKINGFACEKIT_MODEL_CACHE")
    platform_cache = os.environ.get("XDG_CACHE_HOME") or os.environ.get("LOCALAPPDATA")
    cache = (
        Path(configured).expanduser()
        if configured
        else (Path(platform_cache) if platform_cache else Path.home() / ".cache") / "talkingfacekit"
    )
    destination = cache / asset.sha256[:16] / asset.local_path.name
    if _matches(destination, asset):
        return destination
    if offline or os.environ.get("TALKINGFACEKIT_OFFLINE", "").lower() in {"1", "yes", "true"}:
        raise FileNotFoundError(f"Offline mode: no verified {asset.local_path.name} in {cache}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
            temporary = Path(output.name)
            with urlopen(asset.url, timeout=60) as response:
                remaining = asset.size
                while remaining:
                    block = response.read(min(remaining, 1024 * 1024))
                    if not block:
                        break
                    output.write(block)
                    remaining -= len(block)
                if remaining or response.read(1):
                    raise OSError("unexpected response size")
        if not _matches(temporary, asset):
            raise OSError("SHA-256 does not match the pinned release")
        temporary.replace(destination)
    except (OSError, HTTPException) as error:
        raise OSError(
            f"Could not obtain {asset.local_path.name} from {asset.url}: {error}"
        ) from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def _matches(path: Path, asset: ModelAsset) -> bool:
    if not path.is_file() or path.stat().st_size != asset.size:
        return False
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == asset.sha256
