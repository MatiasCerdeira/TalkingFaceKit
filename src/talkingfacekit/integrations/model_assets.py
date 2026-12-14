"""Resolve verified upstream weights for the default inference workflows."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from getpass import GetPassWarning, getpass
from hashlib import file_digest
from http.client import HTTPException
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryFile
from typing import IO
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from warnings import catch_warnings
from zipfile import BadZipFile, ZipFile


@dataclass(frozen=True, slots=True)
class ModelAsset:
    """Identify a pinned upstream binary and its optional payload opener."""

    local_path: Path
    url: str
    size: int
    sha256: str
    open_payload: Callable[[str], AbstractContextManager[IO[bytes]]] | None = None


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
_SMIRK_ASSETS_URL = "https://raw.githubusercontent.com/georgeretsi/smirk/c7de404c4389f073906a6db1adabf62efcea3f35/assets/"
SMIRK_LEFT_EYELID = ModelAsset(
    Path("models/smirk/l_eyelid.npy"),
    _SMIRK_ASSETS_URL + "l_eyelid.npy",
    120680,
    "fa50997166c2f884fbfc577d99fe8707966763fc3d83a1870bb786df6cc9410d",
)
SMIRK_RIGHT_EYELID = ModelAsset(
    Path("models/smirk/r_eyelid.npy"),
    _SMIRK_ASSETS_URL + "r_eyelid.npy",
    120680,
    "dd78776fed765be4468889dd7d5b54b4bf61c8efbb2869b5b91409ce798aad8d",
)


@contextmanager
def _open_flame2020(url: str) -> Iterator[IO[bytes]]:
    if not sys.stdin.isatty():
        raise OSError("Use an interactive terminal to sign in to FLAME or supply --model")
    print("Sign in with an account that has accepted https://flame.is.tue.mpg.de/modellicense.html")
    try:
        with catch_warnings(action="error", category=GetPassWarning):
            form = urlencode(
                {"username": input("FLAME email: "), "password": getpass("FLAME password: ")}
            )
    except (EOFError, GetPassWarning) as error:
        raise OSError("Could not read FLAME credentials securely in this terminal") from error
    with (
        TemporaryFile() as package,
        urlopen(Request(url, data=form.encode()), timeout=60) as response,
    ):
        copyfileobj(response, package)
        try:
            with ZipFile(package) as archive, archive.open("generic_model.pkl") as model:
                yield model
        except (BadZipFile, KeyError) as error:
            raise OSError(
                "Invalid FLAME2020 archive. Check the account and license acceptance"
            ) from error


FLAME2020 = ModelAsset(
    Path("models/flame2020/generic_model.pkl"),
    "https://download.is.tue.mpg.de/download.php?domain=flame&sfile=FLAME2020.zip&resume=1",
    53023716,
    "efcd14cc4a69f3a3d9af8ded80146b5b6b50df3bd74cf69108213b144eba725b",
    open_payload=_open_flame2020,
)


def resolve_smirk_assets(
    checkpoint: Path, landmarker: Path, *, config_dir: Path, offline: bool = False
) -> tuple[Path, Path]:
    """Resolve the pinned SMIRK assets for the default paths and preserve custom paths.

    Parameters
    ----------
    checkpoint, landmarker
        Checkpoint and Face Landmarker paths from the workflow settings.
    config_dir
        Directory against which the workflow's default model paths are defined.
    offline
        Require existing copies of the pinned assets.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        Checkpoint and Face Landmarker paths, in that order.

    Raises
    ------
    OSError
        If a pinned asset is unavailable or fails verification.
    """
    root = config_dir.resolve()
    if checkpoint.resolve() == root / SMIRK.local_path:
        checkpoint = require_model(SMIRK, offline=offline, local_path=checkpoint)
    if landmarker.resolve() == root / FACE_LANDMARKER.local_path:
        landmarker = require_model(FACE_LANDMARKER, offline=offline, local_path=landmarker)
    return checkpoint, landmarker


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
            opener = asset.open_payload
            payload = urlopen(asset.url, timeout=60) if opener is None else opener(asset.url)
            with payload as response:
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
