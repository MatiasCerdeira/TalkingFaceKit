"""Persist and reload standalone GNM parameters in a pickle-free NPZ."""

import json
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from talkingfacekit.flame import FlameResult
from talkingfacekit.gnm import GNM_PARAMETER_FIELDS, GnmResult

_KIND = "talkingfacekit.gnm"
_SCHEMA_VERSION = 1
_TIMELINE_FIELDS = ("frame_indices", "timestamps_seconds", "estimated")


def write_gnm_archive(fitted: FlameResult, path: Path) -> None:
    """Write GNM-only coefficients and source alignment from a completed fit.

    Parameters
    ----------
    fitted
        Result from ``GnmHead.fit`` containing GNM extras and their provenance.
    path
        New archive path in an existing staging directory. The caller owns failure cleanup.
    """
    metadata = {
        "kind": _KIND,
        "schema_version": _SCHEMA_VERSION,
        "source": str(fitted.source.path),
        "source_sha256": fitted.source_sha256,
        "provenance": dict(fitted.provenance),
    }
    with path.open("xb") as output:
        np.savez_compressed(
            output,
            metadata=json.dumps(metadata),
            frame_indices=fitted.frame_indices,
            timestamps_seconds=fitted.timestamps_seconds,
            estimated=fitted.estimated,
            **{name: fitted.extras[name] for name in GNM_PARAMETER_FIELDS},
        )


def load_gnm_result(path: Path) -> GnmResult:
    """Load and validate a standalone archive without pickle or model assets.

    Parameters
    ----------
    path
        Versioned GNM archive written by :func:`write_gnm_archive`.

    Returns
    -------
    GnmResult
        Source-aligned parameters independent of the closed archive.

    Raises
    ------
    ValueError
        If the file fields, schema or numerical data are incompatible.
    """
    with np.load(path, allow_pickle=False) as archive:
        required = {"metadata", *_TIMELINE_FIELDS, *GNM_PARAMETER_FIELDS}
        if set(archive.files) != required or len(archive.files) != len(required):
            raise ValueError("invalid GNM archive fields")
        raw = archive["metadata"]
        if raw.shape != () or raw.dtype.kind != "U":
            raise ValueError("GNM metadata must be a Unicode JSON scalar")
        metadata = json.loads(raw.item())
        if (
            not isinstance(metadata, dict)
            or metadata.get("kind") != _KIND
            or type(metadata.get("schema_version")) is not int
            or metadata["schema_version"] != _SCHEMA_VERSION
            or not isinstance(metadata.get("source"), str)
            or not isinstance(metadata.get("source_sha256"), str)
            or not isinstance(metadata.get("provenance"), dict)
        ):
            raise ValueError("invalid GNM archive metadata")
        return GnmResult(
            source=Path(metadata["source"]),
            source_sha256=metadata["source_sha256"],
            frame_indices=cast(NDArray[np.int64], archive["frame_indices"]),
            timestamps_seconds=cast(NDArray[np.float64], archive["timestamps_seconds"]),
            estimated=cast(NDArray[np.bool_], archive["estimated"]),
            parameters={
                name: cast(NDArray[np.float32], archive[name]) for name in GNM_PARAMETER_FIELDS
            },
            provenance=metadata["provenance"],
        )
