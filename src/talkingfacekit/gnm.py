"""Standalone GNM parameter results on a source-video timeline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from talkingfacekit.flame import _text_mapping, _validate_estimated_rows, _validate_sha256

GNM_PARAMETER_FIELDS = (
    "gnm_identity",
    "gnm_expression",
    "gnm_rotations",
    "gnm_translation",
    "gnm_landmark_rmse",
)


@dataclass(frozen=True, slots=True, eq=False)
class GnmResult:
    """Keep GNM parameters and their provenance independently of FLAME coefficients.

    Attributes
    ----------
    source, source_sha256
        Original video path and content hash recorded at extraction time.
    frame_indices, timestamps_seconds, estimated
        Source decode indices, presentation timestamps in seconds, and the validity mask.
    parameters
        Per-frame float32 arrays for identity, expression, axis-angle joint rotations in
        radians, translation in meters, and landmark RMSE in meters. Missing rows are NaN.
    provenance
        Model asset hashes and fitting metadata, including the source estimator.
    """

    source: Path
    source_sha256: str
    frame_indices: NDArray[np.int64]
    timestamps_seconds: NDArray[np.float64]
    estimated: NDArray[np.bool_]
    parameters: Mapping[str, NDArray[np.float32]]
    provenance: Mapping[str, str]

    def __post_init__(self) -> None:
        """Validate the source, timeline, coefficient fields and absence mask."""
        _validate_sha256(self.source_sha256, "source_sha256")
        count = self.frame_count
        for name, timeline, dtype in (
            ("frame_indices", self.frame_indices, np.int64),
            ("timestamps_seconds", self.timestamps_seconds, np.float64),
            ("estimated", self.estimated, np.bool_),
        ):
            if timeline.shape != (count,) or not count or timeline.dtype != np.dtype(dtype):
                raise ValueError(f"invalid GNM timeline field: {name}")
        if np.any(self.frame_indices < 0) or np.any(np.diff(self.frame_indices) <= 0):
            raise ValueError("GNM frame indices must be non-negative and strictly increasing")
        times = self.timestamps_seconds
        if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
            raise ValueError("GNM timestamps must be finite and strictly increasing")
        if set(self.parameters) != set(GNM_PARAMETER_FIELDS):
            raise ValueError("invalid GNM parameter fields")
        for name, values in self.parameters.items():
            dimensions = 3 if name == "gnm_rotations" else 2
            if (
                values.dtype != np.dtype(np.float32)
                or values.ndim != dimensions
                or values.shape[0] != count
                or not all(values.shape)
            ):
                raise ValueError(f"invalid GNM parameter array: {name}")
            _validate_estimated_rows(values, self.estimated, name)
        if (
            self.parameters["gnm_rotations"].shape[-1] != 3
            or self.parameters["gnm_translation"].shape[-1] != 3
            or self.parameters["gnm_landmark_rmse"].shape[-1] != 1
        ):
            raise ValueError("invalid GNM pose or landmark RMSE dimensions")
        provenance = _text_mapping(self.provenance, "provenance")
        _validate_sha256(provenance.get("gnm_model_sha256", ""), "gnm_model_sha256")
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))
        object.__setattr__(self, "provenance", MappingProxyType(provenance))

    @property
    def frame_count(self) -> int:
        """Number of rows, including missing estimates."""
        return int(self.frame_indices.size)

    @classmethod
    def load(cls, path: str | Path) -> GnmResult:
        """Read a standalone NPZ without opening source video or model assets.

        Parameters
        ----------
        path
            GNM parameter archive written by the dataset exporter.

        Returns
        -------
        GnmResult
            Validated parameters and source timeline, ready for ``GnmHead.decode``.
        """
        from talkingfacekit.io.gnm import load_gnm_result

        return load_gnm_result(Path(path))
