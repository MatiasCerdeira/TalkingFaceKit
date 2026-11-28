"""Opt-in GNM fitting using local official assets and a saved FLAME/SMIRK result."""

import os
from pathlib import Path

import numpy as np
import pytest

from talkingfacekit.flame import FlameResult
from talkingfacekit.integrations.flame import FlameDecoder
from talkingfacekit.integrations.gnm import GnmHead

_VARIABLES = (
    "TALKINGFACEKIT_GNM_MODEL",
    "TALKINGFACEKIT_GNM_LANDMARKS",
    "TALKINGFACEKIT_FLAME_LANDMARK_EMBEDDING",
    "TALKINGFACEKIT_FLAME_MODEL",
    "TALKINGFACEKIT_FLAME_RESULT",
    "TALKINGFACEKIT_FLAME_SMIRK_EYELIDS",
)


@pytest.mark.skipif(
    not all(os.environ.get(name) for name in _VARIABLES),
    reason="set the TALKINGFACEKIT_GNM_* and TALKINGFACEKIT_FLAME_* asset variables",
)
def test_real_gnm_fit_follows_flame_landmarks_and_survives_reloading(tmp_path: Path) -> None:
    result = FlameResult.load(os.environ["TALKINGFACEKIT_FLAME_RESULT"])
    flame = FlameDecoder(
        os.environ["TALKINGFACEKIT_FLAME_MODEL"],
        smirk_eyelids=os.environ["TALKINGFACEKIT_FLAME_SMIRK_EYELIDS"],
        landmark_embedding=os.environ["TALKINGFACEKIT_FLAME_LANDMARK_EMBEDDING"],
    )
    gnm = GnmHead(
        os.environ["TALKINGFACEKIT_GNM_MODEL"], landmarks=os.environ["TALKINGFACEKIT_GNM_LANDMARKS"]
    )
    fitted = gnm.fit(result, flame.landmarks(flame.decode(result)))
    loaded = FlameResult.load(fitted.save(tmp_path / "gnm.npz"))
    for name, values in fitted.extras.items():
        np.testing.assert_array_equal(loaded.extras[name], values)
    mesh = gnm.decode(loaded)
    assert mesh.vertex_count == 17821
    assert mesh.triangle_count == 35324
    np.testing.assert_array_equal(mesh.frame_indices, result.frame_indices)
    np.testing.assert_array_equal(mesh.timestamps_seconds, result.timestamps_seconds)
    np.testing.assert_array_equal(mesh.detected, result.estimated)
    assert np.all(np.isfinite(mesh.vertices[mesh.detected]))
    assert np.all(np.isnan(mesh.vertices[~mesh.detected]))
    # Piers 20-25 s with the default regularization: median 2.74 mm, maximum 2.85 mm.
    rmse_meters = loaded.extras["gnm_landmark_rmse"][loaded.estimated]
    assert np.median(rmse_meters) < 0.0035
    coefficients = np.concatenate(
        (loaded.extras["gnm_identity"], loaded.extras["gnm_expression"]), axis=1
    )[loaded.estimated]
    assert np.abs(coefficients).max() < 3.5
