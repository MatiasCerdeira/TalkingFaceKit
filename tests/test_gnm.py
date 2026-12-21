from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from talkingfacekit.flame import FlameResult
from talkingfacekit.integrations import gnm as gnm_integration
from talkingfacekit.integrations.gnm import GnmHead
from talkingfacekit.metadata import VideoMetadata
from talkingfacekit.tracking.landmarks import FaceLandmarkTrack
from talkingfacekit.video import VideoSource

QUARTER_TURN_Z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)


def model_arrays() -> dict[str, NDArray[Any]]:
    rng = np.random.default_rng(7)
    weights = np.zeros((4, 70), dtype=np.float32)
    # Neck, head and eye vertex groups; the eyes are children of the head joint.
    weights[0, :20], weights[1, 20:60], weights[2, 60:65], weights[3, 65:] = 1, 1, 1, 1
    return {
        "version": np.array("3.0"),
        "variant": np.array("head"),
        "template_vertex_positions": rng.normal(scale=0.05, size=(70, 3)).astype(np.float32),
        "template_joint_positions": np.array(
            [[0, 0, 0], [0, 0.1, 0], [0.03, 0.2, 0.1], [-0.03, 0.2, 0.1]], dtype=np.float32
        ),
        "vertex_identity_basis": rng.normal(scale=0.01, size=(2, 70, 3)).astype(np.float32),
        "joint_identity_basis": rng.normal(scale=0.01, size=(2, 4, 3)).astype(np.float32),
        "expression_basis": rng.normal(scale=0.01, size=(2, 70, 3)).astype(np.float32),
        "joint_parent_indices": np.array([-1, 0, 1, 1], dtype=np.int32),
        "skinning_weights": weights,
        "pose_correctives_regressor": np.zeros((36, 210), dtype=np.float32),
        "triangles": np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32),
        "quad_uvs": np.zeros((1, 4, 2), dtype=np.float32),
    }


def landmark_rows() -> NDArray[np.float64]:
    rows = np.zeros((68, 6))
    rows[:, 0], rows[:, 2], rows[:, 4] = np.arange(68), np.arange(68) + 1, np.arange(68) + 2
    rows[:, 1] = 1
    return rows


def write_assets(
    tmp_path: Path,
    arrays: dict[str, NDArray[Any]] | None = None,
    rows: NDArray[np.float64] | None = None,
) -> tuple[Path, Path]:
    model, landmarks = tmp_path / "gnm_head.npz", tmp_path / "head_sparse_68.txt"
    np.savez(model, **(model_arrays() if arrays is None else arrays))
    np.savetxt(landmarks, landmark_rows() if rows is None else rows, fmt=["%d", "%.3f"] * 3)
    return model, landmarks


def load_head(tmp_path: Path, arrays: dict[str, NDArray[Any]] | None = None) -> GnmHead:
    model, landmarks = write_assets(tmp_path, arrays)
    return GnmHead(model, landmarks=landmarks)


def test_default_head_loads_bundled_assets_from_another_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    model, landmarks = write_assets(bundled)
    monkeypatch.setattr(gnm_integration, "_BUNDLED_ASSETS", bundled)
    monkeypatch.chdir(tmp_path)
    expected = GnmHead(model, landmarks=landmarks)
    assert GnmHead().provenance == expected.provenance


def flame_result(mask: NDArray[np.bool_]) -> FlameResult:
    def values(*shape: int) -> NDArray[np.float32]:
        array = np.zeros((mask.size, *shape), dtype=np.float32)
        array[~mask] = np.nan
        return array

    return FlameResult(
        source=VideoSource(
            Path("/not-required/source.mp4"), VideoMetadata(640, 480, 30, None, True)
        ),
        source_sha256="a" * 64,
        start_seconds=0,
        end_seconds=1,
        model_variant="flame-2020-generic",
        frame_indices=np.arange(10, 10 + mask.size, dtype=np.int64),
        timestamps_seconds=np.linspace(0.1, 0.9, mask.size, dtype=np.float64),
        estimated=mask,
        missing_reasons=tuple("" if valid else "face_landmarks_unavailable" for valid in mask),
        shape=values(2),
        expression=values(1),
        global_pose=values(3),
        jaw_pose=values(3),
        extras={},
        extra_conventions={},
        provenance={"backend": "synthetic", "checkpoint_sha256": "b" * 64},
    )


def with_parameters(
    head: GnmHead,
    *,
    identity: Any = 0,
    expression: Any = 0,
    rotations: Any = 0,
    translation: Any = 0,
    mask: NDArray[np.bool_] | None = None,
) -> FlameResult:
    mask = np.array([True, False, True]) if mask is None else mask
    result = flame_result(mask)
    extras: dict[str, NDArray[np.float32]] = {}
    for name, value, shape in (
        ("gnm_identity", identity, (2,)),
        ("gnm_expression", expression, (2,)),
        ("gnm_rotations", rotations, (4, 3)),
        ("gnm_translation", translation, (3,)),
    ):
        array = np.full((mask.size, *shape), np.nan, dtype=np.float32)
        array[mask] = value
        extras[name] = array
    return replace(
        result,
        extras=extras,
        extra_conventions={name: "synthetic GNM parameters" for name in extras},
        provenance={**result.provenance, "gnm_model_sha256": head.provenance["model_sha256"]},
    )


def bind_pose(identity: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    arrays = model_arrays()
    vertices = arrays["template_vertex_positions"] + np.einsum(
        "i,ivc->vc", identity, arrays["vertex_identity_basis"]
    )
    joints = arrays["template_joint_positions"] + np.einsum(
        "i,ijc->jc", identity, arrays["joint_identity_basis"]
    )
    return vertices, joints


def test_neutral_parameters_reproduce_template_and_keep_absences(tmp_path: Path) -> None:
    head = load_head(tmp_path)
    result = with_parameters(head)
    mesh = head.decode(result)
    template = model_arrays()["template_vertex_positions"]
    np.testing.assert_allclose(mesh.vertices[0], template, atol=1e-7)
    np.testing.assert_allclose(mesh.vertices[2], template, atol=1e-7)
    assert np.all(np.isnan(mesh.vertices[1]))
    np.testing.assert_array_equal(mesh.frame_indices, result.frame_indices)
    np.testing.assert_array_equal(mesh.timestamps_seconds, result.timestamps_seconds)
    np.testing.assert_array_equal(mesh.detected, result.estimated)
    assert not np.shares_memory(mesh.frame_indices, result.frame_indices)
    assert mesh.triangles.dtype == np.int32
    assert head.provenance["model_sha256"] in mesh.topology
    assert head.provenance["model_variant"] == "gnm-head-3.0"


def test_identity_and_expression_bases_are_linear_offsets(tmp_path: Path) -> None:
    head = load_head(tmp_path)
    arrays = model_arrays()
    mesh = head.decode(with_parameters(head, identity=[2.0, -1.0], expression=[0.5, 3.0]))
    expected = (
        arrays["template_vertex_positions"]
        + np.einsum("i,ivc->vc", [2.0, -1.0], arrays["vertex_identity_basis"])
        + np.einsum("i,ivc->vc", [0.5, 3.0], arrays["expression_basis"])
    )
    np.testing.assert_allclose(mesh.vertices[0], expected, atol=1e-6)


def test_root_rotation_and_translation_move_the_head_rigidly_about_the_neck(
    tmp_path: Path,
) -> None:
    head = load_head(tmp_path)
    identity = np.array([1.5, -0.5])
    rotations = np.zeros((4, 3))
    rotations[0, 2] = np.pi / 2
    translation = np.array([0.01, -0.02, 0.03])
    mesh = head.decode(
        with_parameters(head, identity=identity, rotations=rotations, translation=translation)
    )
    vertices, joints = bind_pose(identity)
    expected = (vertices - joints[0]) @ QUARTER_TURN_Z.T + joints[0] + translation
    np.testing.assert_allclose(mesh.vertices[0], expected, atol=1e-6)


def test_head_rotation_follows_identity_dependent_joints_and_hierarchy(tmp_path: Path) -> None:
    head = load_head(tmp_path)
    identity = np.array([-2.0, 1.0])
    rotations = np.zeros((4, 3))
    rotations[1, 2] = np.pi / 2
    mesh = head.decode(with_parameters(head, identity=identity, rotations=rotations))
    vertices, joints = bind_pose(identity)
    np.testing.assert_allclose(mesh.vertices[0, :20], vertices[:20], atol=1e-6)
    # Head and eye vertices rotate about the shifted head joint; eyes inherit the head pose.
    expected = (vertices[20:] - joints[1]) @ QUARTER_TURN_Z.T + joints[1]
    np.testing.assert_allclose(mesh.vertices[0, 20:], expected, atol=1e-6)


def test_pose_correctives_include_root_rotation_features(tmp_path: Path) -> None:
    arrays = model_arrays()
    # Root feature R[0, 0] - 1 displaces vertex 0 along x before skinning.
    arrays["pose_correctives_regressor"][0, 0] = 0.5
    head = load_head(tmp_path, arrays)
    rotations = np.zeros((4, 3))
    rotations[0, 2] = np.pi / 2
    mesh = head.decode(with_parameters(head, rotations=rotations))
    corrected = arrays["template_vertex_positions"][0] + [-0.5, 0, 0]
    np.testing.assert_allclose(mesh.vertices[0, 0], QUARTER_TURN_Z @ corrected, atol=1e-6)


def test_batch_size_and_all_absent_results_keep_the_source_timeline(tmp_path: Path) -> None:
    head = load_head(tmp_path)
    result = with_parameters(head, identity=[1.0, 2.0], expression=[-1.0, 0.5])
    np.testing.assert_array_equal(
        head.decode(result, batch_size=1).vertices, head.decode(result, batch_size=16).vertices
    )
    mesh = head.decode(with_parameters(head, mask=np.zeros(3, dtype=np.bool_)))
    assert mesh.frame_count == 3
    assert np.all(np.isnan(mesh.vertices))


@pytest.mark.parametrize(
    "problem", ["missing", "foreign_model", "shape", "batch_zero", "batch_bool"]
)
def test_decode_rejects_missing_or_foreign_parameters(tmp_path: Path, problem: str) -> None:
    head = load_head(tmp_path)
    result = with_parameters(head)
    kwargs: dict[str, Any] = {}
    if problem == "missing":
        result = flame_result(result.estimated)
    elif problem == "foreign_model":
        result = replace(result, provenance={**result.provenance, "gnm_model_sha256": "c" * 64})
    elif problem == "shape":
        extras = dict(result.extras)
        extras["gnm_identity"] = np.full((3, 5), np.nan, dtype=np.float32)
        extras["gnm_identity"][result.estimated] = 0
        result = replace(result, extras=extras)
    else:
        kwargs["batch_size"] = 0 if problem == "batch_zero" else True
    with pytest.raises((TypeError, ValueError)):
        head.decode(result, **kwargs)


@pytest.mark.parametrize(
    "problem",
    [
        "missing_field",
        "version",
        "variant",
        "template_shape",
        "nonfinite",
        "integer_basis",
        "parents",
        "weights",
        "correctives",
        "triangles",
        "object_array",
    ],
)
def test_model_asset_is_validated_without_pickle(tmp_path: Path, problem: str) -> None:
    arrays = model_arrays()
    if problem == "missing_field":
        del arrays["triangles"]
    elif problem == "version":
        arrays["version"] = np.array("2.0")
    elif problem == "variant":
        arrays["variant"] = np.array("hand")
    elif problem == "template_shape":
        arrays["template_vertex_positions"] = arrays["template_vertex_positions"][:, :2]
    elif problem == "nonfinite":
        arrays["expression_basis"][0, 0, 0] = np.inf
    elif problem == "integer_basis":
        arrays["vertex_identity_basis"] = np.zeros((2, 70, 3), dtype=np.int32)
    elif problem == "parents":
        arrays["joint_parent_indices"] = np.array([-1, 2, 1, 1], dtype=np.int32)
    elif problem == "weights":
        arrays["skinning_weights"][0, 0] = 0
    elif problem == "correctives":
        arrays["pose_correctives_regressor"] = np.zeros((27, 210), dtype=np.float32)
    elif problem == "triangles":
        arrays["triangles"][0, 0] = 70
    else:
        arrays["triangles"] = np.array([[0, 1, 2]], dtype=object)
    with pytest.raises(ValueError):
        load_head(tmp_path, arrays)


@pytest.mark.parametrize("problem", ["count", "index", "fractional_index", "weights"])
def test_landmark_asset_is_validated(tmp_path: Path, problem: str) -> None:
    rows = landmark_rows()
    if problem == "count":
        rows = rows[:67]
    elif problem == "index":
        rows[5, 2] = 70
    elif problem == "fractional_index":
        rows[5, 0] = 1.5
    else:
        rows[5, 1] = 0.5
    model, landmarks = write_assets(tmp_path, rows=rows)
    if problem == "fractional_index":
        np.savetxt(landmarks, rows, fmt="%.3f")
    with pytest.raises(ValueError):
        GnmHead(model, landmarks=landmarks)


def gnm_landmarks(head: GnmHead, result: FlameResult) -> FaceLandmarkTrack:
    mesh = head.decode(result)
    # The synthetic landmark rows select vertices 0..67 with unit weight.
    return FaceLandmarkTrack(
        tracker_name="synthetic",
        tracker_version=None,
        topology="ibug-68-synthetic",
        coordinate_system="synthetic meters",
        frame_indices=mesh.frame_indices,
        timestamps_seconds=mesh.timestamps_seconds,
        landmarks=np.ascontiguousarray(mesh.vertices[:, :68]),
        detected=mesh.detected,
    )


def posed_truth(head: GnmHead) -> FlameResult:
    axis = np.array([0.3, -0.8, 0.5])
    rotations = np.zeros((4, 3))
    rotations[0] = axis / np.linalg.norm(axis) * np.deg2rad(20)
    return with_parameters(
        head,
        identity=[1.2, -0.7],
        expression=[0.4, 1.5],
        rotations=rotations,
        translation=[0.01, -0.02, 0.03],
    )


def test_fit_recovers_synthetic_pose_coefficients_and_root_correctives(tmp_path: Path) -> None:
    arrays = model_arrays()
    arrays["pose_correctives_regressor"][:9] = np.random.default_rng(3).normal(
        scale=0.002, size=(9, 210)
    )
    head = load_head(tmp_path, arrays)
    truth = posed_truth(head)
    fitted = head.fit(
        flame_result(truth.estimated), gnm_landmarks(head, truth), regularization=1e-9
    )
    rows = truth.estimated
    for name, tolerance in (
        ("gnm_rotations", 1e-5),
        ("gnm_translation", 1e-6),
        ("gnm_identity", 1e-4),
        ("gnm_expression", 1e-4),
    ):
        np.testing.assert_allclose(
            fitted.extras[name][rows], truth.extras[name][rows], atol=tolerance
        )
    assert np.all(fitted.extras["gnm_landmark_rmse"][rows] < 1e-6)
    for values in fitted.extras.values():
        assert values.dtype == np.float32 and np.all(np.isnan(values[~rows]))
    np.testing.assert_allclose(
        head.decode(fitted).vertices, head.decode(truth).vertices, atol=1e-5, equal_nan=True
    )


def test_fit_keeps_the_result_and_records_gnm_provenance(tmp_path: Path) -> None:
    head = load_head(tmp_path)
    truth = posed_truth(head)
    eyelids = np.full((3, 2), np.nan, dtype=np.float32)
    eyelids[truth.estimated] = 0.5
    base = replace(
        flame_result(truth.estimated),
        extras={"smirk_eyelids": eyelids},
        extra_conventions={"smirk_eyelids": "synthetic eyelids"},
    )
    target = gnm_landmarks(head, truth)
    fitted = head.fit(base, target)
    assert fitted.extras["smirk_eyelids"] is eyelids
    assert fitted.shape is base.shape and fitted.frame_indices is base.frame_indices
    assert set(fitted.extras) == {
        "smirk_eyelids",
        "gnm_identity",
        "gnm_expression",
        "gnm_rotations",
        "gnm_translation",
        "gnm_landmark_rmse",
    }
    assert fitted.extras["gnm_rotations"].shape == (3, 4, 3)
    np.testing.assert_array_equal(fitted.extras["gnm_rotations"][truth.estimated, 1:], 0)
    assert fitted.extras["gnm_landmark_rmse"].shape == (3, 1)
    assert fitted.provenance["gnm_model_sha256"] == head.provenance["model_sha256"]
    assert fitted.provenance["gnm_landmarks_sha256"] == head.provenance["landmarks_sha256"]
    assert fitted.provenance["gnm_target_landmarks"] == target.topology
    assert "regularization=3" in fitted.provenance["gnm_fit"]
    assert fitted.provenance["backend"] == "synthetic"


@pytest.mark.parametrize(
    "problem", ["count", "timeline", "mask", "already_fitted", "zero", "nan", "bool"]
)
def test_fit_rejects_incompatible_inputs(tmp_path: Path, problem: str) -> None:
    head = load_head(tmp_path)
    truth = posed_truth(head)
    base, target = flame_result(truth.estimated), gnm_landmarks(head, truth)
    kwargs: dict[str, Any] = {}
    if problem == "count":
        target = replace(target, landmarks=np.ascontiguousarray(target.landmarks[:, :67]))
    elif problem == "timeline":
        target = replace(target, timestamps_seconds=target.timestamps_seconds + 0.001)
    elif problem == "mask":
        base = flame_result(np.ones(3, dtype=np.bool_))
    elif problem == "already_fitted":
        base = truth
    else:
        kwargs["regularization"] = {"zero": 0.0, "nan": float("nan"), "bool": True}[problem]
    with pytest.raises(ValueError):
        head.fit(base, target, **kwargs)


def test_fitted_parameters_survive_saving_and_loading(tmp_path: Path) -> None:
    head = load_head(tmp_path)
    truth = posed_truth(head)
    fitted = head.fit(flame_result(truth.estimated), gnm_landmarks(head, truth))
    loaded = FlameResult.load(fitted.save(tmp_path / "fitted.npz"))
    for name, values in fitted.extras.items():
        np.testing.assert_array_equal(loaded.extras[name], values)
    assert dict(loaded.provenance) == dict(fitted.provenance)
    assert dict(loaded.extra_conventions) == dict(fitted.extra_conventions)
    np.testing.assert_array_equal(head.decode(loaded).vertices, head.decode(fitted).vertices)


def test_fit_keeps_entirely_absent_intervals_absent(tmp_path: Path) -> None:
    head = load_head(tmp_path)
    truth = with_parameters(head, mask=np.zeros(3, dtype=np.bool_))
    fitted = head.fit(flame_result(truth.estimated), gnm_landmarks(head, truth))
    assert all(np.all(np.isnan(values)) for values in fitted.extras.values())
    assert np.all(np.isnan(head.decode(fitted).vertices))
