"""Rudimentary GNM Head v3.0 geometry in NumPy, without the official package or its frameworks.

The equations follow Google's Apache-2.0 GNM Head reference implementation (``google/GNM``
revision ``981a191ac4ecfca5ccf18fb9ce2dc90671af4c98``): linear identity and expression blend
shapes, identity-dependent joints, pose correctives and linear blend skinning. No upstream code,
weights or landmark files are bundled or imported; TensorFlow, JAX and PyTorch are not needed.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from talkingfacekit.flame import FlameResult
from talkingfacekit.integrations._flame_model import _rotation_matrices
from talkingfacekit.mesh import FaceMeshTrack

GNM_MODEL_VARIANT = "gnm-head-3.0"
GNM_LANDMARK_COUNT = 68
_REFERENCE = "google/GNM@981a191ac4ecfca5ccf18fb9ce2dc90671af4c98"
_MODEL_FIELDS = (
    "version",
    "variant",
    "template_vertex_positions",
    "template_joint_positions",
    "vertex_identity_basis",
    "joint_identity_basis",
    "expression_basis",
    "joint_parent_indices",
    "skinning_weights",
    "pose_correctives_regressor",
    "triangles",
)


@dataclass(frozen=True, slots=True)
class _GnmModel:
    """Validated float32 geometry; bases are flattened to ``(components, 3 * count)``."""

    template: NDArray[np.float32]
    identity_basis: NDArray[np.float32]
    expression_basis: NDArray[np.float32]
    joint_template: NDArray[np.float32]
    joint_identity_basis: NDArray[np.float32]
    parents: NDArray[np.int64]
    weights: NDArray[np.float32]
    correctives: NDArray[np.float32]
    triangles: NDArray[np.int32]


class GnmHead:
    """Load local GNM Head v3.0 assets once and evaluate stored GNM parameters as meshes.

    Parameters
    ----------
    model
        Explicit local ``gnm_head.npz`` from the official GNM Head v3.0 release. It is read with
        ``allow_pickle=False``; only the geometry fields are loaded and validated.
    landmarks
        Explicit local ``head_sparse_68.txt``: 68 rows of three vertex indices and three
        barycentric weights, in iBUG-68 order.

    Attributes
    ----------
    provenance
        Read-only text mapping with the model variant, asset hashes, numerical implementation
        and the upstream revision whose equations are reproduced.

    Notes
    -----
    Construction reads roughly 145 MB of float32 bases and never accesses the network. Geometry
    keeps native GNM units (meters) and axes (+Y up, +Z forward, +X toward the subject's left).
    The joints are neck (root), head and both eyes; GNM has no jaw joint, so mouth opening is
    part of the linear expression basis. This is CPU evaluation without gradients.
    """

    def __init__(self, model: str | Path, *, landmarks: str | Path) -> None:
        model_path = Path(model).expanduser()
        landmarks_path = Path(landmarks).expanduser()
        self._model = _load_model(model_path)
        self._landmark_vertices, self._landmark_weights = _load_landmarks(
            landmarks_path, self._model.template.shape[0]
        )
        self.provenance: Mapping[str, str] = MappingProxyType(
            {
                "model_variant": GNM_MODEL_VARIANT,
                "model_sha256": _sha256(model_path),
                "landmarks_sha256": _sha256(landmarks_path),
                "implementation": "talkingfacekit-gnm-numpy-v1",
                "reference": _REFERENCE,
            }
        )

    def decode(self, result: FlameResult, *, batch_size: int = 16) -> FaceMeshTrack:
        """Generate an aligned GNM mesh track from stored parameters, without inference.

        Parameters
        ----------
        result
            Complete interval carrying float32 extras ``gnm_identity`` ``(N, 253)``,
            ``gnm_expression`` ``(N, 383)``, ``gnm_rotations`` ``(N, 4, 3)`` axis-angle radians
            and ``gnm_translation`` ``(N, 3)`` meters, written for this exact model asset.
        batch_size
            Positive number of estimated frames per numerical batch, bounding intermediate
            memory. The returned mesh materializes all vertices of the interval.

        Returns
        -------
        FaceMeshTrack
            Float32 vertices in native GNM coordinates and meters, the shared int32 triangles
            (skin, eyes, teeth and tongue) and the copied source timeline and mask. Absent rows
            remain entirely NaN. No camera projection, smoothing or interpolation is applied.

        Raises
        ------
        ValueError
            If the parameters are missing, malformed or belong to a different model asset.
        """
        if not isinstance(result, FlameResult):
            raise TypeError("result must be a FlameResult")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        identity, expression, rotations, translation = self._stored_parameters(result)
        vertices = np.full(
            (result.frame_count, self._model.template.shape[0], 3), np.nan, dtype=np.float32
        )
        available = np.flatnonzero(result.estimated)
        for offset in range(0, available.size, batch_size):
            rows = available[offset : offset + batch_size]
            vertices[rows] = _evaluate(
                self._model, identity[rows], expression[rows], rotations[rows], translation[rows]
            )
        return FaceMeshTrack(
            topology=f"{GNM_MODEL_VARIANT}-sha256-{self.provenance['model_sha256']}",
            coordinate_system=(
                "GNM Head v3.0 native coordinates in meters (+Y up, +Z forward); stored root "
                "translation and joint rotations applied; no camera projection"
            ),
            frame_indices=result.frame_indices.copy(),
            timestamps_seconds=result.timestamps_seconds.copy(),
            vertices=vertices,
            triangles=self._model.triangles.copy(),
            detected=result.estimated.copy(),
        )

    def _stored_parameters(self, result: FlameResult) -> tuple[NDArray[np.float32], ...]:
        """Return validated identity, expression, rotation and translation extras."""
        model = self._model
        expected = {
            "gnm_identity": (model.identity_basis.shape[0],),
            "gnm_expression": (model.expression_basis.shape[0],),
            "gnm_rotations": (model.parents.size, 3),
            "gnm_translation": (3,),
        }
        missing = [name for name in expected if name not in result.extras]
        if missing:
            raise ValueError(f"result has no stored GNM parameters: missing {', '.join(missing)}")
        if result.provenance.get("gnm_model_sha256") != self.provenance["model_sha256"]:
            raise ValueError("stored GNM parameters were written for a different GNM model asset")
        values: list[NDArray[np.float32]] = []
        for name, components in expected.items():
            array = result.extras[name]
            shape = (result.frame_count, *components)
            if array.dtype != np.dtype(np.float32) or array.shape != shape:
                raise ValueError(f"{name} must be float32 with shape {shape}")
            values.append(array.astype(np.float32, copy=False))
        return tuple(values)


def _evaluate(
    model: _GnmModel,
    identity: NDArray[np.float32],
    expression: NDArray[np.float32],
    rotations: NDArray[np.float32],
    translation: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Evaluate a batch: blend shapes, correctives of all joints, kinematics and skinning."""
    count, joint_count = rotations.shape[:2]
    deltas = identity @ model.identity_basis + expression @ model.expression_basis
    vertices = model.template + deltas.reshape(count, -1, 3)
    joints = model.joint_template + (identity @ model.joint_identity_basis).reshape(
        count, joint_count, 3
    )
    matrices = _rotation_matrices(rotations)
    features = (matrices - np.eye(3, dtype=np.float32)).reshape(count, -1)
    vertices = vertices + (features @ model.correctives).reshape(count, -1, 3)

    transforms = np.zeros((count, joint_count, 4, 4), dtype=np.float32)
    transforms[:, :, 3, 3] = 1
    transforms[:, :, :3, :3] = matrices
    transforms[:, 0, :3, 3] = joints[:, 0] + translation
    for joint in range(1, joint_count):
        parent = int(model.parents[joint])
        transforms[:, joint, :3, 3] = joints[:, joint] - joints[:, parent]
        transforms[:, joint] = transforms[:, parent] @ transforms[:, joint]
    rotation = transforms[:, :, :3, :3]
    offset = transforms[:, :, :3, 3] - np.einsum("bjik,bjk->bji", rotation, joints)
    blended_rotation = np.einsum("jv,bjik->bvik", model.weights, rotation, optimize=True)
    blended_offset = np.einsum("jv,bji->bvi", model.weights, offset, optimize=True)
    posed = np.einsum("bvik,bvk->bvi", blended_rotation, vertices) + blended_offset
    return np.asarray(posed, dtype=np.float32)


def _load_model(path: Path) -> _GnmModel:
    """Read and validate the GNM geometry fields without pickle support."""
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise TypeError("GNM model must be an .npz archive")
    with archive:
        missing = sorted(set(_MODEL_FIELDS) - set(archive.files))
        if missing:
            raise ValueError(f"GNM model is missing required fields: {', '.join(missing)}")
        version, variant = _text(archive["version"]), _text(archive["variant"])
        if (version, variant) != ("3.0", "head"):
            raise ValueError(f"GNM model must be version 3.0 'head', got {version} '{variant}'")
        template = _floats(archive["template_vertex_positions"], "template_vertex_positions")
        identity = _floats(archive["vertex_identity_basis"], "vertex_identity_basis")
        expression = _floats(archive["expression_basis"], "expression_basis")
        joint_template = _floats(archive["template_joint_positions"], "template_joint_positions")
        joint_identity = _floats(archive["joint_identity_basis"], "joint_identity_basis")
        weights = _floats(archive["skinning_weights"], "skinning_weights")
        correctives = _floats(archive["pose_correctives_regressor"], "pose_correctives_regressor")
        parents = _integers(archive["joint_parent_indices"], "joint_parent_indices")
        triangles = _integers(archive["triangles"], "triangles")
    if template.ndim != 2 or template.shape[1] != 3 or template.shape[0] < 3:
        raise ValueError("GNM template must have shape (vertex_count, 3)")
    count = template.shape[0]
    if identity.ndim != 3 or identity.shape[1:] != (count, 3) or identity.shape[0] == 0:
        raise ValueError("GNM identity basis must have shape (identity_count, vertex_count, 3)")
    if expression.ndim != 3 or expression.shape[1:] != (count, 3) or expression.shape[0] == 0:
        raise ValueError("GNM expression basis must have shape (expression_count, vertex_count, 3)")
    joints = joint_template.shape[0]
    if joint_template.shape != (joints, 3) or joints == 0:
        raise ValueError("GNM joint template must have shape (joint_count, 3)")
    if joint_identity.shape != (identity.shape[0], joints, 3):
        raise ValueError(
            "GNM joint identity basis must have shape (identity_count, joint_count, 3)"
        )
    if (
        parents.shape != (joints,)
        or parents[0] not in (-1, 0)
        or any(not 0 <= parents[joint] < joint for joint in range(1, joints))
    ):
        raise ValueError("GNM joint parents must form a root-first tree")
    if (
        weights.shape != (joints, count)
        or np.any(weights < 0)
        or not np.allclose(weights.sum(axis=0), 1, atol=1e-4)
    ):
        raise ValueError("GNM skinning weights must be nonnegative (joint_count, vertex_count)")
    if correctives.shape != (9 * joints, 3 * count):
        raise ValueError("GNM pose correctives must have shape (9 * joint_count, 3 * vertex_count)")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.shape[0] == 0:
        raise ValueError("GNM triangles must have shape (triangle_count, 3)")
    if np.any(triangles < 0) or np.any(triangles >= count):
        raise ValueError("GNM triangles contain out-of-range vertex indices")
    if np.any(np.diff(np.sort(triangles, axis=1), axis=1) == 0):
        raise ValueError("GNM triangles must reference three distinct vertices")
    return _GnmModel(
        template=template,
        identity_basis=identity.reshape(identity.shape[0], -1),
        expression_basis=expression.reshape(expression.shape[0], -1),
        joint_template=joint_template,
        joint_identity_basis=joint_identity.reshape(identity.shape[0], -1),
        parents=parents,
        weights=weights,
        correctives=correctives,
        triangles=triangles.astype(np.int32),
    )


def _load_landmarks(path: Path, vertex_count: int) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """Read 68 barycentric landmark rows: three vertex indices interleaved with weights."""
    values = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if values.shape != (GNM_LANDMARK_COUNT, 6) or not np.all(np.isfinite(values)):
        raise ValueError("GNM landmarks must contain 68 finite rows of three index/weight pairs")
    indices, weights = values[:, 0::2], values[:, 1::2]
    if (
        np.any(indices != np.round(indices))
        or np.any(indices < 0)
        or np.any(indices >= vertex_count)
    ):
        raise ValueError("GNM landmark vertex indices must be integers inside the model")
    if np.any(weights < 0) or not np.allclose(weights.sum(axis=1), 1, atol=1e-2):
        raise ValueError("GNM landmark weights must be nonnegative and sum to one")
    return indices.astype(np.int64), weights.astype(np.float32)


def _floats(value: NDArray[np.generic], name: str) -> NDArray[np.float32]:
    if value.dtype.kind != "f":
        raise ValueError(f"GNM {name} must be a floating-point array")
    array = np.ascontiguousarray(value, dtype=np.float32)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"GNM {name} must contain only finite values")
    return array


def _integers(value: NDArray[np.generic], name: str) -> NDArray[np.int64]:
    if value.dtype.kind not in "iu":
        raise ValueError(f"GNM {name} must be an integer array")
    return np.asarray(value, dtype=np.int64)


def _text(value: NDArray[np.generic]) -> str:
    if value.dtype.kind != "U" or value.shape != ():
        raise ValueError("GNM version and variant must be Unicode scalars")
    return str(value.item())


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()
