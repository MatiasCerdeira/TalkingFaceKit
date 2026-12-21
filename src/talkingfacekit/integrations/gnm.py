"""Rudimentary GNM Head v3.0 geometry and landmark fitting in NumPy, without the official package.

The equations follow Google's Apache-2.0 GNM Head reference implementation (``google/GNM``
revision ``981a191ac4ecfca5ccf18fb9ce2dc90671af4c98``): linear identity and expression blend
shapes, identity-dependent joints, pose correctives and linear blend skinning. No upstream code is imported; official model weights and landmarks are bundled under
Apache-2.0. TensorFlow, JAX and PyTorch are not needed.
GNM has no image estimator: parameters are fitted to existing 3D landmarks, such as the static
68 iBUG points of a FLAME/SMIRK reconstruction.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import file_digest
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from talkingfacekit.flame import FlameResult
from talkingfacekit.gnm import GnmResult
from talkingfacekit.integrations._flame_model import _rotation_matrices
from talkingfacekit.mesh import FaceMeshTrack
from talkingfacekit.tracking.landmarks import FaceLandmarkTrack

GNM_MODEL_VARIANT = "gnm-head-3.0"
GNM_LANDMARK_COUNT = 68
DEFAULT_REGULARIZATION = 3.0
_FIT_ITERATIONS = 10
_BUNDLED_ASSETS = Path(__file__).resolve().parent / "gnm_assets"
_REFERENCE = "google/GNM@981a191ac4ecfca5ccf18fb9ce2dc90671af4c98"
_EXTRA_CONVENTIONS = {
    "gnm_identity": (
        "GNM Head v3.0 identity coefficients (170 head, 3 eye, 80 teeth), ridge-fitted per frame "
        "to 68 target landmarks; components without landmark influence stay near 0, unobserved"
    ),
    "gnm_expression": (
        "GNM Head v3.0 expression coefficients (eye regions, lower face, tongue, pupils), "
        "ridge-fitted per frame; tongue and pupil components are unobserved"
    ),
    "gnm_rotations": (
        "GNM axis-angle joint rotations in radians for neck, head, left_eye, right_eye; neck is "
        "the rigid alignment to the target landmark frame; other rows are 0, not estimated"
    ),
    "gnm_translation": (
        "GNM root translation in meters placing the head in the target landmark coordinate frame"
    ),
    "gnm_landmark_rmse": (
        "Root-mean-square 3D distance in meters between fitted GNM and target landmarks over 68 "
        "points; agreement with the target reconstruction, not accuracy"
    ),
}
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


@dataclass(frozen=True, slots=True)
class _LandmarkOperator:
    """Float64 bind-pose landmark model: ``template + basis @ coefficients + correctives``."""

    template: NDArray[np.float64]
    basis: NDArray[np.float64]
    root_correctives: NDArray[np.float64]
    root_joint: NDArray[np.float64]
    root_joint_basis: NDArray[np.float64]


class GnmHead:
    """Load GNM Head v3.0 assets once and evaluate stored GNM parameters as meshes.

    Parameters
    ----------
    model
        Local ``gnm_head.npz`` from the official GNM Head v3.0 release, or the bundled
        model when omitted. It is read with
        ``allow_pickle=False``; only the geometry fields are loaded and validated.
    landmarks
        Optional local ``head_sparse_68.txt``: 68 rows of three vertex indices and three
        barycentric weights, in iBUG-68 order. Required for fitting and optional for decoding.
        Defaults to the bundled landmarks when no model path is supplied.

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

    def __init__(
        self, model: str | Path | None = None, *, landmarks: str | Path | None = None
    ) -> None:
        if model is None:
            model = _BUNDLED_ASSETS / "gnm_head.npz"
            if landmarks is None:
                landmarks = _BUNDLED_ASSETS / "head_sparse_68.txt"
        model_path = Path(model).expanduser()
        self._model = _load_model(model_path)
        self._landmarks: _LandmarkOperator | None = None
        provenance = {
            "model_variant": GNM_MODEL_VARIANT,
            "model_sha256": _sha256(model_path),
            "implementation": "talkingfacekit-gnm-numpy-v1",
            "reference": _REFERENCE,
        }
        if landmarks is not None:
            landmarks_path = Path(landmarks).expanduser()
            self._landmarks = _landmark_operator(
                self._model, *_load_landmarks(landmarks_path, self._model.template.shape[0])
            )
            provenance["landmarks_sha256"] = _sha256(landmarks_path)
        self.provenance: Mapping[str, str] = MappingProxyType(provenance)

    def fit(
        self,
        result: FlameResult,
        landmarks: FaceLandmarkTrack,
        *,
        regularization: float = DEFAULT_REGULARIZATION,
    ) -> FlameResult:
        """Fit GNM parameters to 68 target landmarks per estimated frame.

        Each of ten iterations re-aligns the neck rigidly (Kabsch) and solves ridge least squares
        over all identity and expression coefficients jointly with a linearized rigid correction,
        including root pose correctives. Head and eye rotations stay neutral. Frames are
        independent: identity is not shared across a segment and nothing is smoothed or
        interpolated. With 204 equations and 636 coefficients, the residual mostly reflects the
        regularization, not how well GNM can represent the target.

        Parameters
        ----------
        result
            Complete interval without GNM extras. Its core fields and existing extras are kept.
        landmarks
            68 iBUG-ordered 3D points per frame in meters with GNM's axes (+Y up, +Z forward), on
            the result's exact timeline and estimation mask, such as
            :meth:`talkingfacekit.integrations.flame.FlameDecoder.landmarks` output.
        regularization
            Positive ridge weight per squared coefficient against squared residuals in
            millimeters. Larger values keep coefficients nearer the GNM mean. The default 3.0 is
            the smallest tested value keeping every Piers 20-25 s coefficient within GNM's
            typical range of +/-3; smaller values follow the mouth more closely.

        Returns
        -------
        FlameResult
            New validated result adding float32 extras ``gnm_identity`` ``(N, 253)``,
            ``gnm_expression`` ``(N, 383)``, ``gnm_rotations`` ``(N, 4, 3)``,
            ``gnm_translation`` ``(N, 3)`` and ``gnm_landmark_rmse`` ``(N, 1)`` meters, NaN on
            absent rows, plus ``gnm_*`` provenance. It saves and loads with the existing schema.

        Raises
        ------
        ValueError
            If landmark definitions are missing, the inputs are incompatible, or the result
            already contains GNM parameters.
        """
        if not isinstance(result, FlameResult):
            raise TypeError("result must be a FlameResult")
        if not isinstance(landmarks, FaceLandmarkTrack):
            raise TypeError("landmarks must be a FaceLandmarkTrack")
        if self._landmarks is None:
            raise ValueError("GNM fitting requires an explicit landmark definition")
        if (
            isinstance(regularization, bool)
            or not isinstance(regularization, (int, float))
            or not math.isfinite(regularization)
            or regularization <= 0
        ):
            raise ValueError("regularization must be a finite positive number")
        if any(name.startswith("gnm_") for name in (*result.extras, *result.provenance)):
            raise ValueError("result already contains GNM parameters")
        if landmarks.landmark_count != GNM_LANDMARK_COUNT:
            raise ValueError(f"GNM fitting requires 68 landmarks, got {landmarks.landmark_count}")
        if not (
            np.array_equal(landmarks.frame_indices, result.frame_indices)
            and np.array_equal(landmarks.timestamps_seconds, result.timestamps_seconds)
            and np.array_equal(landmarks.detected, result.estimated)
        ):
            raise ValueError("landmarks must share the result's source timeline and mask")
        rows = np.flatnonzero(result.estimated)
        count, identity_count = result.frame_count, self._model.identity_basis.shape[0]
        joint_count = self._model.parents.size
        extras = {
            "gnm_identity": np.full((count, identity_count), np.nan, dtype=np.float32),
            "gnm_expression": np.full(
                (count, self._model.expression_basis.shape[0]), np.nan, dtype=np.float32
            ),
            "gnm_rotations": np.full((count, joint_count, 3), np.nan, dtype=np.float32),
            "gnm_translation": np.full((count, 3), np.nan, dtype=np.float32),
            "gnm_landmark_rmse": np.full((count, 1), np.nan, dtype=np.float32),
        }
        if rows.size:
            coefficients, rotation, translation, rmse = _fit_landmarks(
                self._landmarks,
                np.asarray(landmarks.landmarks[rows], dtype=np.float64),
                float(regularization),
            )
            extras["gnm_identity"][rows] = coefficients[:, :identity_count]
            extras["gnm_expression"][rows] = coefficients[:, identity_count:]
            extras["gnm_rotations"][rows] = 0
            extras["gnm_rotations"][rows, 0] = _axis_angle(rotation)
            extras["gnm_translation"][rows] = translation
            extras["gnm_landmark_rmse"][rows, 0] = rmse
        provenance = {
            "gnm_model_variant": GNM_MODEL_VARIANT,
            "gnm_model_sha256": self.provenance["model_sha256"],
            "gnm_landmarks_sha256": self.provenance["landmarks_sha256"],
            "gnm_implementation": self.provenance["implementation"],
            "gnm_reference": _REFERENCE,
            "gnm_fit": (
                f"68 iBUG landmarks; {_FIT_ITERATIONS} iterations of rigid neck alignment "
                "(Kabsch) and ridge identity/expression solved jointly with a linearized rigid "
                f"correction; regularization={regularization:g} per "
                "squared coefficient against squared millimeter residuals; head and eye "
                "rotations neutral, not estimated; per-frame identity"
            ),
            "gnm_target_landmarks": landmarks.topology,
            "gnm_target_coordinate_system": landmarks.coordinate_system,
        }
        return replace(
            result,
            extras={**result.extras, **extras},
            extra_conventions={**result.extra_conventions, **_EXTRA_CONVENTIONS},
            provenance={**result.provenance, **provenance},
        )

    def decode(self, result: FlameResult | GnmResult, *, batch_size: int = 16) -> FaceMeshTrack:
        """Generate an aligned GNM mesh track from stored parameters, without inference.

        Parameters
        ----------
        result
            Standalone GNM parameters or a fitted FLAME interval carrying ``gnm_identity`` ``(N, 253)``,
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
        if not isinstance(result, (FlameResult, GnmResult)):
            raise TypeError("result must be a FlameResult or GnmResult")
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

    def _stored_parameters(
        self, result: FlameResult | GnmResult
    ) -> tuple[NDArray[np.float32], ...]:
        """Return identity, expression, rotations and translation for this model asset."""
        model = self._model
        expected = {
            "gnm_identity": (model.identity_basis.shape[0],),
            "gnm_expression": (model.expression_basis.shape[0],),
            "gnm_rotations": (model.parents.size, 3),
            "gnm_translation": (3,),
        }
        parameters = result.parameters if isinstance(result, GnmResult) else result.extras
        missing = [name for name in expected if name not in parameters]
        if missing:
            raise ValueError(f"result has no stored GNM parameters: missing {', '.join(missing)}")
        if result.provenance.get("gnm_model_sha256") != self.provenance["model_sha256"]:
            raise ValueError("stored GNM parameters were written for a different GNM model asset")
        values: list[NDArray[np.float32]] = []
        for name, components in expected.items():
            array = parameters[name]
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


def _landmark_operator(
    model: _GnmModel, vertices: NDArray[np.int64], weights: NDArray[np.float32]
) -> _LandmarkOperator:
    """Restrict the bind-pose model and root correctives to barycentric landmark points."""
    count = model.template.shape[0]

    def gather(values: NDArray[np.float32]) -> NDArray[np.float64]:
        rows = values.reshape(values.shape[0], count, 3)[:, vertices].astype(np.float64)
        gathered = np.einsum("rlkc,lk->rlc", rows, weights).reshape(values.shape[0], -1)
        return np.asarray(gathered, dtype=np.float64)

    basis = np.concatenate((gather(model.identity_basis), gather(model.expression_basis))).T
    joints = model.joint_identity_basis.reshape(model.joint_identity_basis.shape[0], -1, 3)
    return _LandmarkOperator(
        template=gather(model.template.reshape(1, -1))[0],
        basis=np.asarray(basis, dtype=np.float64),
        root_correctives=gather(model.correctives[:9]),
        root_joint=model.joint_template[0].astype(np.float64),
        root_joint_basis=joints[:, 0].astype(np.float64),
    )


def _fit_landmarks(
    operator: _LandmarkOperator, targets: NDArray[np.float64], regularization: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return coefficients, neck rotations, root translations and RMSE for ``(n, 68, 3)``."""
    count, basis = targets.shape[0], operator.basis
    # Residuals are weighted in millimeters: |1000 r|^2 + lambda |c|^2 == 1e6 (|r|^2 + ...).
    gram = basis.T @ basis + regularization * 1e-6 * np.eye(basis.shape[1])
    solver = np.linalg.solve(gram, basis.T)
    # Ridge-reduced residual projector, used to eliminate the linearized rigid correction.
    projector = np.eye(basis.shape[0]) - basis @ solver
    coefficients = np.zeros((count, basis.shape[1]))
    corrective = np.zeros((count, basis.shape[0]))
    for _ in range(_FIT_ITERATIONS):
        bind = operator.template + coefficients @ basis.T + corrective
        rotation, offset = _kabsch(bind.reshape(count, -1, 3), targets)
        corrective = (rotation - np.eye(3)).reshape(count, 9) @ operator.root_correctives
        local = np.einsum("nji,nlj->nli", rotation, targets - offset[:, None])
        residual = local.reshape(count, -1) - operator.template - corrective
        # Solve coefficients jointly with a small rigid correction (omega x X + delta): plain
        # alternation crawls along the rigid/identity trade-off for hundreds of iterations.
        current = operator.template + coefficients @ basis.T + corrective
        rigid = _rigid_jacobian(current.reshape(count, -1, 3))
        weighted = projector @ rigid
        normal = rigid.transpose(0, 2, 1) @ weighted
        moment = weighted.transpose(0, 2, 1) @ residual[..., None]
        correction = np.linalg.solve(normal, moment)[..., 0]
        coefficients = (residual - np.einsum("nfi,ni->nf", rigid, correction)) @ solver.T
    bind = operator.template + coefficients @ basis.T + corrective
    rotation, offset = _kabsch(bind.reshape(count, -1, 3), targets)
    corrective = (rotation - np.eye(3)).reshape(count, 9) @ operator.root_correctives
    bind = (operator.template + coefficients @ basis.T + corrective).reshape(count, -1, 3)
    predicted = np.einsum("nij,nlj->nli", rotation, bind) + offset[:, None]
    rmse = np.sqrt(np.mean(np.sum((predicted - targets) ** 2, axis=-1), axis=-1))
    # GNM poses the neck about its identity-dependent joint: R (x - j) + j + tau = R x + offset.
    joint = operator.root_joint + coefficients[:, : operator.root_joint_basis.shape[0]] @ (
        operator.root_joint_basis
    )
    translation = offset + np.einsum("nij,nj->ni", rotation, joint) - joint
    return coefficients, rotation, translation, rmse


def _rigid_jacobian(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the derivative of ``omega x p + delta`` by ``(omega, delta)``, ``(n, 3L, 6)``."""
    count, landmarks = points.shape[:2]
    jacobian = np.zeros((count, landmarks, 3, 6))
    x, y, z = np.moveaxis(points, -1, 0)
    jacobian[..., 0, 1], jacobian[..., 0, 2] = z, -y
    jacobian[..., 1, 0], jacobian[..., 1, 2] = -z, x
    jacobian[..., 2, 0], jacobian[..., 2, 1] = y, -x
    jacobian[..., 3:] = np.eye(3)
    return jacobian.reshape(count, landmarks * 3, 6)


def _kabsch(
    source: NDArray[np.float64], target: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return proper rotations ``R`` and offsets ``t`` minimizing ``|R source + t - target|``."""
    source_center, target_center = source.mean(axis=1), target.mean(axis=1)
    covariance = np.einsum(
        "nli,nlj->nij", source - source_center[:, None], target - target_center[:, None]
    )
    u, _, vt = np.linalg.svd(covariance)
    correction = np.ones((source.shape[0], 3))
    correction[:, 2] = np.sign(np.linalg.det(u) * np.linalg.det(vt))
    rotation = np.einsum("nji,nj,nkj->nik", vt, correction, u)
    return rotation, target_center - np.einsum("nij,nj->ni", rotation, source_center)


def _axis_angle(rotation: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert rotation matrices to axis-angle vectors, refusing near half-turn alignments."""
    angle = np.arccos(np.clip((np.trace(rotation, axis1=1, axis2=2) - 1) / 2, -1, 1))
    if np.any(angle > 3.0):
        raise ValueError("rigid GNM landmark alignment rotated the head by nearly 180 degrees")
    axis = np.stack(
        (
            rotation[:, 2, 1] - rotation[:, 1, 2],
            rotation[:, 0, 2] - rotation[:, 2, 0],
            rotation[:, 1, 0] - rotation[:, 0, 1],
        ),
        axis=-1,
    )
    sine = np.sin(angle)
    scale = np.where(sine > 1e-8, angle / (2 * np.maximum(sine, 1e-8)), 0.5)
    return np.asarray(axis * scale[:, None], dtype=np.float64)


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
