"""Fit GNM Head v3.0 to a saved FLAME/SMIRK result, then save, reload and render its mesh.

Run from the repository root with local FLAME2020 and SMIRK eyelid/landmark assets and the
rendering extra. GNM assets are bundled by default. GNM parameters are a per-frame least-squares fit to the 68 static landmarks of
the FLAME reconstruction, not an image-based GNM estimate. No encoder, GPU or network access is
required. --with-video references the original local video beside the mesh.
"""

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from talkingfacekit.flame import FlameResult
from talkingfacekit.integrations.flame import FlameDecoder
from talkingfacekit.integrations.gnm import DEFAULT_REGULARIZATION, GnmHead
from talkingfacekit.rendering import render_face_mesh_html


def main() -> None:
    """Fit one saved segment, save it with the GNM extras and render the reloaded archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parameters", type=Path, help="saved FLAME result (.npz) of a segment")
    parser.add_argument("--output", type=Path, default=Path("reports/gnm/gnm.npz"))
    parser.add_argument("--html", type=Path, default=Path("reports/gnm/gnm-mesh.html"))
    parser.add_argument(
        "--flame-model", type=Path, default=Path("models/flame2020/generic_model.pkl")
    )
    parser.add_argument(
        "--smirk-assets",
        type=Path,
        default=Path("models/smirk"),
        help="directory with l_eyelid.npy, r_eyelid.npy and landmark_embedding.npy",
    )
    parser.add_argument("--gnm-model", type=Path, help="override the bundled GNM model")
    parser.add_argument("--gnm-landmarks", type=Path, help="override the bundled GNM landmarks")
    parser.add_argument("--regularization", type=float, default=DEFAULT_REGULARIZATION)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--with-video", action="store_true", help="compare against the original video"
    )
    parser.add_argument("--video-time-offset", type=float, default=0.0)
    args = parser.parse_args()
    if (args.gnm_model is None) != (args.gnm_landmarks is None):
        parser.error("provide both --gnm-model and --gnm-landmarks to override the bundled assets")
    if args.video_time_offset != 0 and not args.with_video:
        parser.error("--video-time-offset requires --with-video")
    for path in (args.output, args.html):
        if path.exists() and not args.overwrite:
            parser.error(f"{path} already exists; choose another path or pass --overwrite")

    flame = FlameDecoder(
        args.flame_model,
        smirk_eyelids=args.smirk_assets,
        landmark_embedding=args.smirk_assets / "landmark_embedding.npy",
    )
    gnm = GnmHead(args.gnm_model, landmarks=args.gnm_landmarks)
    result = FlameResult.load(args.parameters)
    targets = flame.landmarks(flame.decode(result))
    fitted = gnm.fit(result, targets, regularization=args.regularization)
    saved = fitted.save(args.output, overwrite=args.overwrite)
    # Geometry comes from the reloaded archive only, without FLAME or the original fit.
    reloaded = FlameResult.load(saved)
    mesh = gnm.decode(reloaded)
    args.html.parent.mkdir(parents=True, exist_ok=True)
    output = render_face_mesh_html(
        mesh,
        args.html,
        title="TalkingFaceKit · GNM Head v3.0 fitted to FLAME/SMIRK landmarks",
        overwrite=args.overwrite,
        source_video=reloaded.source.path if args.with_video else None,
        video_time_offset_seconds=args.video_time_offset,
    )

    rows = reloaded.estimated
    print(f"GNM model SHA-256: {gnm.provenance['model_sha256']}")
    print(f"Frames: {reloaded.frame_count}; estimated={rows.sum()}; missing={(~rows).sum()}")
    if rows.any():
        rmse = reloaded.extras["gnm_landmark_rmse"][rows, 0] * 1000
        neck = _angles_degrees(
            reloaded.extras["gnm_rotations"][rows, 0], reloaded.global_pose[rows]
        )
        print(
            "Landmark RMSE vs FLAME (mm): "
            f"median={np.median(rmse):.2f} p95={np.percentile(rmse, 95):.2f} max={rmse.max():.2f}"
        )
        print(
            "Max |coefficient|: "
            f"identity={np.abs(reloaded.extras['gnm_identity'][rows]).max():.2f} "
            f"expression={np.abs(reloaded.extras['gnm_expression'][rows]).max():.2f}"
        )
        print(f"Neck vs FLAME global pose (deg): median={np.median(neck):.2f} max={neck.max():.2f}")
    print(f"Geometry: {mesh.vertex_count} vertices, {mesh.triangle_count} triangles")
    print(f"Parameters: {saved.resolve()}")
    print(f"Animation: {output.resolve()}")


def _angles_degrees(first: NDArray[np.float32], second: NDArray[np.float32]) -> NDArray[np.float64]:
    """Return the relative rotation angle between two batches of axis-angle vectors."""
    relative = np.einsum("nij,nkj->nik", _rotation(first), _rotation(second))
    cosine = np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cosine))


def _rotation(vectors: NDArray[np.float32]) -> NDArray[np.float64]:
    """Rodrigues' formula for a batch of axis-angle vectors in radians."""
    angle = np.linalg.norm(vectors, axis=-1)[:, None, None]
    axis = vectors / np.maximum(angle[:, :, 0], 1e-12)
    skew = np.zeros((vectors.shape[0], 3, 3))
    skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    skew -= skew.transpose(0, 2, 1)
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


if __name__ == "__main__":
    main()
