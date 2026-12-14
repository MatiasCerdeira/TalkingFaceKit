"""Decode a saved FLAME result and write an offline interactive mesh animation.

Run from the repository root with the rendering extra. The first download of FLAME2020 requires an
authorized FLAME account. --with-video references the original video and uses its playback clock.
"""

import argparse
from pathlib import Path

from talkingfacekit.flame import FlameResult
from talkingfacekit.integrations.flame import FlameDecoder
from talkingfacekit.integrations.model_assets import (
    FLAME2020,
    SMIRK_LEFT_EYELID,
    SMIRK_RIGHT_EYELID,
    require_model,
)
from talkingfacekit.rendering import render_face_mesh_html


def main() -> None:
    """Load compact saved parameters, generate geometry and render the original frame timeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parameters", type=Path)
    parser.add_argument("--model", type=Path, help="Use an existing local FLAME2020 model")
    parser.add_argument("--smirk-eyelids", type=Path, help="Use an existing local eyelid directory")
    parser.add_argument("--output", type=Path, default=Path("reports/smirk/flame-mesh.html"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--with-video", action="store_true", help="Compare against the original video"
    )
    parser.add_argument("--video-time-offset", type=float, default=0.0)
    args = parser.parse_args()
    if args.video_time_offset != 0 and not args.with_video:
        parser.error("--video-time-offset requires --with-video")
    if args.output.exists() and not args.overwrite:
        parser.error("output already exists; choose another path or pass --overwrite")
    result = FlameResult.load(args.parameters)
    try:
        model = args.model if args.model is not None else require_model(FLAME2020)
        eyelids = args.smirk_eyelids
        if eyelids is None and "smirk_eyelids" in result.extras:
            eyelids = (require_model(SMIRK_LEFT_EYELID), require_model(SMIRK_RIGHT_EYELID))
    except OSError as error:
        parser.error(str(error))
    decoder = FlameDecoder(model, smirk_eyelids=eyelids)
    mesh = decoder.decode(result, batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = render_face_mesh_html(
        mesh,
        args.output,
        title="TalkingFaceKit · FLAME2020 / SMIRK",
        overwrite=args.overwrite,
        source_video=result.source.path if args.with_video else None,
        video_time_offset_seconds=args.video_time_offset,
    )
    print(f"Model SHA-256: {decoder.provenance['model_sha256']}")
    print(f"Geometry: {mesh.vertex_count} vertices, {mesh.triangle_count} triangles")
    print(
        f"Frames: {mesh.frame_count}; estimated={result.estimated_count}; missing={mesh.frame_count - result.estimated_count}"
    )
    print(f"Animation: {output.resolve()}")


if __name__ == "__main__":
    main()
