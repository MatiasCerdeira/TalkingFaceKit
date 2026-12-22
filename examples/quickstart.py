"""Analyze a local video and export clips, WAV audio, and FLAME parameters."""

import argparse
from pathlib import Path

from talkingfacekit import TalkingFaceSequence


def main() -> None:
    """Save analysis evidence and export a dataset to a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Local video with audio")
    parser.add_argument("--start", type=float, default=0.0, help="Start time in source seconds")
    parser.add_argument(
        "--end", type=float, help="End time in source seconds (default: end of video)"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/quickstart"), help="New output directory"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory already exists; choose a new path with --output")

    video = TalkingFaceSequence.from_video(args.video).clip(args.start, args.end)
    analysis = video.analyze()
    analysis_path = analysis.save(args.output / "analysis.json")
    manifest = analysis.export_dataset(args.output / "dataset", export_wav=True)

    print(f"Selected segments: {len(analysis.selected_segments)}")
    print(f"Analysis: {analysis_path}")
    print(f"Dataset manifest: {manifest}")


if __name__ == "__main__":
    main()
