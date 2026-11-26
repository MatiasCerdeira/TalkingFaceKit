import csv
import hashlib
import json
import time
from pathlib import Path
from typing import TypedDict

import pytest

from talkingfacekit import (
    ActiveSpeakerProvenance,
    ActiveSpeakerResult,
    ActiveSpeakerScoreWindow,
    AnalysisConfig,
    AnalysisTimings,
    SynchronizationPolicy,
    SynchronizationResult,
    TalkingFaceSequence,
    VideoAnalysisResult,
    VideoMetadata,
    VideoSource,
    cli,
    performance,
)


class SamplingOptions(TypedDict, total=False):
    duration_seconds: float
    repetitions: int
    start_seconds: float
    estimate_minutes: float


@pytest.fixture
def timed_runner(monkeypatch: pytest.MonkeyPatch) -> list[TalkingFaceSequence]:
    calls: list[TalkingFaceSequence] = []
    clock = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])

    def inspect(path: Path) -> TalkingFaceSequence:
        clock[0] += 2
        duration = 30 if path.stem == "short" else 120
        return TalkingFaceSequence(VideoSource(path, VideoMetadata(640, 480, 25, duration, True)))

    class Runner:
        def __init__(self, config: AnalysisConfig) -> None:
            clock[0] += 5

        def analyze(self, sequence: TalkingFaceSequence) -> VideoAnalysisResult:
            calls.append(sequence)
            clock[0] += 10
            if sequence.source.path.stem == "bad":
                raise ValueError("corrupt video")
            end = sequence.end_seconds or sequence.source.metadata.stream_duration_seconds
            assert end is not None
            evidence = ActiveSpeakerResult(
                face_observations=(),
                speech_intervals=(),
                score_windows=(ActiveSpeakerScoreWindow(sequence.start_seconds, end, {}),),
                provenance=ActiveSpeakerProvenance("test"),
            )
            return VideoAnalysisResult(
                sequence.source,
                sequence.start_seconds,
                sequence.end_seconds,
                evidence,
                timings=AnalysisTimings(8, visual_filter_seconds=1, total_seconds=10),
            )

    monkeypatch.setattr(TalkingFaceSequence, "from_video", inspect)
    monkeypatch.setattr(performance, "VideoAnalyzer", Runner)
    return calls


def test_folder_records_weighted_rates_and_separates_setup_and_repeats(
    timed_runner: list[TalkingFaceSequence],
    tmp_path: Path,
) -> None:
    folder = tmp_path / "videos"
    folder.mkdir()
    for name in ("long.mp4", "short.mp4"):
        (folder / name).write_bytes(b"synthetic fixture, inspected by fake runner")
    output = performance.measure_performance(
        folder,
        tmp_path / "records.json",
        repetitions=2,
        estimate_minutes=600,
    )
    saved = json.loads(output.read_text())
    assert len(timed_runner) == 4
    assert saved["status"] == "completed"
    assert saved["runner_initialization_seconds"] == 5
    for phase in ("first_pass", "repeat"):
        summary = saved["summary"][phase]
        assert summary["total_media_seconds"] == 90
        assert summary["total_processing_seconds"] == 24
        assert summary["seconds_per_video_minute"] == 16
        assert summary["real_time_factor"] == pytest.approx(24 / 90)
        assert summary["estimated_processing_seconds"] == 9600
        assert summary["stdev_seconds_per_video_minute"] is not None
    assert saved["trials"][0]["selected_seconds"] == 0
    assert saved["trials"][0]["active_speaker_seconds"] == 8
    assert saved["trials"][0]["inspection_seconds"] == 2
    assert saved["trials"][1]["end_seconds"] is None
    assert saved["trials"][1]["media_seconds"] == 30
    assert (
        saved["sources"][str(folder / "long.mp4")]["sha256"]
        == hashlib.sha256((folder / "long.mp4").read_bytes()).hexdigest()
    )
    with output.with_suffix(".csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert float(rows[0]["seconds_per_video_minute"]) == 12


def test_failures_are_checkpointed_and_excluded_from_rates(
    timed_runner: list[TalkingFaceSequence],
    tmp_path: Path,
) -> None:
    (tmp_path / "bad.mp4").touch()
    (tmp_path / "good.mp4").touch()
    output = tmp_path / "records.json"
    snapshots: list[dict[str, object]] = []
    performance.measure_performance(
        tmp_path,
        output,
        repetitions=1,
        on_progress=lambda message: snapshots.append(json.loads(output.read_text())),
    )
    first_trials = snapshots[0]["trials"]
    assert isinstance(first_trials, list)
    assert len(first_trials) == 1
    saved = json.loads(output.read_text())
    assert saved["status"] == "completed_with_errors"
    assert saved["trials"][0]["error_type"] == "ValueError"
    assert saved["trials"][0]["media_seconds"] is None
    assert saved["summary"]["first_pass"]["failed_trials"] == 1
    assert saved["summary"]["first_pass"]["seconds_per_video_minute"] == 12
    assert saved["summary"]["repeat"]["seconds_per_video_minute"] is None


def test_interrupt_retains_completed_trial(
    timed_runner: list[TalkingFaceSequence],
    tmp_path: Path,
) -> None:
    video = tmp_path / "video.mp4"
    video.touch()
    output = tmp_path / "records.json"

    def interrupt(message: str) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        performance.measure_performance(video, output, on_progress=interrupt)
    saved = json.loads(output.read_text())
    assert saved["status"] == "interrupted"
    assert len(saved["trials"]) == 1
    assert len(timed_runner) == 1


@pytest.mark.parametrize("suffix", [".json", ".csv"])
def test_existing_output_fails_before_models_or_inspection(
    timed_runner: list[TalkingFaceSequence],
    tmp_path: Path,
    suffix: str,
) -> None:
    video = tmp_path / "video.mp4"
    video.touch()
    output = tmp_path / "records.json"
    output.with_suffix(suffix).write_text("preserve")
    with pytest.raises(FileExistsError):
        performance.measure_performance(video, output)
    assert not timed_runner
    assert output.with_suffix(suffix).read_text() == "preserve"


@pytest.mark.parametrize(
    "options",
    [
        {"duration_seconds": 0},
        {"duration_seconds": float("nan")},
        {"repetitions": 0},
        {"start_seconds": -1},
        {"estimate_minutes": float("inf")},
    ],
)
def test_invalid_sampling_is_rejected(tmp_path: Path, options: SamplingOptions) -> None:
    with pytest.raises(ValueError):
        performance.measure_performance(tmp_path, tmp_path / "records.json", **options)


@pytest.mark.parametrize("case", ["observed", "missing_video", "no_windows", "gap"])
def test_rates_require_observed_contiguous_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    video = tmp_path / "video.mp4"
    video.touch()
    source = VideoSource(video, VideoMetadata(640, 480, 25, 999, True))
    monkeypatch.setattr(TalkingFaceSequence, "from_video", lambda path: TalkingFaceSequence(source))

    class Runner:
        def __init__(self, config: AnalysisConfig) -> None:
            pass

        def analyze(self, sequence: TalkingFaceSequence) -> VideoAnalysisResult:
            assert sequence.start_seconds == 10
            assert sequence.end_seconds is None
            windows = (
                ()
                if case == "no_windows"
                else (ActiveSpeakerScoreWindow(10, 20, {}), ActiveSpeakerScoreWindow(21, 30, {}))
                if case == "gap"
                else (ActiveSpeakerScoreWindow(10, 40, {}),)
            )
            evidence = ActiveSpeakerResult(
                face_observations=(),
                speech_intervals=(),
                score_windows=windows,
                provenance=ActiveSpeakerProvenance("test"),
                issues=("no_video_frames",) if case == "missing_video" else (),
            )
            synchronization = SynchronizationResult(
                SynchronizationPolicy(),
                (),
                (),
                "a" * 64,
                3,
            )
            return VideoAnalysisResult(source, 10, None, evidence, synchronization=synchronization)

    monkeypatch.setattr(performance, "VideoAnalyzer", Runner)
    output = performance.measure_performance(
        video,
        tmp_path / "records.json",
        duration_seconds=None,
        start_seconds=10,
        repetitions=1,
    )
    saved = json.loads(output.read_text())
    trial = saved["trials"][0]
    if case in {"observed", "missing_video"}:
        assert trial["status"] == "completed"
        assert trial["media_seconds"] == 30  # Measured coverage, not the 999-second metadata.
        assert trial["synchronization_seconds"] == 3
        assert saved["sources"][str(video)]["syncnet_checkpoint_sha256"] == "a" * 64
    else:
        assert trial["status"] == "failed"
        assert trial["error_type"] == "ValueError"
    assert trial["usable_for_estimate"] is (case == "observed")
    assert saved["summary"]["first_pass"]["trials_used_for_estimate"] == (
        1 if case == "observed" else 0
    )


def test_shared_initialization_failure_is_persisted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "video.mp4"
    video.touch()

    class Runner:
        def __init__(self, config: AnalysisConfig) -> None:
            raise RuntimeError("checkpoint unavailable")

    monkeypatch.setattr(performance, "VideoAnalyzer", Runner)
    output = tmp_path / "records.json"
    with pytest.raises(RuntimeError, match="checkpoint unavailable"):
        performance.measure_performance(video, output)
    saved = json.loads(output.read_text())
    assert saved["status"] == "failed"
    assert saved["error"]["message"] == "checkpoint unavailable"
    assert saved["trials"] == []


def test_cli_supports_full_video_and_reports_failures(
    timed_runner: list[TalkingFaceSequence],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    video = tmp_path / "video.mp4"
    video.touch()
    output = tmp_path / "records.json"
    assert (
        cli.main(
            [
                "measure-performance",
                str(video),
                "--output",
                str(output),
                "--full-video",
                "--repetitions",
                "1",
                "--estimate-minutes",
                "600",
                "--visual-filter",
            ]
        )
        == 0
    )
    assert timed_runner[0].end_seconds is None
    assert "s/video-min" in capsys.readouterr().out
    assert json.loads(output.read_text())["config"]["visual_policy"] is not None
    bad = tmp_path / "bad.mp4"
    bad.touch()
    assert (
        cli.main(
            [
                "measure-performance",
                str(bad),
                "--output",
                str(output),
                "--overwrite",
                "--repetitions",
                "1",
            ]
        )
        == 1
    )
