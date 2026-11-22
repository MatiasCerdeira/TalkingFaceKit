import csv
import json
import re
from pathlib import Path

import pytest

from talkingfacekit.metrics import load_metrics, summarize_samples
from talkingfacekit.rendering import metrics as renderer


def performance_file(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "performance.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "talkingfacekit.performance",
                "environment": {"processor": "synthetic CPU"},
                "config": {"visual": True},
                "trials": rows,
            }
        ),
        encoding="utf-8",
    )
    return path


def trial(source: str, media: float, elapsed: float, **extra: object) -> dict[str, object]:
    return {
        "source": source,
        "phase": "first_pass",
        "status": "completed",
        "media_seconds": media,
        "processing_seconds": elapsed,
        "selected_seconds": 0,
        "usable_for_estimate": True,
        **extra,
    }


def test_weighted_rates_keep_repeats_and_incomplete_coverage_separate(tmp_path: Path) -> None:
    path = performance_file(
        tmp_path,
        [
            trial("long.mp4", 60, 12, selected_seconds=30, selected_segment_durations_seconds=[30]),
            trial("short.mp4", 30, 12, selected_segment_durations_seconds=[]),
            trial("long.mp4", 60, 120, phase="repeat"),
            trial("incomplete.mp4", 10, 999, usable_for_estimate=False),
            {
                "source": "bad.mp4",
                "phase": "first_pass",
                "status": "failed",
                "usable_for_estimate": False,
            },
        ],
    )
    experiment = load_metrics(path)
    summary = summarize_samples(tuple(s for s in experiment.samples if s.phase == "first_pass"))
    assert summary["seconds_per_video_minute"] == 16  # 24 / 90 * 60; not a mean of rates.
    assert summary["selection_yield"] == pytest.approx(30 / 90)
    assert summary["failed_attempts"] == 1
    assert summary["excluded_coverage_attempts"] == 1
    assert summary["quality"] is None
    assert [s.segment_durations_seconds for s in experiment.samples[:3]] == [(30.0,), (), None]


def test_benchmark_recomputes_micro_quality_and_respects_ignored_time(tmp_path: Path) -> None:
    path = tmp_path / "benchmark.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "cases": [
                    {
                        "id": "a",
                        "file": "video.mp4",
                        "sha256": "a" * 64,
                        "window": [10, 20],
                        "selected": [[10, 14]],
                        "ignore": [[18, 20]],
                        "predicted": [[10, 12], [16, 20]],
                        "metrics": {"precision": 999},
                        "timings": {"deeptalk_seconds": 2},
                    },
                    {
                        "id": "b",
                        "file": "other.mp4",
                        "sha256": "b" * 64,
                        "window": [0, 10],
                        "selected": [[0, 2]],
                        "ignore": [],
                        "predicted": [[0, 2]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    experiment = load_metrics(path)  # Source media is intentionally unavailable.
    summary = summarize_samples(experiment.samples)
    quality = summary["quality"]
    assert isinstance(quality, dict)
    assert quality["true_positive_seconds"] == 4
    assert quality["false_positive_seconds"] == 2
    assert quality["false_negative_seconds"] == 2
    assert quality["precision"] == pytest.approx(4 / 6)
    assert quality["recall"] == pytest.approx(4 / 6)
    assert quality["f1"] == pytest.approx(4 / 6)
    assert summary["seconds_per_video_minute"] is None  # Old benchmarks only time ASD.
    assert experiment.samples[0].stage_seconds == {"active_speaker_seconds": 2}


def test_empty_human_and_predicted_selection_has_undefined_ratios(tmp_path: Path) -> None:
    path = tmp_path / "benchmark.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "cases": [
                    {
                        "id": "empty",
                        "file": "video.mp4",
                        "sha256": "a" * 64,
                        "window": [0, 10],
                        "selected": [],
                        "predicted": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    summary = summarize_samples(load_metrics(path).samples)
    quality = summary["quality"]
    assert isinstance(quality, dict)
    assert quality["precision"] is quality["recall"] is quality["f1"] is None
    assert summary["selection_yield"] == 0


@pytest.mark.parametrize(
    "extra",
    [
        {"media_seconds": 0},
        {"processing_seconds": float("nan")},
        {"selected_seconds": 11},
        {"usable_for_estimate": "yes"},
        {"selected_segment_durations_seconds": [1]},
        {"decision_reason_counts": {"bad": True}},
    ],
)
def test_invalid_measurements_are_rejected(tmp_path: Path, extra: dict[str, object]) -> None:
    path = performance_file(tmp_path, [trial("video.mp4", 10, 2, **extra)])
    with pytest.raises((TypeError, ValueError)):
        load_metrics(path)


def test_report_is_offline_exports_raw_rows_and_escapes_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        renderer, "require_metrics_renderer", lambda: "/* offline Plotly fixture */"
    )
    path = performance_file(
        tmp_path,
        [
            trial(
                "video&.mp4",
                60,
                120,
                active_speaker_seconds=110,
                selected_seconds=30,
                selected_segment_durations_seconds=[30],
                decision_reason_counts={"bad_pose": 2},
            )
        ],
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    document["environment"]["processor"] = "</script><script>alert('unsafe')</script>"
    path.write_text(json.dumps(document), encoding="utf-8")
    output = renderer.save_metrics_report([path], tmp_path / "graphs")
    page = output.read_text(encoding="utf-8")
    assert "/* offline Plotly fixture */" in page
    assert "<script>alert('unsafe')</script>" not in page
    assert "format:'svg'" in page
    match = re.search(
        r'<script id="metrics-figures" type="application/json">(.*?)</script>', page, re.DOTALL
    )
    assert match
    figures = json.loads(match[1])
    assert len(figures) == 6
    assert figures[0]["data"][0]["y"] == [120]
    assert figures[3]["data"][0]["y"] == [50]
    with (output.parent / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        row = next(iter(csv.DictReader(stream)))
    assert row["seconds_per_video_minute"] == "120.0"
    assert row["precision"] == ""
    saved = json.loads((output.parent / "metrics.json").read_text(encoding="utf-8"))
    assert saved["experiments"][0]["summaries"]["first_pass"]["quality"] is None
    with pytest.raises(FileExistsError):
        renderer.save_metrics_report([path], output.parent)
    assert renderer.save_metrics_report([path], output.parent, overwrite=True) == output
    with pytest.raises(ValueError, match="duplicate"):
        renderer.save_metrics_report([path, path], tmp_path / "duplicate")


def test_bad_input_leaves_existing_report_intact(tmp_path: Path) -> None:
    path = performance_file(tmp_path, [trial("video.mp4", 10, 1, selected_seconds=999)])
    directory = tmp_path / "graphs"
    directory.mkdir()
    output = directory / "index.html"
    output.write_text("previous report", encoding="utf-8")
    with pytest.raises(ValueError):
        renderer.save_metrics_report([path], directory, overwrite=True)
    assert output.read_text(encoding="utf-8") == "previous report"


def test_flame_availability_is_not_labeled_accuracy_or_source_duration(tmp_path: Path) -> None:
    path = tmp_path / "flame.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "talkingfacekit.flame_collection",
                "intervals": [
                    {
                        "source": "video.mp4",
                        "start_seconds": 0,
                        "end_seconds": 10,
                        "processing_seconds": 4,
                        "frame_count": 10,
                        "estimated_count": 8,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    sample = load_metrics(tmp_path).samples[0]
    assert sample.frame_count == 10 and sample.estimated_count == 8
    assert sample.media_seconds is None  # Requested interval is not observed source coverage.
    assert sample.quality is None
    assert sample.stage_seconds == {"smirk_seconds": 4}


def test_single_analysis_uses_observed_duration_and_final_decision_reasons(tmp_path: Path) -> None:
    path = tmp_path / "analysis.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": "video.mp4",
                "source_metadata": {"stream_duration_seconds": 999},
                "score_windows": [{"source_start_seconds": 10, "source_end_seconds": 20}],
                "selected_intervals": [],
                "timings": {"total_seconds": 5, "deeptalk_seconds": 4},
                "visual_filter": {
                    "decisions": [{"status": "rejected", "reason_codes": ["head_yaw_exceeded"]}]
                },
            }
        ),
        encoding="utf-8",
    )
    sample = load_metrics(path).samples[0]
    assert sample.media_seconds == 10
    assert sample.selected_seconds == 0
    assert sample.reason_counts == {"head_yaw_exceeded": 1}
    assert summarize_samples((sample,))["seconds_per_video_minute"] == 30
