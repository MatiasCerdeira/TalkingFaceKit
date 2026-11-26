"""Read saved results and derive report metrics without media access or model execution."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import cast

from talkingfacekit.evaluation import (
    EvaluationInterval,
    EvaluationMetrics,
    combine_evaluation_metrics,
    parse_evaluation_cases,
    score_evaluation_case,
)


@dataclass(frozen=True)
class MetricSample:
    """Describe one measured attempt or evaluated window in source seconds.

    Unknown measurements remain ``None``. ``usable_for_estimate`` excludes failed or incomplete
    A/V coverage. Selection yield measures retained duration, not accuracy. Human-reference
    agreement is present only in ``quality``. Stage values are elapsed wall seconds.
    """

    sample_id: str
    source: str
    phase: str
    status: str
    media_seconds: float | None = None
    processing_seconds: float | None = None
    selected_seconds: float | None = None
    usable_for_estimate: bool = False
    timing_scope: str = "unavailable"
    stage_seconds: dict[str, float] = field(default_factory=dict)
    segment_durations_seconds: tuple[float, ...] | None = None
    reason_counts: dict[str, int] = field(default_factory=dict)
    quality: EvaluationMetrics | None = None
    frame_count: int | None = None
    estimated_count: int | None = None


@dataclass(frozen=True)
class MetricExperiment:
    """Keep one saved experiment separate from other machines, configurations and runs.

    ``provenance`` is copied from its input JSON. Source videos and model assets are never opened.
    A sample may be a repetition of the same source; durations therefore count analyzed attempts.
    """

    path: Path
    kind: str
    samples: tuple[MetricSample, ...]
    provenance: dict[str, object]


def load_metrics(path: str | Path) -> MetricExperiment:
    """Validate supported saved analysis, performance or benchmark JSON and derive metrics.

    Parameters
    ----------
    path
        Version-1 result JSON. A run directory resolves to its ``performance.json``.

    Returns
    -------
    MetricExperiment
        Recorded measurements and recomputed human agreement. No inference, video inspection,
        source-hash verification, downloads or output writes occur.

    Raises
    ------
    OSError, TypeError, ValueError
        If the file, schema, measurements, intervals or labels are invalid. Missing optional
        fields in older results remain unavailable rather than becoming measured zeros.
    """
    source = Path(path).expanduser().resolve()
    if source.is_dir():
        candidates = [
            source / name
            for name in ("performance.json", "flame.json")
            if (source / name).is_file()
        ]
        if len(candidates) != 1:
            raise ValueError(
                "a run directory must contain exactly one performance.json or flame.json"
            )
        source = candidates[0]
    document = _object(json.loads(source.read_text(encoding="utf-8")), "result")
    if type(document.get("schema_version")) is not int or document["schema_version"] != 1:
        raise ValueError("metrics require schema_version 1")
    if document.get("kind") == "talkingfacekit.performance":
        samples = tuple(
            _performance(row, index) for index, row in enumerate(_rows(document, "trials"), 1)
        )
        kind = "performance"
    elif document.get("kind") == "talkingfacekit.flame_collection":
        samples = tuple(
            _flame(row, index) for index, row in enumerate(_rows(document, "intervals"), 1)
        )
        kind = "flame"
    elif "cases" in document:
        samples = _benchmark(document)
        kind = "benchmark"
    elif "score_windows" in document and "source" in document:
        samples = (_analysis(document),)
        kind = "analysis"
    else:
        raise ValueError("expected a saved performance, analysis or evaluated benchmark result")
    return MetricExperiment(
        source,
        kind,
        samples,
        {
            key: document[key]
            for key in (
                "environment",
                "config",
                "sampling",
                "code_revision",
                "package_version",
                "runner_initialization_seconds",
                "measurement_scope",
                "status",
                "manifest_sha256",
                "selected_face_identity_enforced",
                "initialization_seconds",
                "source_verification_seconds",
            )
            if key in document
        },
    )


def summarize_samples(samples: tuple[MetricSample, ...]) -> dict[str, object]:
    """Aggregate one experiment/phase with duration weighting and explicit missing values.

    Parameters
    ----------
    samples
        Attempts from one experiment. Callers keep different experiments and phases separate.

    Returns
    -------
    dict
        Counts, duration-weighted seconds per source minute, selection yield and micro precision,
        recall and F1. Rates exclude failures, invalid A/V coverage and missing total wall time.
        Min/max and sample standard deviation describe observations, not confidence intervals.
    """
    completed = tuple(item for item in samples if item.status == "completed")
    timed = tuple(
        item
        for item in completed
        if item.usable_for_estimate
        and item.processing_seconds is not None
        and item.media_seconds is not None
    )
    media = sum(item.media_seconds or 0 for item in timed)
    elapsed = sum(item.processing_seconds or 0 for item in timed)
    rates = [
        60 * cast(float, item.processing_seconds) / cast(float, item.media_seconds)
        for item in timed
    ]
    selected = tuple(
        item
        for item in completed
        if item.usable_for_estimate
        and item.selected_seconds is not None
        and item.media_seconds is not None
    )
    selected_media = sum(item.media_seconds or 0 for item in selected)
    selected_seconds = sum(item.selected_seconds or 0 for item in selected)
    qualities = tuple(item.quality for item in completed if item.quality is not None)
    quality = combine_evaluation_metrics(qualities) if qualities else None
    denominator = (
        0.0
        if quality is None
        else 2 * quality.true_positive_seconds
        + quality.false_positive_seconds
        + quality.false_negative_seconds
    )
    return {
        "completed_attempts": len(completed),
        "failed_attempts": len(samples) - len(completed),
        "excluded_coverage_attempts": sum(
            not item.usable_for_estimate and item.media_seconds is not None for item in completed
        ),
        "timed_attempts": len(timed),
        "unique_sources": len({item.source for item in samples}),
        "timed_media_seconds": media,
        "processing_seconds": elapsed,
        "seconds_per_video_minute": 60 * elapsed / media if media else None,
        "real_time_factor": elapsed / media if media else None,
        "median_seconds_per_video_minute": statistics.median(rates) if rates else None,
        "min_seconds_per_video_minute": min(rates) if rates else None,
        "max_seconds_per_video_minute": max(rates) if rates else None,
        "stdev_seconds_per_video_minute": statistics.stdev(rates) if len(rates) > 1 else None,
        "selected_seconds": selected_seconds if selected else None,
        "selection_yield": selected_seconds / selected_media if selected_media else None,
        "quality": None
        if quality is None
        else {
            **asdict(quality),
            "f1": 2 * quality.true_positive_seconds / denominator if denominator else None,
        },
    }


def _object(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{name} must be an object")
    return cast(dict[str, object], value)


def _rows(document: dict[str, object], name: str) -> list[dict[str, object]]:
    value = document.get(name)
    if not isinstance(value, list):
        raise TypeError(f"{name} must be an array")
    return [_object(item, name) for item in value]


def _number(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
    return float(value)


def _optional(row: dict[str, object], key: str, *, positive: bool = False) -> float | None:
    return None if row.get(key) is None else _number(row[key], key, positive=positive)


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be nonempty text")
    return value


def _durations(value: object) -> tuple[float, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise TypeError("segment durations must be an array")
    return tuple(_number(item, "segment duration", positive=True) for item in value)


def _performance(row: dict[str, object], index: int) -> MetricSample:
    status = row.get("status")
    if status not in ("completed", "failed"):
        raise ValueError("trial status must be completed or failed")
    phase = _text(row.get("phase"), "phase")
    media = _optional(row, "media_seconds", positive=True)
    selected = _optional(row, "selected_seconds") if status == "completed" else None
    if selected is not None and media is not None and selected > media + 1e-6:
        raise ValueError("selected duration exceeds analyzed duration")
    usable = row.get("usable_for_estimate", False)
    if not isinstance(usable, bool):
        raise TypeError("usable_for_estimate must be boolean")
    if status == "completed" and media is None:
        raise ValueError("completed performance trials require analyzed duration")
    reasons = _object(row.get("decision_reason_counts", {}), "decision_reason_counts")
    if any(type(value) is not int or value < 0 for value in reasons.values()):
        raise ValueError("reason counts must be non-negative integers")
    segments = _durations(row.get("selected_segment_durations_seconds"))
    if (
        segments is not None
        and selected is not None
        and not math.isclose(sum(segments), selected, rel_tol=0, abs_tol=1e-6)
    ):
        raise ValueError("segment durations must sum to selected_seconds")
    return MetricSample(
        str(index),
        _text(row.get("source"), "source"),
        phase,
        status,
        media,
        _optional(row, "processing_seconds"),
        selected,
        usable and status == "completed",
        "inspection_and_analysis",
        {
            key: _number(row[key], key)
            for key in (
                "inspection_seconds",
                "active_speaker_seconds",
                "synchronization_seconds",
                "visual_filter_seconds",
            )
            if key in row
        },
        segments,
        cast(dict[str, int], reasons),
    )


def _pairs(value: object, name: str) -> tuple[EvaluationInterval, ...]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be an interval array")
    result: list[EvaluationInterval] = []
    for pair in value:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"{name} intervals require [start, end]")
        result.append(EvaluationInterval(_number(pair[0], name), _number(pair[1], name)))
    return tuple(result)


def _benchmark(document: dict[str, object]) -> tuple[MetricSample, ...]:
    rows = _rows(document, "cases")
    manifest: list[dict[str, object]] = []
    for row in rows:
        window = _pairs([row.get("window")], "window")[0]
        manifest.append(
            {**row, "start_seconds": window.start_seconds, "end_seconds": window.end_seconds}
        )
    references = parse_evaluation_cases({"schema_version": 1, "cases": manifest})
    samples: list[MetricSample] = []
    for reference, row in zip(references, rows, strict=True):
        predictions = _pairs(row.get("predicted"), "predicted")
        quality = score_evaluation_case(reference, predictions)
        durations = tuple(item.duration_seconds for item in predictions)
        timings = _object(row.get("timings", {}), "timings")
        decisions = _decisions(row)
        samples.append(
            MetricSample(
                reference.case_id,
                str(reference.file),
                "evaluation",
                "completed",
                reference.window.duration_seconds,
                _optional(timings, "total_seconds"),
                sum(durations),
                True,
                "analysis_only" if "total_seconds" in timings else "active_speaker_only",
                {"active_speaker_seconds": _number(timings["deeptalk_seconds"], "deeptalk_seconds")}
                if "deeptalk_seconds" in timings
                else {},
                durations,
                reason_counts=_reason_counts(decisions),
                quality=quality,
            )
        )
    return tuple(samples)


def _analysis(document: dict[str, object]) -> MetricSample:
    windows = _rows(document, "score_windows")
    if not windows:
        raise ValueError("analysis requires observed score-window coverage")
    start = _number(windows[0].get("source_start_seconds"), "window start")
    end = start
    for window in windows:
        current = _number(window.get("source_start_seconds"), "window start")
        if not math.isclose(current, end, rel_tol=0, abs_tol=1e-6):
            raise ValueError("analysis score windows must be contiguous")
        next_end = _number(window.get("source_end_seconds"), "window end")
        if next_end <= current:
            raise ValueError("score-window end must follow its start")
        end = next_end
    selections = _rows(document, "selected_intervals")
    intervals = tuple(
        EvaluationInterval(
            _number(row.get("source_start_seconds"), "selection start"),
            _number(row.get("source_end_seconds"), "selection end"),
        )
        for row in selections
    )
    previous = start
    for interval in intervals:
        if interval.start_seconds < previous or interval.end_seconds > end + 1e-6:
            raise ValueError(
                "selections must be ordered, non-overlapping and within analyzed coverage"
            )
        previous = interval.end_seconds
    timings = _object(document.get("timings", {}), "timings")
    sync = document.get("synchronization")
    stages = {
        target: _number(timings[key], key)
        for key, target in (
            ("deeptalk_seconds", "active_speaker_seconds"),
            ("visual_filter_seconds", "visual_filter_seconds"),
        )
        if key in timings
    }
    if sync is not None:
        sync_row = _object(sync, "synchronization")
        if "elapsed_seconds" in sync_row:
            stages["synchronization_seconds"] = _number(sync_row["elapsed_seconds"], "sync elapsed")
    issues = document.get("issues", [])
    if not isinstance(issues, list) or not all(isinstance(item, str) for item in issues):
        raise TypeError("analysis issues must be an array of strings")
    return MetricSample(
        "1",
        _text(document.get("source"), "source"),
        "analysis",
        "completed",
        end - start,
        _optional(timings, "total_seconds"),
        sum(item.duration_seconds for item in intervals),
        not {
            "no_video_frames",
            "audio_ended_before_video",
            "video_ended_before_audio",
        }.intersection(issues),
        "analysis_only",
        stages,
        tuple(item.duration_seconds for item in intervals),
        reason_counts=_reason_counts(_decisions(document)),
    )


def _decisions(document: dict[str, object]) -> list[dict[str, object]]:
    visual = document.get("visual_filter")
    if visual is not None:
        return _rows(_object(visual, "visual_filter"), "decisions")
    runs = document.get("candidate_runs")
    if runs is None and document.get("diagnostics") is not None:
        runs = _object(document["diagnostics"], "diagnostics").get("candidate_runs", [])
    base = _rows({"runs": [] if runs is None else runs}, "runs")
    synchronization = document.get("synchronization")
    if synchronization is None:
        return base
    return [row for row in base if row.get("status") != "candidate"] + _rows(
        _object(synchronization, "synchronization"), "decisions"
    )


def _reason_counts(rows: list[dict[str, object]]) -> dict[str, int]:
    reasons: Counter[str] = Counter()
    for row in rows:
        if row.get("status") == "candidate":
            continue
        values = row.get("reason_codes", [])
        if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
            raise TypeError("reason_codes must be an array of strings")
        reasons.update(values)
    return dict(reasons)


def _flame(row: dict[str, object], index: int) -> MetricSample:
    count, estimated = row.get("frame_count"), row.get("estimated_count")
    if (
        type(count) is not int
        or type(estimated) is not int
        or count < 1
        or not 0 <= estimated <= count
    ):
        raise ValueError("FLAME counts require 0 <= estimated_count <= positive frame_count")
    elapsed = _number(row.get("processing_seconds"), "processing_seconds")
    return MetricSample(
        str(index),
        _text(row.get("source"), "source"),
        "flame",
        "completed",
        processing_seconds=elapsed,
        timing_scope="smirk_extract_including_hashing",
        stage_seconds={"smirk_seconds": elapsed},
        frame_count=count,
        estimated_count=estimated,
    )
