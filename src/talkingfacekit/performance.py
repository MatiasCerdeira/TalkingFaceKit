"""Measure the sequential analysis workflow and persist reproducible timing records.

This application boundary performs media/model access through the existing public runner.
It does not change model scheduling, selection policy or the analysis-result schema.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import platform
import statistics
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile

from talkingfacekit.analysis import AnalysisConfig, VideoAnalysisResult
from talkingfacekit.collection import TalkingFaceCollection
from talkingfacekit.io.analysis import _replace_file, _write_json
from talkingfacekit.io.provenance import code_revision
from talkingfacekit.processing import VideoAnalyzer
from talkingfacekit.sequence import TalkingFaceSequence


@dataclass
class _Trial:
    source: str
    repetition: int
    phase: str
    started_at_utc: str
    status: str = "failed"
    error_type: str | None = None
    error_message: str | None = None
    start_seconds: float = 0.0
    end_seconds: float | None = None
    media_seconds: float | None = None
    inspection_seconds: float = 0.0
    analysis_seconds: float = 0.0
    active_speaker_seconds: float = 0.0
    synchronization_seconds: float = 0.0
    visual_filter_seconds: float = 0.0
    processing_seconds: float = 0.0
    real_time_factor: float | None = None
    seconds_per_video_minute: float | None = None
    selected_seconds: float = 0.0
    synchronization_candidate_seconds: float = 0.0
    usable_for_estimate: bool = False
    issues: tuple[str, ...] = ()
    selected_segment_durations_seconds: tuple[float, ...] = ()
    decision_reason_counts: dict[str, int] = field(default_factory=dict)
    analysis_output: str | None = None


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _environment() -> dict[str, object]:
    packages: dict[str, str | None] = {}
    for name in (
        "talkingfacekit",
        "av",
        "numpy",
        "deeptalk-asd",
        "inspireface",
        "scenedetect",
        "onnxruntime",
        "torch",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "packages": packages,
        "code_revision": code_revision(),
        "environment_variables": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "DEEPTALK_ASD_OFFLINE",
                "DEEPTALK_ASD_CACHE_DIR",
                "INSPIREFACE_RESOURCE_PATH",
            )
        },
    }


def _measure(
    path: Path,
    repetition: int,
    analyzer: VideoAnalyzer,
    start_seconds: float,
    duration_seconds: float | None,
) -> tuple[_Trial, dict[str, object], VideoAnalysisResult | None]:
    trial = _Trial(str(path), repetition, "first_pass" if repetition == 1 else "repeat", _now())
    trial.start_seconds = start_seconds
    source_info: dict[str, object] = {}
    started = time.perf_counter()
    inspection_finished: float | None = None
    result: VideoAnalysisResult | None = None
    try:
        sequence = TalkingFaceSequence.from_video(path)
        source_info["metadata"] = asdict(sequence.source.metadata)
        end = None if duration_seconds is None else start_seconds + duration_seconds
        # Metadata only decides whether to request EOF; it is never a measured duration.
        reported_duration = sequence.source.metadata.stream_duration_seconds
        if end is not None and reported_duration is not None and end >= reported_duration:
            end = None
        sequence = sequence.clip(start_seconds, end)
        trial.end_seconds = end
        inspection_finished = time.perf_counter()
        trial.inspection_seconds = inspection_finished - started
        result = analyzer.analyze(sequence)
        trial.processing_seconds = time.perf_counter() - started
        _complete_trial(trial, result)
        source_info["backend_provenance"] = asdict(result.active_speaker.provenance)
        source_info["syncnet_checkpoint_sha256"] = (
            None if result.synchronization is None else result.synchronization.model_sha256
        )
    except Exception as error:  # noqa: BLE001 - Persist per-video failures and continue the folder.
        trial.status = "failed"
        trial.usable_for_estimate = False
        trial.real_time_factor = None
        trial.seconds_per_video_minute = None
        trial.processing_seconds = time.perf_counter() - started
        if inspection_finished is None:
            trial.inspection_seconds = trial.processing_seconds
        trial.error_type = type(error).__name__
        trial.error_message = str(error)
    return trial, source_info, result if trial.status == "completed" else None


def _complete_trial(trial: _Trial, result: VideoAnalysisResult) -> None:
    trial.analysis_seconds = result.timings.total_seconds
    trial.active_speaker_seconds = result.timings.active_speaker_seconds
    trial.visual_filter_seconds = result.timings.visual_filter_seconds
    trial.synchronization_seconds = (
        0.0 if result.synchronization is None else result.synchronization.elapsed_seconds
    )
    trial.selected_seconds = sum(item.duration_seconds for item in result.selected_segments)
    trial.selected_segment_durations_seconds = tuple(
        item.duration_seconds for item in result.selected_segments
    )
    trial.decision_reason_counts = dict(
        Counter(
            reason
            for segment in result.segments
            for reason in segment.reason_codes
            if segment.status != "candidate"
        )
    )
    trial.synchronization_candidate_seconds = (
        sum(
            item.duration_seconds
            for item in result.active_speaker.candidate_runs
            if item.status == "candidate"
        )
        if result.synchronization is not None
        else 0.0
    )
    trial.issues = result.active_speaker.issues
    # The backend's complete score-window timeline is authoritative, including empty scores.
    end = result.start_seconds
    for window in result.active_speaker.score_windows:
        if not math.isclose(window.source_start_seconds, end, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("performance measurement requires contiguous score windows")
        end = window.source_end_seconds
    duration = end - result.start_seconds
    if duration <= 0:
        raise ValueError("performance measurement requires a positive analyzed media duration")
    trial.media_seconds = duration
    trial.real_time_factor = trial.processing_seconds / duration
    trial.seconds_per_video_minute = trial.real_time_factor * 60
    trial.usable_for_estimate = not {
        "no_video_frames",
        "audio_ended_before_video",
        "video_ended_before_audio",
    }.intersection(trial.issues)
    trial.status = "completed"


def _summary(trials: list[_Trial], estimate_minutes: float | None) -> dict[str, object]:
    valid = [item for item in trials if item.status == "completed" and item.usable_for_estimate]
    media = sum(item.media_seconds or 0.0 for item in valid)
    elapsed = sum(item.processing_seconds for item in valid)
    rates = [
        item.seconds_per_video_minute for item in valid if item.seconds_per_video_minute is not None
    ]
    rate = elapsed / media * 60 if media > 0 else None
    return {
        "successful_trials": sum(item.status == "completed" for item in trials),
        "failed_trials": sum(item.status == "failed" for item in trials),
        "trials_used_for_estimate": len(valid),
        "total_media_seconds": media,
        "total_processing_seconds": elapsed,
        "real_time_factor": None if rate is None else rate / 60,
        "seconds_per_video_minute": rate,
        "median_seconds_per_video_minute": statistics.median(rates) if rates else None,
        "min_seconds_per_video_minute": min(rates) if rates else None,
        "max_seconds_per_video_minute": max(rates) if rates else None,
        "stdev_seconds_per_video_minute": statistics.stdev(rates) if len(rates) > 1 else None,
        "estimated_processing_seconds": (
            None if rate is None or estimate_minutes is None else rate * estimate_minutes
        ),
    }


def _write_csv(trials: list[_Trial], path: Path, *, overwrite: bool) -> None:
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=list(_Trial.__dataclass_fields__))
            writer.writeheader()
            writer.writerows(asdict(item) for item in trials)
        if overwrite:
            _replace_file(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def measure_performance(
    source: str | Path,
    output_path: str | Path,
    config: AnalysisConfig | None = None,
    *,
    start_seconds: float = 0.0,
    duration_seconds: float | None = 60.0,
    repetitions: int = 3,
    recursive: bool = False,
    estimate_minutes: float | None = None,
    overwrite: bool = False,
    on_progress: Callable[[str], None] | None = None,
    save_analysis: bool = False,
) -> Path:
    """Time one video or a folder through the existing sequential analysis runner.

    Parameters
    ----------
    source, output_path
        Local video or folder and destination JSON. A sibling CSV is also written. Existing
        outputs require ``overwrite=True``. Both are checkpointed after each completed attempt.
    config
        Same selection, visual and optional SyncNet settings as ordinary analysis.
    start_seconds, duration_seconds
        Source-time sample start and maximum length in seconds. ``None`` requests EOF. Short
        videos use EOF when metadata indicates the requested sample reaches the end; rates use
        analyzed score-window coverage, never the metadata duration or selected-segment duration.
    repetitions
        Positive pass count. Pass one and later passes are summarized separately. Repeats reuse
        the process and optional SyncNet model; DeepTalk state is reconstructed for each video.
    recursive
        Include subfolders when discovering videos.
    estimate_minutes
        Optional positive target source minutes for a linear sequential-processing projection.
        It excludes shared initialization, hashing, logging and output generation.
    overwrite
        Allow replacement of existing JSON and CSV destinations.
    on_progress
        Optional textual progress callback, called after checkpointing. Errors propagate.
    save_analysis
        Save full evidence and diagnostic HTML under ``videos/`` after each timed analysis.
        Requires one repetition. Output errors propagate; saving never changes inference time.

    Returns
    -------
    pathlib.Path
        JSON with per-attempt times, failures, weighted rates, environment and source hashes.
        Inspection and analysis are timed; report generation, hashing and process startup are
        excluded. Shared runner construction is recorded once, separately from per-video costs.

    Raises
    ------
    ValueError
        If bounds, counts, output suffix or the discovered collection are invalid.
    FileExistsError
        If either output exists without explicit overwrite.
    Exception
        Setup, output and callback errors propagate. Per-video exceptions are recorded and the
        next video is attempted. Interruptions retain the last completed checkpoint.

    Notes
    -----
    This measures selection analysis, not SMIRK/FLAME extraction or HTML rendering. Use prepared
    local models in offline mode for repeatable measurements. Pass one is not a guaranteed cold
    hardware/filesystem cache. No model downloads or device changes are managed here.
    """
    run_started = time.perf_counter()
    if not math.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError("start_seconds must be finite and non-negative")
    for name, value in (
        ("duration_seconds", duration_seconds),
        ("estimate_minutes", estimate_minutes),
    ):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    if save_analysis and repetitions != 1:
        raise ValueError("save_analysis requires exactly one repetition")
    resolved_config = AnalysisConfig() if config is None else config
    if not isinstance(resolved_config, AnalysisConfig):
        raise TypeError("config must be an AnalysisConfig or None")
    path = Path(source).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    collection = (
        TalkingFaceCollection.from_folder(path, recursive=recursive)
        if path.is_dir()
        else TalkingFaceCollection.from_videos([path])
    )
    if not collection:
        raise ValueError("performance measurement requires at least one video")
    output = Path(output_path).expanduser().resolve()
    if output.suffix.lower() != ".json":
        raise ValueError("performance output must end in .json")
    csv_path = output.with_suffix(".csv")
    for destination in (output, csv_path):
        if destination in {item.resolve() for item in collection} or (
            resolved_config.syncnet_model is not None
            and destination == resolved_config.syncnet_model.resolve()
        ):
            raise ValueError("performance output must differ from input assets")
        if destination.is_dir():
            raise IsADirectoryError(destination)
        if destination.exists() and not overwrite:
            raise FileExistsError(destination)
    analysis_outputs = (
        tuple(
            output.parent / "videos" / f"{index:04d}-{video.stem}.json"
            for index, video in enumerate(collection, 1)
        )
        if save_analysis
        else ()
    )
    for destination in analysis_outputs:
        for asset in (destination, destination.with_suffix(".html")):
            if asset.resolve() in {item.resolve() for item in collection}:
                raise ValueError("analysis output must differ from input videos")
            if asset.exists() and not overwrite:
                raise FileExistsError(asset)
    output.parent.mkdir(parents=True, exist_ok=True)
    trials: list[_Trial] = []
    sources: dict[str, dict[str, object]] = {}
    document: dict[str, object] = {
        "schema_version": 1,
        "kind": "talkingfacekit.performance",
        "started_at_utc": _now(),
        "status": "running",
        "environment": _environment(),
        "config": {
            **asdict(resolved_config),
            "syncnet_model": (
                None
                if resolved_config.syncnet_model is None
                else str(resolved_config.syncnet_model.resolve())
            ),
        },
        "sampling": {
            "start_seconds": start_seconds,
            "duration_seconds": duration_seconds,
            "repetitions": repetitions,
            "estimate_minutes": estimate_minutes,
        },
        "planned_trials": len(collection) * repetitions,
        "input_sources": [str(item) for item in collection],
        "sources": sources,
        "runner_initialization_seconds": 0.0,
        "hashing_seconds": 0.0,
        "save_analysis": save_analysis,
        "measurement_scope": {
            "processing_seconds": "source inspection plus configured analysis; includes per-video DeepTalk construction",
            "media_seconds": "contiguous active-speaker score-window coverage on the source timeline",
            "shared_initialization": "one VideoAnalyzer construction per run; excluded from per-video rates",
            "excluded_from_rates": [
                "source hashing",
                "record persistence",
                "HTML rendering",
                "SMIRK/FLAME extraction",
            ],
            "run_wall_seconds": "function entry through final checkpoint preparation; excludes final publication",
            "repeat_semantics": "same process and optional SyncNet instance; fresh DeepTalk state per source; no cache reset",
        },
    }

    def checkpoint(*, replace: bool = True) -> None:
        document["trials"] = [asdict(item) for item in trials]
        document["summary"] = {
            phase: _summary([item for item in trials if item.phase == phase], estimate_minutes)
            for phase in ("first_pass", "repeat")
        }
        _write_json(document, output, overwrite=replace)
        _write_csv(trials, csv_path, overwrite=replace)

    checkpoint(replace=overwrite)
    try:
        initialization_started = time.perf_counter()
        try:
            analyzer = VideoAnalyzer(resolved_config)
        finally:
            document["runner_initialization_seconds"] = time.perf_counter() - initialization_started
        for repetition in range(1, repetitions + 1):
            for index, video in enumerate(collection):
                trial, source_info, analysis = _measure(
                    video, repetition, analyzer, start_seconds, duration_seconds
                )
                trials.append(trial)
                sources.setdefault(str(video), {}).update(source_info)
                checkpoint()
                if save_analysis and analysis is not None:
                    saved = analysis.save(analysis_outputs[index], overwrite=overwrite)
                    analysis.render_report(saved.with_suffix(".html"), overwrite=overwrite)
                    trial.analysis_output = str(saved)
                    checkpoint()
                if on_progress is not None:
                    rate = trial.seconds_per_video_minute
                    detail = f"{rate:.2f} s/video-min" if rate is not None else trial.error_message
                    on_progress(
                        f"[{len(trials)}/{len(collection) * repetitions}] {video.name}: {detail}"
                    )
        # Hash after all inference so an extra full-file read does not warm a timed trial.
        hashing_started = time.perf_counter()
        for video in collection:
            try:
                with video.open("rb") as stream:
                    sources[str(video)]["sha256"] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
            except OSError as error:
                sources[str(video)]["hash_error"] = str(error)
        document["hashing_seconds"] = time.perf_counter() - hashing_started
        document["status"] = (
            "completed_with_errors" if any(t.status == "failed" for t in trials) else "completed"
        )
    except KeyboardInterrupt:
        document["status"] = "interrupted"
        raise
    except Exception as error:
        document["status"] = "failed"
        document["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        document["finished_at_utc"] = _now()
        document["run_wall_seconds"] = time.perf_counter() - run_started
        checkpoint()
    return output
