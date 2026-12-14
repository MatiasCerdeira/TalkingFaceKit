"""Everyday application workflows with shared defaults, measured runs and saved reports."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from talkingfacekit.collection import TalkingFaceCollection
from talkingfacekit.evaluation import EvaluationCaseResult
from talkingfacekit.io.analysis import _write_json
from talkingfacekit.metrics import _number, _object, _rows, _text, load_metrics
from talkingfacekit.performance import measure_performance
from talkingfacekit.rendering.metrics import require_metrics_renderer, save_metrics_report
from talkingfacekit.sequence import TalkingFaceSequence
from talkingfacekit.settings import WorkflowSettings


def create_run_directory(action: str, source: Path, output_dir: Path | None = None) -> Path:
    """Reserve a fresh output directory without replacing any previous run.

    Parameters
    ----------
    action, source
        Command name and input path used to name an automatic directory under ``reports/``.
    output_dir
        Optional new or empty directory. A nonempty directory is rejected before model execution.

    Returns
    -------
    pathlib.Path
        Absolute writable output directory; parent directories are created as needed.

    Raises
    ------
    FileExistsError, NotADirectoryError
        If the explicitly requested destination already contains results or is a file.
    """
    if output_dir is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        output_dir = Path("reports") / f"{action}-{source.stem}-{stamp}"
    directory = output_dir.expanduser().resolve()
    if directory.exists() and not directory.is_dir():
        raise NotADirectoryError(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Output directory is not empty; choose a new directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def run_analysis_workflow(
    source: Path,
    directory: Path,
    settings: WorkflowSettings,
    *,
    measure: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> Path:
    """Analyze a video or folder once, or measure repeated samples, then export metrics.

    Parameters
    ----------
    source, directory
        Local video/folder and fresh output directory from ``create_run_directory``.
    settings
        Identical selection settings for analysis and measurement. Ordinary analysis processes
        complete videos once and saves evidence and diagnostic HTML. Measurement uses configured
        samples/repetitions without writing large evidence files.
    measure
        Select the repeated measurement workflow instead of ordinary complete-video analysis.
    on_progress
        Optional callback after each persisted attempt; exceptions propagate.

    Returns
    -------
    pathlib.Path
        ``performance.json`` with per-attempt metrics. Offline graphs and CSV/JSON exports are
        generated under ``graficos/`` without executing models again. Per-video errors remain
        recorded; callers inspect the result's status to choose their exit code.

    Raises
    ------
    OSError, ImportError, TypeError, ValueError
        If configuration, dependencies, paths or persistence are invalid. Renderer availability
        is checked before expensive analysis. Completed checkpoints survive later report errors.
    """
    require_metrics_renderer()
    output = measure_performance(
        source,
        directory / "performance.json",
        settings.analysis,
        duration_seconds=settings.sample_seconds if measure else None,
        repetitions=settings.repetitions if measure else 1,
        recursive=settings.recursive,
        save_analysis=not measure,
        on_progress=on_progress,
    )
    save_metrics_report([output], directory / "graficos")
    return output


def extract_selected_flame(
    result_path: Path,
    directory: Path,
    settings: WorkflowSettings,
    *,
    on_progress: Callable[[str], None] | None = None,
) -> Path:
    """Extract SMIRK parameters only for intervals selected in saved analysis evidence.

    Parameters
    ----------
    result_path
        Single analysis JSON or a completed everyday run directory. Saved source hashes are
        verified before model loading. Performance-only measurements have no selected evidence.
    directory, settings
        Fresh output folder and extraction settings. Default SMIRK assets are resolved from the
        checkout or cache and downloaded if needed.
    on_progress
        Optional message after each saved interval. Exceptions propagate.

    Returns
    -------
    pathlib.Path
        Incremental ``flame.json`` with interval times, frame counts, estimation availability
        and NPZ paths. Empty selections load no model. This measures availability, not geometric
        accuracy; SMIRK does not enforce the selected face ID in multi-person images.

    Raises
    ------
    OSError, ImportError, TypeError, ValueError
        If sources changed, evidence is missing, assets are unavailable or extraction fails.
        Completed interval archives and their summary remain available after later failures.
    """
    from talkingfacekit.integrations.model_assets import resolve_smirk_assets
    from talkingfacekit.integrations.smirk import SmirkEncoder

    require_metrics_renderer()
    run_started = time.perf_counter()
    inputs = _analysis_inputs(result_path)
    selections: list[tuple[Path, float, float, int]] = []
    hashes: dict[Path, str] = {}
    for path in inputs:
        load_metrics(path)
        document = _object(json.loads(path.read_text(encoding="utf-8")), "analysis")
        if document.get("schema_version") != 1 or "selected_intervals" not in document:
            raise ValueError(f"Expected saved analysis evidence: {path}")
        source = Path(_text(document.get("source"), "source")).resolve()
        digest = _text(document.get("source_sha256"), "source_sha256")
        if source in hashes and hashes[source] != digest:
            raise ValueError(f"Conflicting source hashes: {source}")
        hashes[source] = digest
        for row in _rows(document, "selected_intervals"):
            start = _number(row.get("source_start_seconds"), "selection start")
            end = _number(row.get("source_end_seconds"), "selection end")
            if end <= start or type(row.get("face_id")) is not int:
                raise ValueError("Selected intervals require ordered bounds and an integer face ID")
            selections.append((source, start, end, cast(int, row["face_id"])))
    output = directory / "flame.json"
    document_out: dict[str, object] = {
        "schema_version": 1,
        "kind": "talkingfacekit.flame_collection",
        "status": "running",
        "selected_face_identity_enforced": False,
        "inputs": [str(path) for path in inputs],
        "intervals": [],
        "initialization_seconds": 0.0,
        "source_verification_seconds": 0.0,
    }
    _write_json(document_out, output, overwrite=False)
    completed: list[dict[str, object]] = []
    try:
        if selections:
            verification_started = time.perf_counter()
            for source, digest in hashes.items():
                with source.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        raise ValueError(f"Source SHA-256 mismatch: {source}")
            document_out["source_verification_seconds"] = time.perf_counter() - verification_started
            initialization_started = time.perf_counter()
            checkpoint, landmarker = resolve_smirk_assets(
                settings.smirk_checkpoint, settings.landmarker_model, config_dir=settings.config_dir
            )
            for asset in (checkpoint, landmarker):
                if not asset.is_file():
                    raise FileNotFoundError(f"Local model is missing: {asset}")
            encoder = SmirkEncoder(checkpoint, device=settings.device)
            document_out["initialization_seconds"] = time.perf_counter() - initialization_started
            for index, (source, start, end, face_id) in enumerate(selections, 1):
                sequence = TalkingFaceSequence.from_video(source).clip(start, end)
                started = time.perf_counter()
                result = encoder.extract(sequence, landmarker_model=landmarker)
                elapsed = time.perf_counter() - started
                saved = result.save(directory / f"{index:04d}-{source.stem}.npz")
                completed.append(
                    {
                        "source": str(source),
                        "start_seconds": start,
                        "end_seconds": end,
                        "requested_face_id": face_id,
                        "processing_seconds": elapsed,
                        "frame_count": result.frame_count,
                        "estimated_count": result.estimated_count,
                        "output": str(saved),
                    }
                )
                document_out["intervals"] = completed
                _write_json(document_out, output, overwrite=True)
                if on_progress is not None:
                    on_progress(
                        f"[{index}/{len(selections)}] {source.name}: {result.estimated_count}/{result.frame_count} frames estimados"
                    )
        document_out["status"] = "completed"
    except BaseException:
        document_out["status"] = "interrupted_or_failed"
        raise
    finally:
        document_out["run_wall_seconds"] = time.perf_counter() - run_started
        _write_json(document_out, output, overwrite=True)
    return output


def run_evaluation_workflow(
    source: Path,
    references: Path,
    directory: Path,
    settings: WorkflowSettings,
    *,
    on_progress: Callable[[str], None] | None = None,
) -> Path:
    """Evaluate annotated windows with the everyday configuration and export quality charts.

    Parameters
    ----------
    source, references
        Local video/folder and reviewed manifest or human annotation JSON/directory. Only
        collection sources with matching labels are evaluated; unmatched sources stay explicit.
    directory, settings
        Fresh run directory and the same selection policies used by ``analizar`` and ``medir``.
    on_progress
        Optional callback after each scored window, without configuring global logging.

    Returns
    -------
    pathlib.Path
        Saved ``evaluation.json``. ``graficos/`` contains recomputed duration-weighted quality
        metrics and figures. Labels and their approved manifest are never modified.

    Raises
    ------
    OSError, ImportError, TypeError, ValueError
        If labels, source hashes, model configuration or output persistence are invalid.
    """
    require_metrics_renderer()
    collection = (
        TalkingFaceCollection.from_folder(source, recursive=settings.recursive)
        if source.is_dir()
        else TalkingFaceCollection.from_videos([source])
    )

    def progress(case: EvaluationCaseResult) -> None:
        if on_progress is not None:
            on_progress(
                f"Evaluado: {case.reference.file} · {case.reference.window.start_seconds:g}–{case.reference.window.end_seconds:g} s"
            )

    result = collection.evaluate(
        references,
        videos_dir=source if source.is_dir() else source.parent,
        config=settings.analysis,
        on_progress=progress,
    )
    output = result.save(directory / "evaluation.json")
    save_metrics_report([output], directory / "graficos")
    return output


def _analysis_inputs(path: Path) -> Sequence[Path]:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        return [resolved]
    document = _object(
        json.loads((resolved / "performance.json").read_text(encoding="utf-8")), "run"
    )
    trials = _rows(document, "trials")
    if (
        document.get("kind") != "talkingfacekit.performance"
        or document.get("save_analysis") is not True
    ):
        raise ValueError(
            "This run has no saved analysis evidence. Run analizar before extraer-flame."
        )
    outputs = [
        Path(_text(row["analysis_output"], "analysis_output"))
        for row in trials
        if row.get("analysis_output") is not None
    ]
    if len(outputs) != sum(row.get("status") == "completed" for row in trials):
        raise ValueError(
            "This run has no saved analysis evidence. Run analizar before extraer-flame."
        )
    return outputs
