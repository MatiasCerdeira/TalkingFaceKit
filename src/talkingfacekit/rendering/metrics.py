"""Export offline Plotly metrics reports and machine-readable tables from saved results."""

from __future__ import annotations

import csv
import html
import importlib
import json
import os
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

from talkingfacekit.io.analysis import _replace_file, _write_json
from talkingfacekit.metrics import MetricExperiment, MetricSample, load_metrics, summarize_samples

_COLORS = {
    "first_pass": "#2563eb",
    "repeat": "#0d9488",
    "analysis": "#2563eb",
    "evaluation": "#7c3aed",
}
_PHASE_LABELS = {
    "first_pass": "Primera pasada",
    "repeat": "Repeticiones",
    "analysis": "Análisis",
    "evaluation": "Evaluación",
    "flame": "Extracción FLAME",
}
_STAGES = {
    "inspection_seconds": "Inspección",
    "active_speaker_seconds": "DeepTalk",
    "synchronization_seconds": "SyncNet",
    "visual_filter_seconds": "Filtro visual",
    "smirk_seconds": "Extracción SMIRK (incluye hash)",
}


def require_metrics_renderer() -> str:
    """Load the declared rendering extra before starting expensive analysis.

    Returns
    -------
    str
        Embedded Plotly JavaScript for a network-independent report. No models are loaded.

    Raises
    ------
    ImportError
        If the optional ``rendering`` extra has not been installed.
    """
    try:
        module = importlib.import_module("plotly.offline")
    except ImportError as error:
        raise ImportError(
            "Metrics charts require the existing extra: uv sync --extra active-speaker-deeptalk --extra rendering --inexact"
        ) from error
    return cast(Callable[[], str], module.get_plotlyjs)()


def save_metrics_report(
    result_paths: Sequence[str | Path],
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Export validated metrics as offline HTML, JSON and CSV without rerunning inference.

    Parameters
    ----------
    result_paths
        Saved performance, single-analysis or evaluated benchmark JSON files, or run directories.
        Each experiment and phase is summarized separately; incompatible configurations are
        never silently pooled. Duplicate input paths are rejected.
    output_dir
        Directory for ``index.html``, ``metrics.json`` and ``metrics.csv``. Charts support local
        SVG download through their camera buttons. Inputs and video assets are not modified.
    overwrite
        Allow atomic replacement of each existing export after validation.

    Returns
    -------
    pathlib.Path
        Self-contained HTML report, including charts, counts, provenance and an accessible table.
        Missing values remain blank/``null``; zero selection is a measured zero.

    Raises
    ------
    OSError, ImportError, TypeError, ValueError
        If input validation, dependency loading or output publication fails. Three exports are
        individually atomic, not a multi-file transaction.
    """
    if not result_paths:
        raise ValueError("at least one saved result is required")
    experiments = [load_metrics(path) for path in result_paths]
    inputs = {item.path.resolve() for item in experiments}
    if len(inputs) != len(experiments):
        raise ValueError("duplicate metrics inputs would count the same experiment twice")
    directory = Path(output_dir).expanduser().resolve()
    targets = [directory / name for name in ("index.html", "metrics.json", "metrics.csv")]
    sources = {Path(sample.source).resolve() for item in experiments for sample in item.samples}
    for target in targets:
        if target in inputs | sources:
            raise ValueError("metrics output must differ from inputs and source media")
        if target.exists() and not overwrite:
            raise FileExistsError(target)
        if target.is_dir():
            raise IsADirectoryError(target)
    plotly = require_metrics_renderer()
    document = {
        "schema_version": 1,
        "kind": "talkingfacekit.metrics",
        "experiments": [
            {
                "input": str(item.path),
                "kind": item.kind,
                "provenance": item.provenance,
                "samples": [asdict(sample) for sample in item.samples],
                "summaries": {
                    phase: summarize_samples(
                        tuple(sample for sample in item.samples if sample.phase == phase)
                    )
                    for phase in dict.fromkeys(sample.phase for sample in item.samples)
                },
            }
            for item in experiments
        ],
    }
    figures: list[dict[str, object]] = []
    sections = [_section(item, index, figures) for index, item in enumerate(experiments)]
    template = Path(__file__).with_name("_metrics.html").read_text(encoding="utf-8")
    payload = (
        json.dumps(figures, allow_nan=False, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    rendered = (
        template.replace("<!--SECTIONS-->", "".join(sections))
        .replace("<!--FIGURES-->", payload)
        .replace("<!--PLOTLY-->", plotly)
    )
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(document, targets[1], overwrite=overwrite)
    _write_table(experiments, targets[2], overwrite=overwrite)
    _publish(rendered, targets[0], overwrite=overwrite)
    return targets[0]


def _publish(content: str, path: Path, *, overwrite: bool) -> None:
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        if overwrite:
            _replace_file(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_table(experiments: list[MetricExperiment], path: Path, *, overwrite: bool) -> None:
    import io

    stream = io.StringIO(newline="")
    columns = [
        "experiment",
        "sample_id",
        "source",
        "phase",
        "status",
        "timing_scope",
        "usable_for_estimate",
        "media_seconds",
        "processing_seconds",
        "seconds_per_video_minute",
        "selected_seconds",
        "selection_yield",
        "precision",
        "recall",
        "f1",
        "frame_count",
        "estimated_count",
        "estimation_availability",
        *_STAGES,
    ]
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for experiment in experiments:
        for sample in experiment.samples:
            quality = sample.quality
            denominator = (
                0.0
                if quality is None
                else 2 * quality.true_positive_seconds
                + quality.false_positive_seconds
                + quality.false_negative_seconds
            )
            writer.writerow(
                {
                    "experiment": str(experiment.path),
                    "sample_id": sample.sample_id,
                    "source": sample.source,
                    "phase": sample.phase,
                    "status": sample.status,
                    "timing_scope": sample.timing_scope,
                    "usable_for_estimate": sample.usable_for_estimate,
                    "media_seconds": sample.media_seconds,
                    "processing_seconds": sample.processing_seconds,
                    "seconds_per_video_minute": _rate(sample),
                    "selected_seconds": sample.selected_seconds,
                    "selection_yield": _yield(sample),
                    "precision": None if quality is None else quality.precision,
                    "recall": None if quality is None else quality.recall,
                    "f1": 2 * quality.true_positive_seconds / denominator
                    if quality is not None and denominator
                    else None,
                    "frame_count": sample.frame_count,
                    "estimated_count": sample.estimated_count,
                    "estimation_availability": sample.estimated_count / sample.frame_count
                    if sample.estimated_count is not None and sample.frame_count
                    else None,
                    **sample.stage_seconds,
                }
            )
    _publish(stream.getvalue(), path, overwrite=overwrite)


def _rate(sample: MetricSample) -> float | None:
    return (
        60 * sample.processing_seconds / sample.media_seconds
        if sample.status == "completed"
        and sample.usable_for_estimate
        and sample.processing_seconds is not None
        and sample.media_seconds
        else None
    )


def _yield(sample: MetricSample) -> float | None:
    return (
        sample.selected_seconds / sample.media_seconds
        if sample.status == "completed"
        and sample.usable_for_estimate
        and sample.selected_seconds is not None
        and sample.media_seconds
        else None
    )


def _display(value: object) -> str:
    return (
        "N/D"
        if value is None
        else f"{value:.2f}"
        if isinstance(value, float)
        else html.escape(str(value))
    )


def _label(sample: MetricSample) -> str:
    return html.escape(
        f"{Path(sample.source).name} · {sample.sample_id} · {_PHASE_LABELS.get(sample.phase, sample.phase)}"
    )


def _quality_card(value: object) -> str:
    if not isinstance(value, dict):
        return ""
    values = cast(dict[str, object], value)
    labels = {"precision": "Precisión", "recall": "Recall", "f1": "F1"}
    text = []
    for key, label in labels.items():
        number = values[key]
        display = f"{number * 100:.2f} %" if isinstance(number, int | float) else "N/D"
        text.append(f"{label}: <b>{display}</b>")
    return "<p>Acuerdo micro · " + " · ".join(text) + "</p>"


def _section(experiment: MetricExperiment, index: int, figures: list[dict[str, object]]) -> str:
    blocks: list[str] = []

    def chart(
        title: str, traces: list[dict[str, object]], x_title: str, y_title: str, **layout: object
    ) -> None:
        identifier = f"chart-{index}-{len(figures)}"
        figures.append(
            {
                "id": identifier,
                "data": traces,
                "layout": {
                    "title": {"text": title, "x": 0.02},
                    "xaxis": {"title": {"text": x_title}, "automargin": True},
                    "yaxis": {
                        "title": {"text": y_title},
                        "rangemode": "tozero",
                        "automargin": True,
                    },
                    "paper_bgcolor": "white",
                    "plot_bgcolor": "#f8fafc",
                    "font": {"family": "Arial", "color": "#183044"},
                    "margin": {"t": 65, "r": 25, "b": 100, "l": 70},
                    "height": 440,
                    **layout,
                },
            }
        )
        blocks.append(
            f'<div class="chart" id="{identifier}" aria-label="{html.escape(title)}"></div>'
        )

    samples = experiment.samples
    timed = [sample for sample in samples if _rate(sample) is not None]
    if timed:
        chart(
            "Segundos de cómputo por minuto de video",
            [
                {
                    "type": "bar",
                    "name": _PHASE_LABELS.get(phase, phase),
                    "x": [_label(s) for s in timed if s.phase == phase],
                    "y": [_rate(s) for s in timed if s.phase == phase],
                    "marker": {"color": _COLORS.get(phase, "#2563eb")},
                }
                for phase in dict.fromkeys(s.phase for s in timed)
            ],
            "Intento",
            "s / minuto de video",
        )
        chart(
            "Duración analizada y tiempo de procesamiento",
            [
                {
                    "type": "scatter",
                    "mode": "markers",
                    "x": [s.media_seconds for s in timed],
                    "y": [s.processing_seconds for s in timed],
                    "text": [_label(s) for s in timed],
                    "marker": {
                        "size": 12,
                        "color": [_COLORS.get(s.phase, "#2563eb") for s in timed],
                    },
                }
            ],
            "Video analizado (s)",
            "Procesamiento (s)",
        )
    staged = [sample for sample in samples if sample.status == "completed" and sample.stage_seconds]
    if staged:
        chart(
            "Costo registrado por etapa",
            [
                {
                    "type": "bar",
                    "name": label,
                    "x": [_label(s) for s in staged],
                    "y": [s.stage_seconds.get(key) for s in staged],
                }
                for key, label in _STAGES.items()
                if any(key in s.stage_seconds for s in staged)
            ],
            "Intento",
            "Tiempo (s)",
            barmode="stack",
        )
    retained = [sample for sample in samples if _yield(sample) is not None]
    if retained:
        chart(
            "Material conservado por intento",
            [
                {
                    "type": "bar",
                    "x": [_label(s) for s in retained],
                    "y": [100 * cast(float, _yield(s)) for s in retained],
                    "marker": {"color": "#0d9488"},
                }
            ],
            "Intento",
            "Duración seleccionada (%)",
            yaxis={"title": {"text": "Duración seleccionada (%)"}, "range": [0, 100]},
        )
    durations = [
        duration
        for sample in samples
        if sample.status == "completed" and sample.segment_durations_seconds is not None
        for duration in sample.segment_durations_seconds
    ]
    if durations:
        chart(
            "Duración de los segmentos seleccionados",
            [{"type": "histogram", "x": durations, "marker": {"color": "#2563eb"}}],
            "Duración del segmento (s)",
            "Cantidad de segmentos",
        )
    reasons: Counter[str] = Counter()
    for sample in samples:
        if sample.status == "completed":
            reasons.update(sample.reason_counts)
    if reasons:
        pairs = reasons.most_common(20)
        chart(
            "Motivos de descarte o incertidumbre · conteos multietiqueta",
            [
                {
                    "type": "bar",
                    "x": [count for _, count in pairs],
                    "y": [html.escape(reason) for reason, _ in pairs],
                    "orientation": "h",
                    "marker": {"color": "#c77816"},
                }
            ],
            "Decisiones con el motivo",
            "Motivo",
            height=max(440, len(pairs) * 30 + 120),
        )
    quality = [sample for sample in samples if sample.quality is not None]
    frames = [sample for sample in samples if sample.frame_count is not None]
    if frames:
        chart(
            "Disponibilidad de parámetros FLAME · no mide exactitud",
            [
                {
                    "type": "bar",
                    "x": [_label(s) for s in frames],
                    "y": [
                        100 * cast(int, s.estimated_count) / cast(int, s.frame_count)
                        for s in frames
                    ],
                    "marker": {"color": "#0d9488"},
                }
            ],
            "Intervalo",
            "Frames con estimación (%)",
            yaxis={"title": {"text": "Frames con estimación (%)"}, "range": [0, 100]},
        )
    if quality:
        chart(
            "Acuerdo temporal con anotaciones humanas",
            [
                {
                    "type": "bar",
                    "name": key,
                    "x": [_label(s) for s in quality],
                    "y": [
                        cast(dict[str, object], summarize_samples((s,))["quality"])[key]
                        for s in quality
                    ],
                }
                for key in ("precision", "recall", "f1")
            ],
            "Ventana evaluada",
            "Proporción",
            barmode="group",
            yaxis={"title": {"text": "Proporción"}, "range": [0, 1]},
        )
    summaries = []
    for phase in dict.fromkeys(s.phase for s in samples):
        summary = summarize_samples(tuple(s for s in samples if s.phase == phase))
        yield_value = summary["selection_yield"]
        quality_value = summary["quality"]
        phase_label = html.escape(_PHASE_LABELS.get(phase, phase))
        summaries.append(
            f'<div class="summary"><h3>{phase_label}</h3><p><b>{summary["completed_attempts"]}</b> completos · <b>{summary["failed_attempts"]}</b> fallidos · {summary["excluded_coverage_attempts"]} excluidos por cobertura</p><p><b>{_display(summary["seconds_per_video_minute"])}</b> s/min · RTF <b>{_display(summary["real_time_factor"])}</b> · {summary["unique_sources"]} fuentes</p><p>Material conservado: {_display(None if yield_value is None else cast(float, yield_value) * 100)} %</p>{_quality_card(quality_value)}</div>'
        )
    rows = "".join(
        f"<tr><td>{html.escape(Path(s.source).name)}</td><td>{html.escape(_PHASE_LABELS.get(s.phase, s.phase))}</td><td>{'Completo' if s.status == 'completed' else 'Fallido'}</td><td>{_display(s.media_seconds)}</td><td>{_display(s.processing_seconds)}</td><td>{_display(_rate(s))}</td><td>{_display(s.selected_seconds)}</td></tr>"
        for s in samples
    )
    provenance = html.escape(json.dumps(experiment.provenance, indent=2, ensure_ascii=False))
    return f'<section><h2>{html.escape(experiment.path.name)}</h2><p class="path">{html.escape(str(experiment.path))} · {experiment.kind}</p><div class="summaries">{"".join(summaries)}</div><div class="charts">{"".join(blocks)}</div><div class="table-wrap"><table><thead><tr><th>Fuente</th><th>Pasada</th><th>Estado</th><th>Video (s)</th><th>Proceso (s)</th><th>s/min</th><th>Seleccionado (s)</th></tr></thead><tbody>{rows}</tbody></table></div><details><summary>Configuración, equipo y alcance de la medición</summary><pre>{provenance}</pre></details></section>'
