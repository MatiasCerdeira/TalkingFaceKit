"""Small Spanish command-line surface for everyday project tasks."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from talkingfacekit.metrics import load_metrics, summarize_samples
from talkingfacekit.rendering.metrics import save_metrics_report
from talkingfacekit.settings import load_workflow_settings
from talkingfacekit.workflows import (
    create_run_directory,
    extract_selected_flame,
    run_analysis_workflow,
    run_evaluation_workflow,
)


def main(argv: Sequence[str]) -> int:
    """Run everyday analysis, measurement, chart export or selected-interval extraction.

    Parameters
    ----------
    argv
        Arguments excluding the executable. Technical legacy commands are dispatched by
        ``cli.main`` and remain available under ``avanzado``.

    Returns
    -------
    int
        Zero on success, one for recorded per-video failures and 130 for interruption.
        Invalid inputs exit through argparse with code two. Logging suppression is restored.
    """
    parser = _parser()
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        if args.command == "graficar":
            directory = create_run_directory("graficos", args.result_paths[0], args.output_dir)
            saved = save_metrics_report(args.result_paths, directory)
            print(f"Gráficos y tabla: {saved}")
            return 0
        settings = load_workflow_settings(args.config)
        if not args.input_path.exists():
            raise FileNotFoundError(args.input_path)
        directory = create_run_directory(args.command, args.input_path, args.output_dir)
        print(f"Salida: {directory}")
        if args.command == "evaluar":
            saved = run_evaluation_workflow(
                args.input_path, args.annotations, directory, settings, on_progress=print
            )
            print(f"Evaluación: {saved}")
            print(f"Gráficos de acuerdo humano: {directory / 'graficos' / 'index.html'}")
            return 0
        if args.command == "extraer-flame":
            print(
                "SMIRK estima un rostro por imagen; la identidad del rostro seleccionado no se impone."
            )
            saved = extract_selected_flame(args.input_path, directory, settings, on_progress=print)
            charts = save_metrics_report([saved], directory / "graficos")
            print(f"Parámetros y disponibilidad por frame: {saved}")
            print(f"Gráficos: {charts}")
            return 0
        print(
            "Configuración: DeepTalk"
            + (" + filtro visual" if settings.analysis.visual_policy else "")
            + (" + SyncNet" if settings.analysis.syncnet_model else "")
        )
        if args.command == "medir":
            print(
                f"Muestra: hasta {settings.sample_seconds:g} s/video · {settings.repetitions} pasadas"
            )
        else:
            print("Análisis completo · una pasada · evidencia y tiempos guardados")
        saved = run_analysis_workflow(
            args.input_path, directory, settings, measure=args.command == "medir", on_progress=print
        )
        experiment = load_metrics(saved)
        for phase in dict.fromkeys(sample.phase for sample in experiment.samples):
            summary = summarize_samples(
                tuple(sample for sample in experiment.samples if sample.phase == phase)
            )
            rate = summary["seconds_per_video_minute"]
            print(
                f"{phase}: {rate:.2f} s/min"
                if isinstance(rate, float)
                else f"{phase}: sin tasa válida"
            )
        print(f"Gráficos: {directory / 'graficos' / 'index.html'}")
        print(f"Registros: {saved}")
        document = json.loads(saved.read_text(encoding="utf-8"))
        return 0 if document["status"] == "completed" else 1
    except KeyboardInterrupt:
        print(
            "Interrumpido. Los registros de intentos completados se conservan en la carpeta de salida."
        )
        return 130
    except (OSError, ImportError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    finally:
        logging.disable(previous)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="talkingfacekit",
        description="Analizá videos o carpetas y obtené resultados, tiempos y gráficos.",
        epilog="Parámetros compartidos: talkingfacekit.toml. Herramientas técnicas: talkingfacekit avanzado --help.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="acción")
    for name, description in (
        ("analizar", "Procesar un video o carpeta y guardar resultados, tiempos y gráficos."),
        ("medir", "Medir muestras con repeticiones y generar gráficos de rendimiento."),
        (
            "evaluar",
            "Comparar ventanas anotadas con la selección y generar precisión, recall y F1.",
        ),
        (
            "extraer-flame",
            "Extraer parámetros de los intervalos seleccionados en un análisis guardado.",
        ),
    ):
        command = commands.add_parser(name, help=description, description=description)
        command.add_argument(
            "input_path",
            metavar="entrada",
            type=Path,
            help="Video/carpeta; para FLAME, análisis JSON o carpeta de corrida.",
        )
        command.add_argument(
            "--salida",
            dest="output_dir",
            metavar="SALIDA",
            type=Path,
            help="Carpeta nueva o vacía; por defecto reports/ con nombre automático.",
        )
        command.add_argument(
            "--config",
            type=Path,
            help="Configuración TOML; por defecto talkingfacekit.toml si existe.",
        )
        if name == "evaluar":
            command.add_argument(
                "--anotaciones",
                dest="annotations",
                metavar="ANOTACIONES",
                type=Path,
                default=Path("benchmark/manifest.json"),
                help="Manifiesto o anotaciones humanas; por defecto benchmark/manifest.json.",
            )
    chart = commands.add_parser(
        "graficar", help="Crear gráficos desde resultados JSON guardados, sin ejecutar modelos."
    )
    chart.add_argument(
        "result_paths",
        metavar="resultados",
        type=Path,
        nargs="+",
        help="Uno o más JSON de análisis, rendimiento o evaluación, o carpetas de corrida.",
    )
    chart.add_argument(
        "--salida",
        dest="output_dir",
        metavar="SALIDA",
        type=Path,
        help="Carpeta nueva o vacía para HTML, CSV y JSON.",
    )
    return parser
