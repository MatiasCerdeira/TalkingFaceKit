"""Read the small TOML configuration shared by the everyday command-line workflows."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Literal, cast

from talkingfacekit.active_speaker import CandidatePolicy
from talkingfacekit.analysis import AnalysisConfig
from talkingfacekit.synchronization import SynchronizationPolicy
from talkingfacekit.visual import VisualPolicy


@dataclass(frozen=True)
class WorkflowSettings:
    """Keep validated analysis, measurement and local SMIRK defaults without loading models.

    Attributes
    ----------
    analysis
        Shared selection configuration. Everyday commands enable the visual filter by default.
    sample_seconds, repetitions
        Measurement sample duration in source seconds and sequential pass count.
    recursive
        Whether both video workflows discover descendants of an input folder.
    smirk_checkpoint, landmarker_model, device
        SMIRK asset paths and device used only by facial extraction.
    min_flame_coverage
        Minimum valid FLAME frame fraction for the dataset export API.
    config_dir
        Base directory for the default model paths, or the current directory without a preset.
    """

    analysis: AnalysisConfig = field(
        default_factory=lambda: AnalysisConfig(visual_policy=VisualPolicy())
    )
    sample_seconds: float = 60.0
    repetitions: int = 3
    recursive: bool = False
    smirk_checkpoint: Path = Path("models/smirk/SMIRK_em1.pt")
    landmarker_model: Path = Path("models/face_landmarker.task")
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    min_flame_coverage: float = 0.0
    config_dir: Path = Path(".")


def load_workflow_settings(path: Path | None = None) -> WorkflowSettings:
    """Load explicit TOML or an optional ``talkingfacekit.toml`` in the working directory.

    Parameters
    ----------
    path
        Optional required file. Asset paths resolve relative to its parent. Without a file,
        built-in defaults use paths relative to the current working directory.

    Returns
    -------
    WorkflowSettings
        Typed settings with unknown keys, invalid numbers and invalid policies rejected before
        model execution. Only explicitly configured SyncNet checkpoints enable synchronization.

    Raises
    ------
    OSError, ValueError, TypeError
        If the explicit file is missing or its TOML, keys, values or policies are invalid.
    """
    config_path = Path("talkingfacekit.toml") if path is None else path.expanduser()
    if path is None and not config_path.exists():
        return WorkflowSettings()
    with config_path.open("rb") as stream:
        document = cast(dict[str, object], tomllib.load(stream))
    _keys(
        document,
        {
            "analysis",
            "measurement",
            "candidate_policy",
            "visual_policy",
            "synchronization_policy",
            "smirk",
            "export",
        },
    )
    analysis = _section(document, "analysis", {"visual_filter", "syncnet_model", "recursive"})
    measurement = _section(document, "measurement", {"sample_seconds", "repetitions"})
    smirk = _section(document, "smirk", {"checkpoint", "landmarker", "device"})
    export = _section(document, "export", {"min_flame_coverage"})
    min_flame_coverage = _number(export.get("min_flame_coverage", 0.0), "min_flame_coverage")
    if not 0 <= min_flame_coverage <= 1:
        raise ValueError("min_flame_coverage must be in [0, 1]")
    visual_enabled = _boolean(analysis.get("visual_filter", True), "visual_filter")
    recursive = _boolean(analysis.get("recursive", False), "recursive")
    sample = _number(measurement.get("sample_seconds", 60), "sample_seconds")
    repetitions = measurement.get("repetitions", 3)
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    if sample <= 0:
        raise ValueError("sample_seconds must be positive")
    visual_values = _policy(document, "visual_policy", {item.name for item in fields(VisualPolicy)})
    if visual_values and not visual_enabled:
        raise ValueError("visual_policy requires analysis.visual_filter = true")
    root = config_path.resolve().parent
    syncnet = _path(root, analysis.get("syncnet_model"), "syncnet_model")
    device = smirk.get("device", "cpu")
    if device not in {"cpu", "cuda", "mps"}:
        raise ValueError("smirk.device must be cpu, cuda or mps")
    return WorkflowSettings(
        analysis=AnalysisConfig(
            candidate_policy=CandidatePolicy(
                **_policy(
                    document, "candidate_policy", {item.name for item in fields(CandidatePolicy)}
                )
            ),
            visual_policy=VisualPolicy(**visual_values) if visual_enabled else None,
            syncnet_model=syncnet,
            synchronization_policy=SynchronizationPolicy(
                **_policy(
                    document,
                    "synchronization_policy",
                    {item.name for item in fields(SynchronizationPolicy)},
                )
            ),
        ),
        sample_seconds=sample,
        repetitions=repetitions,
        recursive=recursive,
        smirk_checkpoint=_path(
            root, smirk.get("checkpoint", "models/smirk/SMIRK_em1.pt"), "checkpoint"
        )
        or root / "models/smirk/SMIRK_em1.pt",
        landmarker_model=_path(
            root, smirk.get("landmarker", "models/face_landmarker.task"), "landmarker"
        )
        or root / "models/face_landmarker.task",
        device=device,
        min_flame_coverage=min_flame_coverage,
        config_dir=root,
    )


def resolve_analysis_config(
    config: AnalysisConfig | None,
    *,
    config_file: str | Path | None,
    min_duration_seconds: float | None,
    min_face_coverage: float | None,
    visual_filter: bool | None,
    check_sync: bool | None,
) -> AnalysisConfig:
    """Merge explicitly supplied Python options with existing policies or a TOML preset."""
    if config is not None and not isinstance(config, AnalysisConfig):
        raise TypeError("config must be an AnalysisConfig or None")
    if config_file is not None:
        if config is not None:
            raise ValueError("pass either config or config_file")
        config = load_workflow_settings(Path(config_file)).analysis
    base = AnalysisConfig() if config is None else config
    policy = replace(
        base.candidate_policy,
        minimum_duration_seconds=(
            base.candidate_policy.minimum_duration_seconds
            if min_duration_seconds is None
            else _number(min_duration_seconds, "min_duration_seconds")
        ),
        minimum_face_coverage=(
            base.candidate_policy.minimum_face_coverage
            if min_face_coverage is None
            else _number(min_face_coverage, "min_face_coverage")
        ),
    )
    visual = base.visual_policy
    if visual_filter is not None:
        visual = (visual or VisualPolicy()) if _boolean(visual_filter, "visual_filter") else None
    syncnet = base.syncnet_model
    sync_policy = base.synchronization_policy
    if check_sync is not None:
        if not _boolean(check_sync, "check_sync"):
            syncnet = None
            sync_policy = SynchronizationPolicy()
        elif syncnet is None:
            from talkingfacekit.integrations.model_assets import SYNCNET, require_model

            syncnet = require_model(SYNCNET)
    return replace(
        base,
        candidate_policy=policy,
        visual_policy=visual,
        syncnet_model=syncnet,
        synchronization_policy=sync_policy,
    )


def _keys(values: dict[str, object], allowed: set[str]) -> None:
    if unknown := set(values) - allowed:
        raise ValueError(f"unknown configuration keys: {', '.join(sorted(unknown))}")


def _section(document: dict[str, object], name: str, allowed: set[str]) -> dict[str, object]:
    value = document.get(name, {})
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a TOML table")
    result = cast(dict[str, object], value)
    _keys(result, allowed)
    return result


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be boolean")
    return value


def _path(root: Path, value: object, name: str) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{name} must be a nonempty path string")
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _policy(document: dict[str, object], name: str, allowed: set[str]) -> dict[str, float]:
    return {
        key: _number(value, f"{name}.{key}")
        for key, value in _section(document, name, allowed).items()
    }
