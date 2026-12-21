"""Turn selected source segments into linked facial data and optional media files."""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from talkingfacekit.analysis import AnalysisConfig, TalkingFaceSegment, VideoAnalysisResult
from talkingfacekit.collection import (
    AnalysisFailure,
    CollectionAnalysisResult,
    CollectionProgress,
    TalkingFaceCollection,
)
from talkingfacekit.flame import FlameResult
from talkingfacekit.sequence import TalkingFaceSequence
from talkingfacekit.settings import WorkflowSettings, load_workflow_settings

if TYPE_CHECKING:
    from talkingfacekit.integrations.flame import FlameDecoder
    from talkingfacekit.integrations.gnm import GnmHead
    from talkingfacekit.io.audio import WavExport

FlameExtractor = Callable[[TalkingFaceSequence], FlameResult]
"""Estimate facial parameters for a source-timeline sequence, e.g. ``SmirkEncoder.extract``."""

FaceModel = Literal["flame", "gnm"]
SegmentStage = Literal["export", "flame", "wav", "mesh", "gnm", "gnm_mesh", "metadata"]

CLIP_NAME = "clip.mp4"
FLAME_NAME = "flame.npz"
WAV_NAME = "audio.wav"
MESH_NAME = "mesh.npz"
GNM_NAME = "gnm.npz"
GNM_MESH_NAME = "gnm_mesh.npz"
METADATA_NAME = "segment.json"
DATASET_NAME = "dataset.json"
ANALYSIS_DIR = "analysis"
MANIFEST_NAME = "manifest.jsonl"
DATASET_INFO_NAME = "dataset_info.json"
_DATASET_KIND = "talkingfacekit.flame_dataset"


@dataclass(frozen=True, slots=True)
class SegmentFailure:
    """Describe a failed segment without retaining an exception or its traceback.

    Attributes
    ----------
    stage
        Step that raised during media, parameter, mesh, or metadata export.
    error_type, message
        Python exception class name and diagnostic text.
    """

    stage: SegmentStage
    error_type: str
    message: str


@dataclass(frozen=True, slots=True)
class SegmentExport:
    """Report the outputs of one segment, or why none were kept.

    Attributes
    ----------
    segment
        Input segment, unchanged.
    directory
        Segment output directory. It does not exist after a failure.
    clip_path, flame_path, metadata_path
        Completed files, or all ``None`` when ``error`` is set.
    error
        Failure description, or ``None`` when every output was written.
    wav, mesh_path
        Optional WAV output and FLAME mesh path.
    gnm_path, gnm_mesh_path
        Optional GNM parameters and mesh paths.
    """

    segment: TalkingFaceSegment
    directory: Path
    clip_path: Path | None = None
    flame_path: Path | None = None
    metadata_path: Path | None = None
    error: SegmentFailure | None = None
    wav: WavExport | None = None
    mesh_path: Path | None = None
    gnm_path: Path | None = None
    gnm_mesh_path: Path | None = None


@dataclass(frozen=True, slots=True)
class _FaceExport:
    extract: FlameExtractor | None
    parameters: tuple[FaceModel, ...] = ("flame",)
    meshes: tuple[FaceModel, ...] = ()
    flame_decoder: FlameDecoder | None = None
    gnm: GnmHead | None = None


@dataclass(frozen=True, slots=True)
class DatasetVideo:
    """Report one collection source: its analysis outcome and exported segments.

    Attributes
    ----------
    source
        Input video path, in collection order.
    directory
        ``output_dir/NNNN-stem`` holding this video's ``segment_NNN`` directories. It exists
        only when at least one segment was exported.
    analysis_path
        Saved per-video analysis JSON, or ``None`` when inspection or analysis failed.
    error
        Analysis failure, or ``None`` for a successful analysis, including one that selected
        no segments.
    segments
        One report per selected segment; empty after an analysis failure.
    """

    source: Path
    directory: Path
    analysis_path: Path | None
    error: AnalysisFailure | None
    segments: tuple[SegmentExport, ...]


def export_analysis_dataset(
    analysis: VideoAnalysisResult | CollectionAnalysisResult,
    output_dir: str | Path,
    *,
    export_clip: bool = True,
    export_wav: bool = False,
    export_mesh: bool = False,
    parameters: Sequence[FaceModel] | None = None,
    meshes: Sequence[FaceModel] | None = None,
    extractor: Literal["smirk"] | FlameExtractor = "smirk",
    min_flame_coverage: float | None = None,
    device: Literal["cpu", "cuda", "mps"] | None = None,
    config_file: str | Path | None = None,
    offline: bool = False,
    overwrite: bool = False,
) -> Path:
    """Publish samples with selected FLAME and GNM outputs and optional media.

    Parameters
    ----------
    analysis
        Saved-in-memory selection for one or multiple sources.
    output_dir
        Dataset directory. Relative manifest paths are resolved against this directory.
    export_clip, export_wav, export_mesh
        Write an MP4 clip, a separate WAV, or a FLAME mesh. The mesh flag applies when
        ``meshes`` is omitted.
    parameters, meshes
        Models to export for each output (``"flame"`` and/or ``"gnm"``). An empty sequence
        omits that output. Defaults are FLAME parameters and no meshes. GNM outputs use
        the bundled GNM assets and a landmark fit to the local SMIRK/FLAME reconstruction.
    extractor
        Default SMIRK encoder or custom callable returning one FLAME result per source interval.
    min_flame_coverage
        Required valid frame fraction in [0, 1] for facial outputs, with at least one estimate.
    device, config_file, offline, overwrite
        Default extractor device, optional TOML preset, offline model resolution and permission
        to replace a prior dataset, respectively.

    Returns
    -------
    pathlib.Path
        Published manifest. The accompanying dataset_info.json records options and failures.

    Raises
    ------
    OSError, TypeError, ValueError
        If setup fails, options are invalid or the destination conflicts with an existing export.
        Individual segment failures are recorded while the remaining segments are processed.
    """
    preset = None if config_file is None else Path(config_file)
    settings = WorkflowSettings() if preset is None else load_workflow_settings(preset)
    coverage = settings.min_flame_coverage if min_flame_coverage is None else min_flame_coverage
    if isinstance(coverage, bool) or not math.isfinite(coverage) or not 0 <= coverage <= 1:
        raise ValueError("min_flame_coverage must be in [0, 1]")
    resolved_device = settings.device if device is None else device
    if resolved_device not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must be cpu, cuda or mps")
    if extractor != "smirk" and not callable(extractor):
        raise ValueError("extractor must be 'smirk' or an interval-to-FLAME callable")
    flags = {
        "export_clip": export_clip,
        "export_wav": export_wav,
        "export_mesh": export_mesh,
    }
    for name, enabled in flags.items():
        if not isinstance(enabled, bool):
            raise TypeError(f"{name} must be a bool")
    schema_version = 2 if parameters is None and meshes is None else 3
    parameter_models = (
        ("flame",) if parameters is None else _selected_models(parameters, "parameters")
    )
    mesh_models = (
        (("flame",) if export_mesh else ())
        if meshes is None
        else _selected_models(meshes, "meshes")
    )
    needs_face = bool(parameter_models or mesh_models)
    needs_gnm = "gnm" in parameter_models or "gnm" in mesh_models
    if not (needs_face or export_clip or export_wav):
        raise ValueError("select at least one dataset output")
    export_config: dict[str, object] = {
        **flags,
        "export_mesh": "flame" in mesh_models,
        "min_flame_coverage": coverage,
        "device": resolved_device,
    }
    if schema_version == 3:
        export_config.update(parameters=parameter_models, meshes=mesh_models)

    root = Path(output_dir).expanduser().absolute()
    root.parent.mkdir(parents=True, exist_ok=True)
    lock = root.with_name(f".{root.name}.export.lock")
    with lock.open("x"):
        pass
    try:
        _check_destination(root, overwrite=overwrite)
        segments = analysis.selected_segments
        rows: list[dict[str, object]] = []
        failures: list[dict[str, object]] = (
            [
                {
                    "source": str(item.path),
                    "stage": "analysis",
                    "type": item.error_type,
                    "message": item.message,
                }
                for item in analysis.failures
            ]
            if isinstance(analysis, CollectionAnalysisResult)
            else []
        )
        with TemporaryDirectory(prefix=f".{root.name}.export-", dir=root.parent) as temporary:
            staging = Path(temporary) / "dataset"
            (staging / "samples").mkdir(parents=True)
            if segments:
                asset_root = Path.cwd() if preset is None else preset.expanduser().resolve().parent
                models = asset_root / "models"
                flame_decoder = (
                    _mesh_decoder(models, landmarks=needs_gnm)
                    if "flame" in mesh_models or needs_gnm
                    else None
                )
                gnm = _gnm_head(models) if needs_gnm else None
                estimate = None
                if needs_face:
                    estimate = (
                        _smirk_extractor(settings, preset, device=resolved_device, offline=offline)
                        if extractor == "smirk"
                        else extractor
                    )
                face = _FaceExport(estimate, parameter_models, mesh_models, flame_decoder, gnm)
                for segment in segments:
                    _add_sample(
                        staging,
                        segment,
                        face,
                        coverage,
                        rows,
                        failures,
                        export_clip=export_clip,
                        export_wav=export_wav,
                        schema_version=schema_version,
                    )
            _write_dataset(
                staging,
                analysis,
                rows,
                failures,
                export_config,
                schema_version,
            )
            _check_destination(root, overwrite=overwrite)
            _publish_dataset(staging, root)
    finally:
        lock.unlink()
    return root / MANIFEST_NAME


def _selected_models(values: Sequence[FaceModel], name: str) -> tuple[FaceModel, ...]:
    if (
        not isinstance(values, Sequence)
        or isinstance(values, (str, bytes))
        or any(value not in ("flame", "gnm") for value in values)
    ):
        raise ValueError(f"{name} must be a sequence of 'flame' or 'gnm' models")
    return tuple(dict.fromkeys(values))


def _smirk_extractor(
    settings: WorkflowSettings,
    preset: Path | None,
    *,
    device: Literal["cpu", "cuda", "mps"],
    offline: bool,
) -> FlameExtractor:
    from talkingfacekit.integrations.model_assets import FACE_LANDMARKER, SMIRK, require_model
    from talkingfacekit.integrations.smirk import SmirkEncoder

    root = Path.cwd() if preset is None else preset.expanduser().resolve().parent
    checkpoint = settings.smirk_checkpoint
    landmarker = settings.landmarker_model
    if checkpoint.resolve() == root / SMIRK.local_path:
        checkpoint = require_model(SMIRK, offline=offline, local_path=checkpoint)
    if landmarker.resolve() == root / FACE_LANDMARKER.local_path:
        landmarker = require_model(FACE_LANDMARKER, offline=offline, local_path=landmarker)
    if not landmarker.is_file():
        raise FileNotFoundError(f"Face Landmarker is missing: {landmarker}")
    encoder = SmirkEncoder(checkpoint, device=device)

    def extract(sequence: TalkingFaceSequence) -> FlameResult:
        return encoder.extract(sequence, landmarker_model=landmarker)

    return extract


def _mesh_decoder(models: Path, *, landmarks: bool) -> FlameDecoder:
    from talkingfacekit.integrations.flame import FlameDecoder

    eyelids = models / "smirk"
    has_eyelids = all((eyelids / name).is_file() for name in ("l_eyelid.npy", "r_eyelid.npy"))
    model = models / "flame2020" / "generic_model.pkl"
    if not model.is_file():
        raise FileNotFoundError(
            f"FLAME2020 model is required at {model}. Obtain it from "
            "https://flame.is.tue.mpg.de/download.php under its license."
        )
    return FlameDecoder(
        model,
        smirk_eyelids=eyelids if has_eyelids else None,
        landmark_embedding=eyelids / "landmark_embedding.npy" if landmarks else None,
    )


def _gnm_head(models: Path) -> GnmHead:
    from talkingfacekit.integrations.gnm import GnmHead

    model = models / "gnm" / "gnm_head.npz"
    landmarks = model.with_name("head_sparse_68.txt")
    if not model.exists() and not landmarks.exists():
        return GnmHead()
    missing = [str(path) for path in (model, landmarks) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete local GNM override; missing: {', '.join(missing)}")
    return GnmHead(model, landmarks=landmarks)


def _add_sample(
    staging: Path,
    segment: TalkingFaceSegment,
    face: _FaceExport,
    coverage: float,
    rows: list[dict[str, object]],
    failures: list[dict[str, object]],
    *,
    export_clip: bool,
    export_wav: bool,
    schema_version: int,
) -> None:
    source = str(segment.source.path.resolve())
    identity = json.dumps([source, segment.start_seconds, segment.end_seconds, segment.face_id])
    sample_id = sha256(identity.encode()).hexdigest()[:24]
    relative = Path("samples") / sample_id
    if (staging / relative).exists():
        return
    result, flame = _export_segment(
        segment,
        staging / relative,
        face,
        overwrite=False,
        write_metadata=False,
        min_flame_coverage=coverage,
        export_clip=export_clip,
        export_wav=export_wav,
    )
    if result.error is not None:
        failures.append(
            {
                "sample_id": sample_id,
                "source": source,
                "start_seconds": segment.start_seconds,
                "end_seconds": segment.end_seconds,
                "stage": result.error.stage,
                "type": result.error.error_type,
                "message": result.error.message,
            }
        )
        return
    provenance = flame.provenance if flame else {}
    row: dict[str, object] = {
        "sample_id": sample_id,
        "clip": (relative / CLIP_NAME).as_posix() if result.clip_path else None,
        "flame": (relative / FLAME_NAME).as_posix() if result.flame_path else None,
        "wav": result.wav.path.relative_to(staging).as_posix() if result.wav else None,
        "mesh": result.mesh_path.relative_to(staging).as_posix() if result.mesh_path else None,
        "wav_sample_rate_hz": result.wav.sample_rate_hz if result.wav else None,
        "wav_start_source_seconds": result.wav.start_source_seconds if result.wav else None,
        "source": source,
        "source_sha256": flame.source_sha256 if flame else None,
        "start_seconds": segment.start_seconds,
        "end_seconds": segment.end_seconds,
        "duration_seconds": segment.duration_seconds,
        "source_time_offset_seconds": segment.start_seconds,
        "source_width": segment.source.metadata.width,
        "source_height": segment.source.metadata.height,
        "face_id": segment.face_id,
        "reason_codes": segment.reason_codes,
        "frame_count": flame.frame_count if flame else None,
        "estimated_count": flame.estimated_count if flame else None,
        "flame_coverage": flame.estimated_count / flame.frame_count if flame else None,
        "flame_backend": provenance.get("backend"),
        "flame_model_variant": flame.model_variant if flame else None,
        "checkpoint_sha256": provenance.get("checkpoint_sha256"),
        "landmarker_sha256": provenance.get("landmarker_sha256"),
    }
    if schema_version == 3:
        row.update(
            gnm=result.gnm_path.relative_to(staging).as_posix() if result.gnm_path else None,
            gnm_mesh=result.gnm_mesh_path.relative_to(staging).as_posix()
            if result.gnm_mesh_path
            else None,
        )
    rows.append(row)


def _write_dataset(
    staging: Path,
    analysis: VideoAnalysisResult | CollectionAnalysisResult,
    rows: list[dict[str, object]],
    failures: list[dict[str, object]],
    export_config: dict[str, object],
    schema_version: int,
) -> None:
    from talkingfacekit.io.analysis import _write_json

    results = (analysis,) if isinstance(analysis, VideoAnalysisResult) else analysis.results
    config = results[0].config if results else None
    configuration = None
    if config is not None:
        configuration = asdict(config)
        if config.syncnet_model is not None:
            configuration["syncnet_model"] = str(config.syncnet_model)
    models = {
        (
            row["flame_backend"],
            row["flame_model_variant"],
            row["checkpoint_sha256"],
            row["landmarker_sha256"],
        )
        for row in rows
        if row["flame_backend"] is not None
    }
    with (staging / MANIFEST_NAME).open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    _write_json(
        {
            "kind": _DATASET_KIND,
            "schema_version": schema_version,
            "manifest": MANIFEST_NAME,
            "exported_segments": len(rows),
            "models": [
                {
                    "backend": backend,
                    "variant": variant,
                    "checkpoint_sha256": checkpoint,
                    "landmarker_sha256": landmarker,
                }
                for backend, variant, checkpoint, landmarker in sorted(models, key=str)
            ],
            "failures": failures,
            "analysis_config": configuration,
            "export_config": export_config,
        },
        staging / DATASET_INFO_NAME,
        overwrite=False,
    )


def _check_destination(root: Path, *, overwrite: bool) -> None:
    if root.is_symlink():
        raise ValueError(f"dataset destination must not be a symbolic link: {root}")
    if not root.exists():
        return
    if not root.is_dir():
        raise NotADirectoryError(root)
    entries = {path.name for path in root.iterdir()}
    if not entries:
        return
    if not overwrite or entries != {"samples", MANIFEST_NAME, DATASET_INFO_NAME}:
        raise FileExistsError(f"dataset output already exists: {root}")
    info = json.loads((root / DATASET_INFO_NAME).read_text(encoding="utf-8"))
    if not isinstance(info, dict) or info.get("kind") != _DATASET_KIND:
        raise FileExistsError(f"refusing to replace an unrecognized dataset: {root}")


def _publish_dataset(staging: Path, root: Path) -> None:
    if not root.exists():
        staging.rename(root)
        return
    backup = root.with_name(f".{root.name}.previous-{uuid4().hex}")
    root.rename(backup)
    try:
        staging.rename(root)
    except BaseException:
        backup.rename(root)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def build_dataset(
    collection: TalkingFaceCollection,
    output_dir: str | Path,
    *,
    extract_flame: FlameExtractor,
    config: AnalysisConfig | None = None,
    overwrite: bool = False,
) -> tuple[DatasetVideo, ...]:
    """Analyze every video and export its selected segments, one video at a time.

    This composes :meth:`TalkingFaceCollection.analyze` and :func:`export_segments`: each
    video's segments are exported as soon as its analysis has been saved, so an interruption
    keeps every completed video. The output layout is::

        output_dir/
            analysis/NNNN-stem.json, analysis/collection.json
            NNNN-stem/segment_NNN/{clip.mp4, flame.npz, segment.json}
            dataset.json

    ``NNNN`` is the 1-based collection position, as in the collection's analysis files, so
    videos with the same stem stay separate. ``dataset.json`` is rewritten atomically after
    every video and lists exactly this run's videos, segments and failures.

    Parameters
    ----------
    collection
        Ordered sources. Analysis failures are recorded and processing continues.
    output_dir
        Dataset root directory, created as needed. It should not be inside a recursively
        discovered input folder.
    extract_flame
        Facial-parameter extractor passed to :func:`export_segments`.
    config
        Shared analysis configuration, or the structural-only defaults.
    overwrite
        Whether results of a previous run may be replaced. Otherwise an existing
        ``dataset.json`` or video directory raises before any model runs.

    Returns
    -------
    tuple of DatasetVideo
        One report per source, in collection order.

    Raises
    ------
    FileExistsError
        If outputs exist and ``overwrite`` is false.

    Notes
    -----
    With ``overwrite``, files of an earlier run that this run does not rewrite (for example a
    ``segment_004`` when only three segments are now selected) are left in place but are not
    listed in ``dataset.json``, which is the authoritative index.
    """
    from talkingfacekit.io.dataset import save_dataset_metadata

    root = Path(output_dir)
    directories = tuple(
        root / f"{index:04d}-{path.stem}" for index, path in enumerate(collection, start=1)
    )
    metadata_path = root / DATASET_NAME
    if not overwrite:
        for path in (metadata_path, *directories):
            if path.exists():
                raise FileExistsError(f"dataset output already exists: {path}")
    videos: list[DatasetVideo] = []

    def export_video(update: CollectionProgress) -> None:
        outcome = update.outcome
        directory = directories[len(videos)]
        segments = (
            ()
            if outcome.result is None
            else export_segments(
                outcome.result.selected_segments,
                directory,
                extract_flame=extract_flame,
                overwrite=overwrite,
            )
        )
        videos.append(
            DatasetVideo(outcome.path, directory, outcome.output_path, outcome.error, segments)
        )
        save_dataset_metadata(tuple(videos), root, len(collection), metadata_path)

    collection.analyze(
        config,
        output_dir=root / ANALYSIS_DIR,
        on_error="continue",
        on_progress=export_video,
        overwrite=overwrite,
    )
    if not collection:
        save_dataset_metadata((), root, 0, metadata_path)
    return tuple(videos)


def export_segments(
    segments: Iterable[TalkingFaceSegment],
    output_dir: str | Path,
    *,
    extract_flame: FlameExtractor,
    overwrite: bool = False,
) -> tuple[SegmentExport, ...]:
    """Export each segment's MP4, facial parameters and linking metadata, in order.

    Each segment is written to ``output_dir/segment_NNN/`` (1-based, input order) as
    ``clip.mp4``, ``flame.npz`` and, last, ``segment.json``; a complete directory therefore
    always contains the metadata file. Parameters are estimated on ``segment.to_sequence()``,
    i.e. on the original source and timeline, never on the re-encoded clip. Both files cover
    the same decoded frames: clip time ``t`` corresponds to source PTS ``t + start_seconds``.

    Parameters
    ----------
    segments
        Segments to export, usually ``VideoAnalysisResult.selected_segments``. Any status is
        accepted and recorded in the metadata.
    output_dir
        Directory for the segment subdirectories. It is created only when there is a segment.
    extract_flame
        Called once per segment with its source-timeline sequence, for example
        ``lambda sequence: encoder.extract(sequence, landmarker_model=path)``. Its result
        must describe exactly that source and interval.
    overwrite
        Whether existing segment files may be replaced. Otherwise any conflict raises before
        the first segment is processed.

    Returns
    -------
    tuple of SegmentExport
        One report per input segment. A failed segment keeps no files or directory and does
        not stop later segments.

    Raises
    ------
    FileExistsError
        If an output already exists and ``overwrite`` is false.
    IsADirectoryError
        If an output file path is a directory.

    Notes
    -----
    Processing is sequential. Only :class:`Exception` subclasses become segment failures;
    ``KeyboardInterrupt`` removes the current segment's partial files and propagates.
    Overwriting removes the previous ``segment.json`` before replacing any outputs and publishes
    it again only when all new outputs are complete. An abruptly terminated overwrite can leave
    partial files, but no completion marker for a mixture of old and new outputs.
    """
    items = tuple(segments)
    if not items:
        return ()
    root = Path(output_dir)
    directories = tuple(root / f"segment_{index:03d}" for index in range(1, len(items) + 1))
    for directory in directories:
        for name in (CLIP_NAME, FLAME_NAME, METADATA_NAME):
            path = directory / name
            if path.is_dir():
                raise IsADirectoryError(f"segment output is a directory: {path}")
            if path.exists() and not overwrite:
                raise FileExistsError(f"segment output already exists: {path}")
    exports: list[SegmentExport] = []
    face = _FaceExport(extract_flame)
    for segment, directory in zip(items, directories, strict=True):
        result, _ = _export_segment(segment, directory, face, overwrite=overwrite)
        exports.append(result)
    return tuple(exports)


def _export_segment(
    segment: TalkingFaceSegment,
    directory: Path,
    face: _FaceExport,
    *,
    overwrite: bool,
    write_metadata: bool = True,
    min_flame_coverage: float | None = None,
    export_clip: bool = True,
    export_wav: bool = False,
) -> tuple[SegmentExport, FlameResult | None]:
    """Write one segment completely, or leave none of its named outputs behind.

    Without ``overwrite`` the caller guarantees that no named output existed, so cleanup only
    removes files from this call. With ``overwrite``, stale outputs of a previous run are removed
    too, so a leftover ``segment.json`` can never describe a missing or replaced clip.
    """
    from talkingfacekit.io.dataset import save_segment_metadata

    flame_path = directory / FLAME_NAME if "flame" in face.parameters else None
    wav_path = directory / WAV_NAME if export_wav else None
    mesh_path = directory / MESH_NAME if "flame" in face.meshes else None
    gnm_path = directory / GNM_NAME if "gnm" in face.parameters else None
    gnm_mesh_path = directory / GNM_MESH_NAME if "gnm" in face.meshes else None
    stage: SegmentStage = "export"
    try:
        sequence = segment.to_sequence()
        if overwrite:
            # Invalidate completion before any old output can be replaced.
            (directory / METADATA_NAME).unlink(missing_ok=True)
        clip_path = (
            sequence.export_clip(directory / CLIP_NAME, overwrite=overwrite)
            if export_clip
            else None
        )
        flame = None
        if face.extract is not None:
            stage = "flame"
            flame = face.extract(sequence)
            _validate_flame(flame, segment)
            if min_flame_coverage is not None:
                _validate_sample_coverage(flame, min_flame_coverage, clip_path)
            if flame_path is not None:
                flame.save(flame_path, overwrite=overwrite)
        directory.mkdir(parents=True, exist_ok=True)
        wav = None
        if wav_path is not None:
            from talkingfacekit.io.audio import write_wav

            stage = "wav"
            wav = write_wav(
                segment.source.path,
                wav_path,
                start_seconds=segment.start_seconds,
                end_seconds=segment.end_seconds,
            )
        if face.flame_decoder is not None:
            from talkingfacekit.io.dataset import write_mesh_archive

            assert flame is not None
            stage = "mesh"
            mesh = face.flame_decoder.decode(flame)
            if mesh_path is not None:
                write_mesh_archive(mesh, mesh_path, face.flame_decoder.provenance)
            if face.gnm is not None:
                stage = "gnm"
                fitted = face.gnm.fit(flame, face.flame_decoder.landmarks(mesh))
                del mesh
                if gnm_path is not None:
                    from talkingfacekit.io.gnm import write_gnm_archive

                    write_gnm_archive(fitted, gnm_path)
                if gnm_mesh_path is not None:
                    stage = "gnm_mesh"
                    write_mesh_archive(face.gnm.decode(fitted), gnm_mesh_path, fitted.provenance)
        metadata_path = None
        if write_metadata:
            assert flame is not None
            stage = "metadata"
            metadata_path = save_segment_metadata(
                segment,
                flame,
                directory / METADATA_NAME,
                clip_name=CLIP_NAME,
                flame_name=FLAME_NAME,
                overwrite=overwrite,
            )
    except BaseException as error:
        for name in (METADATA_NAME, FLAME_NAME, CLIP_NAME):
            (directory / name).unlink(missing_ok=True)
        for path in (wav_path, mesh_path, gnm_path, gnm_mesh_path):
            if path is not None:
                path.unlink(missing_ok=True)
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
        if not isinstance(error, Exception):
            raise
        return (
            SegmentExport(
                segment, directory, error=SegmentFailure(stage, type(error).__name__, str(error))
            ),
            None,
        )
    return (
        SegmentExport(
            segment,
            directory,
            clip_path,
            flame_path,
            metadata_path,
            wav=wav,
            mesh_path=mesh_path,
            gnm_path=gnm_path,
            gnm_mesh_path=gnm_mesh_path,
        ),
        flame,
    )


def _validate_sample_coverage(flame: FlameResult, minimum: float, clip_path: Path | None) -> None:
    coverage = flame.estimated_count / flame.frame_count
    if not flame.estimated_count or coverage < minimum:
        raise ValueError(
            f"FLAME coverage {coverage:.1%} does not meet the export threshold "
            f"({minimum:.1%}, at least one estimated frame required)"
        )
    if clip_path is not None:
        from talkingfacekit.io.clip import validate_clip_timestamps

        validate_clip_timestamps(clip_path, flame.timestamps_seconds, flame.start_seconds)


def _validate_flame(flame: object, segment: TalkingFaceSegment) -> None:
    """Require parameters for exactly the segment's source and half-open interval."""
    if not isinstance(flame, FlameResult):
        raise TypeError("extract_flame must return a FlameResult")
    if flame.source.path.resolve() != segment.source.path.resolve():
        raise ValueError("FLAME result describes a different source video")
    if (flame.start_seconds, flame.end_seconds) != (segment.start_seconds, segment.end_seconds):
        raise ValueError(
            "FLAME result interval does not match the segment: "
            f"[{flame.start_seconds}, {flame.end_seconds}) != "
            f"[{segment.start_seconds}, {segment.end_seconds})"
        )
