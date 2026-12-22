import json
import shutil
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import cast

import av
import numpy as np
import pytest
from numpy.typing import NDArray
from test_flame_decoder import model_document, write_embedding, write_model
from test_gnm import model_arrays, write_assets

from talkingfacekit import (
    ActiveSpeakerProvenance,
    ActiveSpeakerResult,
    ActiveSpeakerScoreWindow,
    CandidateRun,
    TalkingFaceCollection,
    TalkingFaceSegment,
    TalkingFaceSequence,
    stream_audio_chunks,
    stream_video_frames,
)
from talkingfacekit.dataset import FaceModel, build_dataset, export_segments
from talkingfacekit.flame import FlameResult
from talkingfacekit.gnm import GnmResult
from talkingfacekit.integrations import deeptalk, model_assets, smirk
from talkingfacekit.integrations import flame as flame_integration
from talkingfacekit.integrations import gnm as gnm_integration
from talkingfacekit.integrations.gnm import GnmHead
from talkingfacekit.io import audio as audio_io

_FRAME_RATE = 25
_SAMPLE_RATE = 16_000


@pytest.fixture(scope="module")
def source_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a tiny three-second source with audio and per-frame brightness changes."""
    path = tmp_path_factory.mktemp("source") / "source.mkv"
    with av.open(path, mode="w", format="matroska") as container:
        video = cast(av.VideoStream, container.add_stream("ffv1", rate=_FRAME_RATE))
        video.width, video.height = 32, 24
        audio = cast(av.AudioStream, container.add_stream("flac", rate=_SAMPLE_RATE))
        audio.codec_context.layout = "mono"
        for index in range(3 * _FRAME_RATE):
            frame = av.VideoFrame.from_ndarray(
                np.full((24, 32, 3), index * 3, dtype=np.uint8), format="rgb24"
            )
            frame.pts, frame.time_base = index, Fraction(1, _FRAME_RATE)
            container.mux(video.encode(frame))
        container.mux(video.encode())
        samples = (np.arange(3 * _SAMPLE_RATE) % 2000).astype(np.int16)[None, :]
        sound = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        sound.sample_rate, sound.pts, sound.time_base = _SAMPLE_RATE, 0, Fraction(1, _SAMPLE_RATE)
        container.mux(audio.encode(sound))
        container.mux(audio.encode())
    return path


def segments(video: Path, *bounds: tuple[float, float]) -> tuple[TalkingFaceSegment, ...]:
    source = TalkingFaceSequence.from_video(video).source
    return tuple(
        TalkingFaceSegment(source, start, end, 7, "candidate", ("visual_policy_passed",))
        for start, end in bounds
    )


def fake_flame(sequence: TalkingFaceSequence) -> FlameResult:
    """Return a synthetic result on the decoder's real source frames, as SMIRK would."""
    frames = list(
        stream_video_frames(
            sequence.source.path,
            start_seconds=sequence.start_seconds,
            end_seconds=sequence.end_seconds,
        )
    )
    count = len(frames)
    estimated = np.ones(count, dtype=np.bool_)
    estimated[0] = False

    def parameters(size: int) -> NDArray[np.float32]:
        values = np.zeros((count, size), dtype=np.float32)
        values[~estimated] = np.nan
        return values

    return FlameResult(
        source=sequence.source,
        source_sha256="a" * 64,
        start_seconds=sequence.start_seconds,
        end_seconds=sequence.end_seconds,
        model_variant="synthetic-basis",
        frame_indices=np.array([frame.frame_index for frame in frames], dtype=np.int64),
        timestamps_seconds=np.array([frame.timestamp_seconds for frame in frames]),
        estimated=estimated,
        missing_reasons=tuple("" if found else "face_landmarks_unavailable" for found in estimated),
        shape=parameters(4),
        expression=parameters(3),
        global_pose=parameters(3),
        jaw_pose=parameters(3),
        extras={},
        extra_conventions={},
        provenance={"backend": "synthetic", "checkpoint_sha256": "b" * 64},
    )


def clip_timestamps(path: Path) -> NDArray[np.float64]:
    with av.open(path) as container:
        return np.array([float(frame.time) for frame in container.decode(video=0)])


def test_exports_linked_clip_parameters_and_metadata_per_segment(
    tmp_path: Path, source_video: Path
) -> None:
    selected = segments(source_video, (0.5, 1.3), (1.6, 2.4))

    exports = export_segments(selected, tmp_path, extract_flame=fake_flame)

    assert [item.directory.name for item in exports] == ["segment_001", "segment_002"]
    for segment, item in zip(selected, exports, strict=True):
        assert item.error is None
        assert item.segment is segment
        assert item.clip_path == item.directory / "clip.mp4"
        assert item.flame_path == item.directory / "flame.npz"
        assert item.metadata_path == item.directory / "segment.json"

        metadata = json.loads(item.directory.joinpath("segment.json").read_text("utf-8"))
        assert metadata["kind"] == "talkingfacekit.segment"
        assert metadata["schema_version"] == 1
        assert metadata["source"] == str(source_video.resolve())
        assert metadata["source_sha256"] == "a" * 64
        assert (metadata["start_seconds"], metadata["end_seconds"]) == (
            segment.start_seconds,
            segment.end_seconds,
        )
        assert metadata["face_id"] == 7
        assert metadata["status"] == "candidate"
        assert metadata["reason_codes"] == ["visual_policy_passed"]
        assert metadata["clip"] == {
            "path": "clip.mp4",
            "source_time_offset_seconds": segment.start_seconds,
        }
        flame = FlameResult.load(item.directory / metadata["flame"]["path"])
        assert metadata["flame"]["frame_count"] == flame.frame_count
        assert (
            metadata["flame"]["estimated_count"] == flame.estimated_count == flame.frame_count - 1
        )
        assert metadata["flame"]["backend"] == "synthetic"

        # The parameters stay on the source timeline and describe exactly the clip's frames.
        assert flame.source.path.resolve() == source_video.resolve()
        assert (flame.start_seconds, flame.end_seconds) == (
            segment.start_seconds,
            segment.end_seconds,
        )
        clip_times = clip_timestamps(item.directory / metadata["clip"]["path"])
        assert clip_times.shape == flame.timestamps_seconds.shape
        np.testing.assert_allclose(
            clip_times + metadata["clip"]["source_time_offset_seconds"],
            flame.timestamps_seconds,
            atol=1e-3,
        )


def test_failed_segment_leaves_no_outputs_and_later_segments_continue(
    tmp_path: Path, source_video: Path
) -> None:
    calls: list[float] = []

    def fail_second(sequence: TalkingFaceSequence) -> FlameResult:
        calls.append(sequence.start_seconds)
        if len(calls) == 2:
            raise RuntimeError("simulated reconstruction failure")
        return fake_flame(sequence)

    exports = export_segments(
        segments(source_video, (0.0, 0.8), (0.8, 1.6), (1.6, 2.4)),
        tmp_path,
        extract_flame=fail_second,
    )

    assert calls == [0.0, 0.8, 1.6]
    assert [item.error is None for item in exports] == [True, False, True]
    failure = exports[1].error
    assert failure is not None
    assert (failure.stage, failure.error_type) == ("flame", "RuntimeError")
    assert "simulated reconstruction failure" in failure.message
    assert (exports[1].clip_path, exports[1].flame_path, exports[1].metadata_path) == (
        None,
        None,
        None,
    )
    assert not (tmp_path / "segment_002").exists()
    assert (tmp_path / "segment_003" / "segment.json").is_file()


def test_export_failure_is_recorded_before_reconstruction(
    tmp_path: Path, source_video: Path
) -> None:
    calls: list[TalkingFaceSequence] = []

    def record(sequence: TalkingFaceSequence) -> FlameResult:
        calls.append(sequence)
        return fake_flame(sequence)

    exports = export_segments(segments(source_video, (5.0, 6.0)), tmp_path, extract_flame=record)

    failure = exports[0].error
    assert failure is not None
    assert (failure.stage, failure.error_type) == ("export", "ValueError")
    assert calls == []
    assert not (tmp_path / "segment_001").exists()


def test_parameters_for_another_interval_are_rejected(tmp_path: Path, source_video: Path) -> None:
    def shifted(sequence: TalkingFaceSequence) -> FlameResult:
        return fake_flame(sequence.clip(sequence.start_seconds + 0.1))

    exports = export_segments(segments(source_video, (0.5, 1.3)), tmp_path, extract_flame=shifted)

    failure = exports[0].error
    assert failure is not None
    assert (failure.stage, failure.error_type) == ("flame", "ValueError")
    assert not (tmp_path / "segment_001").exists()


def test_existing_outputs_are_refused_before_any_work_unless_overwrite(
    tmp_path: Path, source_video: Path
) -> None:
    selected = segments(source_video, (0.5, 1.3))
    export_segments(selected, tmp_path, extract_flame=fake_flame)
    before = (tmp_path / "segment_001" / "segment.json").read_bytes()

    def forbid(sequence: TalkingFaceSequence) -> FlameResult:
        raise AssertionError("reconstruction must not run")

    with pytest.raises(FileExistsError):
        export_segments(selected, tmp_path, extract_flame=forbid)
    assert (tmp_path / "segment_001" / "segment.json").read_bytes() == before

    replaced = export_segments(selected, tmp_path, extract_flame=fake_flame, overwrite=True)
    assert replaced[0].error is None


def test_no_segments_creates_no_outputs(tmp_path: Path) -> None:
    output = tmp_path / "dataset"

    assert export_segments((), output, extract_flame=fake_flame) == ()
    assert not output.exists()


def test_keyboard_interrupt_is_not_recorded_as_a_segment_failure(
    tmp_path: Path, source_video: Path
) -> None:
    def interrupt(sequence: TalkingFaceSequence) -> FlameResult:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        export_segments(segments(source_video, (0.5, 1.3)), tmp_path, extract_flame=interrupt)
    assert not (tmp_path / "segment_001").exists()


def test_failed_overwrite_does_not_leave_a_stale_complete_segment(
    tmp_path: Path, source_video: Path
) -> None:
    selected = segments(source_video, (0.5, 1.3))
    export_segments(selected, tmp_path, extract_flame=fake_flame)

    def fail(sequence: TalkingFaceSequence) -> FlameResult:
        raise RuntimeError("simulated reconstruction failure")

    exports = export_segments(selected, tmp_path, extract_flame=fail, overwrite=True)

    assert exports[0].error is not None
    assert not (tmp_path / "segment_001").exists()


def test_overwrite_invalidates_completion_before_replacing_files(
    tmp_path: Path, source_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = export_segments(
        segments(source_video, (0.5, 1.3)), tmp_path, extract_flame=fake_flame
    )
    assert original[0].error is None
    directory = tmp_path / "segment_001"
    metadata_path = directory / "segment.json"
    old_clip = (directory / "clip.mp4").read_bytes()
    old_flame = (directory / "flame.npz").read_bytes()
    export_clip = TalkingFaceSequence.export_clip
    stages: list[str] = []

    def checked_export(
        sequence: TalkingFaceSequence, output_path: str | Path, *, overwrite: bool = False
    ) -> Path:
        assert not metadata_path.exists()
        assert (directory / "clip.mp4").read_bytes() == old_clip
        assert (directory / "flame.npz").read_bytes() == old_flame
        stages.append("export")
        return export_clip(sequence, output_path, overwrite=overwrite)

    def checked_flame(sequence: TalkingFaceSequence) -> FlameResult:
        assert not metadata_path.exists()
        assert (directory / "clip.mp4").read_bytes() != old_clip
        assert (directory / "flame.npz").read_bytes() == old_flame
        stages.append("flame")
        return fake_flame(sequence)

    monkeypatch.setattr(TalkingFaceSequence, "export_clip", checked_export)
    replaced = export_segments(
        segments(source_video, (1.6, 2.4)),
        tmp_path,
        extract_flame=checked_flame,
        overwrite=True,
    )

    assert replaced[0].error is None
    assert stages == ["export", "flame"]
    metadata = json.loads(metadata_path.read_text("utf-8"))
    assert (metadata["start_seconds"], metadata["end_seconds"]) == (1.6, 2.4)
    flame = FlameResult.load(directory / "flame.npz")
    assert (flame.start_seconds, flame.end_seconds) == (1.6, 2.4)


def selection(*bounds: tuple[float, float]) -> ActiveSpeakerResult:
    """Return DeepTalk evidence whose structural candidates are the given source intervals."""
    return ActiveSpeakerResult(
        (),
        (),
        (ActiveSpeakerScoreWindow(0, 3, {1: 2.0}),),
        ActiveSpeakerProvenance("0.3.1"),
        candidate_runs=tuple(
            CandidateRun(
                start, end, "candidate", 1, ("structural_policy_passed",), 1, 20, 20, 1, 0, 2, 2, 2
            )
            for start, end in bounds
        ),
    )


def test_analyze_and_export_dataset_reuses_selection(
    tmp_path: Path, source_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []
    monkeypatch.setattr(
        deeptalk, "analyze_sequence", lambda *args, **kwargs: selection((0.41, 1.21), (1.6, 2.0))
    )
    result = TalkingFaceSequence.from_video(source_video).analyze(min_duration_seconds=3)
    monkeypatch.setattr(
        deeptalk, "analyze_sequence", lambda *args, **kwargs: pytest.fail("reanalyzed")
    )
    checkpoint = tmp_path / "smirk.pt"
    landmarker = tmp_path / "landmarker.task"
    landmarker.touch()

    def resolve(asset: model_assets.ModelAsset, **options: object) -> Path:
        assert options["offline"] is True
        path = checkpoint if asset == model_assets.SMIRK else landmarker
        calls.append(path)
        return path

    class Encoder:
        def __init__(self, path: Path, *, device: str) -> None:
            assert path == checkpoint and device == "cpu"

        def extract(self, sequence: TalkingFaceSequence, *, landmarker_model: Path) -> FlameResult:
            assert landmarker_model == landmarker
            return fake_flame(sequence)

    monkeypatch.setattr(model_assets, "require_model", resolve)
    monkeypatch.setattr(smirk, "SmirkEncoder", Encoder)
    output = tmp_path / "dataset"
    manifest = result.export_dataset(output, min_flame_coverage=0.95, offline=True)
    assert calls == [checkpoint, landmarker]
    assert manifest == output / "manifest.jsonl"
    (row,) = [json.loads(line) for line in manifest.read_text("utf-8").splitlines()]
    assert (row["start_seconds"], row["end_seconds"], row["flame_coverage"]) == (0.41, 1.21, 0.95)
    assert row["checkpoint_sha256"] == "b" * 64
    assert row["wav"] is row["mesh"] is None
    clip = output / row["clip"]
    flame = FlameResult.load(output / row["flame"])
    np.testing.assert_allclose(
        clip_timestamps(clip) + row["start_seconds"], flame.timestamps_seconds
    )
    with av.open(clip) as container:
        assert len(container.streams.audio) == 1
    info = json.loads((output / "dataset_info.json").read_text("utf-8"))
    assert info["analysis_config"]["candidate_policy"]["minimum_duration_seconds"] == 3
    assert info["export_config"]["min_flame_coverage"] == 0.95
    assert info["exported_segments"] == 1
    assert info["failures"][0]["stage"] == "flame"
    assert "coverage" in info["failures"][0]["message"]
    with pytest.raises(FileExistsError):
        result.export_dataset(output, extractor=fake_flame)

    initial_id = row["sample_id"]
    preset = tmp_path / "export.toml"
    preset.write_text("[export]\nmin_flame_coverage = 0.99\n", encoding="utf-8")
    manifest = result.export_dataset(
        output,
        extractor=fake_flame,
        min_flame_coverage=0.9,
        config_file=preset,
        overwrite=True,
    )
    rows = [json.loads(line) for line in manifest.read_text("utf-8").splitlines()]
    assert len(rows) == 2 and rows[0]["sample_id"] == initial_id
    assert json.loads((output / "dataset_info.json").read_text("utf-8"))["export_config"] == {
        "device": "cpu",
        "min_flame_coverage": 0.9,
        "export_clip": True,
        "export_wav": False,
        "export_mesh": False,
    }


@pytest.mark.parametrize("use_local_flame_model", [False, True])
def test_collection_dataset_exports_wav_and_vertices_without_creating_an_mp4(
    tmp_path: Path, source_video: Path, monkeypatch: pytest.MonkeyPatch, use_local_flame_model: bool
) -> None:
    monkeypatch.setattr(
        deeptalk, "analyze_sequence", lambda *args, **kwargs: selection((0.41102, 1.2))
    )
    monkeypatch.setattr(
        TalkingFaceSequence, "export_clip", lambda *args, **kwargs: pytest.fail("MP4")
    )
    model_dir = tmp_path / ("models/flame2020" if use_local_flame_model else "flame_assets")
    model_dir.mkdir(parents=True)
    model = write_model(model_dir).rename(model_dir / "generic_model.pkl")
    if not use_local_flame_model:
        monkeypatch.setattr(flame_integration, "_BUNDLED_MODEL", model)
    config = tmp_path / "talkingfacekit.toml"
    config.write_text("", encoding="utf-8")
    collection = TalkingFaceCollection.from_videos([source_video]).analyze()

    def extract(sequence: TalkingFaceSequence) -> FlameResult:
        return replace(fake_flame(sequence), model_variant="flame-2020-generic")

    output = tmp_path / "dataset"
    manifest = collection.export_dataset(
        output,
        export_clip=False,
        export_wav=True,
        export_mesh=True,
        extractor=extract,
        config_file=config,
    )
    row = json.loads(manifest.read_text("utf-8"))
    assert row["source"] == str(source_video)
    assert row["clip"] is None
    assert {path.name for path in (output / row["flame"]).parent.iterdir()} == {
        "flame.npz",
        "audio.wav",
        "mesh.npz",
    }

    original = list(stream_audio_chunks(source_video, start_seconds=0.41102, end_seconds=1.2))
    decoded = list(stream_audio_chunks(output / row["wav"]))
    assert row["wav_start_source_seconds"] == original[0].start_timestamp_seconds
    assert row["wav_start_source_seconds"] > row["start_seconds"]
    assert row["wav_sample_rate_hz"] == decoded[0].sample_rate_hz == _SAMPLE_RATE
    np.testing.assert_array_equal(
        np.concatenate([chunk.samples for chunk in decoded]),
        np.concatenate([chunk.samples for chunk in original]),
    )

    flame = FlameResult.load(output / row["flame"])
    with np.load(output / row["mesh"], allow_pickle=False) as mesh:
        assert mesh["vertices"].shape == (flame.frame_count, 5, 3)
        assert mesh["triangles"].shape == (2, 3)
        np.testing.assert_array_equal(mesh["timestamps_seconds"], flame.timestamps_seconds)
        np.testing.assert_array_equal(mesh["frame_indices"], flame.frame_indices)
        np.testing.assert_array_equal(mesh["detected"], flame.estimated)
        assert np.isnan(mesh["vertices"][~flame.estimated]).all()
        assert np.isfinite(mesh["vertices"][flame.estimated]).all()


def test_dataset_can_omit_all_optional_files(
    tmp_path: Path, source_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(deeptalk, "analyze_sequence", lambda *args, **kwargs: selection((0.4, 1.2)))
    analysis = TalkingFaceSequence.from_video(source_video).analyze()

    manifest = analysis.export_dataset("dataset", export_clip=False, extractor=fake_flame)

    row = json.loads(manifest.read_text("utf-8"))
    assert row["clip"] is row["wav"] is row["mesh"] is None
    assert row["wav_start_source_seconds"] is row["wav_sample_rate_hz"] is None
    flame_path = manifest.parent / row["flame"]
    assert list(flame_path.parent.iterdir()) == [flame_path]


@pytest.mark.parametrize(
    ("parameters", "meshes", "names"),
    [
        (("flame", "gnm"), ("flame", "gnm"), {"flame.npz", "mesh.npz", "gnm.npz", "gnm_mesh.npz"}),
        (("gnm",), (), {"gnm.npz"}),
        ((), ("gnm",), {"gnm_mesh.npz"}),
        ((), ("flame",), {"mesh.npz"}),
    ],
)
def test_dataset_selects_parameter_and_mesh_models_independently(
    tmp_path: Path,
    source_video: Path,
    monkeypatch: pytest.MonkeyPatch,
    parameters: tuple[FaceModel, ...],
    meshes: tuple[FaceModel, ...],
    names: set[str],
) -> None:
    monkeypatch.setattr(deeptalk, "analyze_sequence", lambda *args, **kwargs: selection((0.4, 1.2)))
    model_dir = tmp_path / "models"
    flame_dir = model_dir / "flame2020"
    flame_dir.mkdir(parents=True)
    flame_document = model_document()
    flame_document["v_template"] *= 0.05
    flame_document["v_template"][3, 2] = 0.01
    write_model(flame_dir, flame_document).rename(flame_dir / "generic_model.pkl")
    model = None
    if "gnm" in (*parameters, *meshes):
        smirk_dir = model_dir / "smirk"
        smirk_dir.mkdir()
        faces = np.arange(68) % 2
        weights = np.random.default_rng(7).dirichlet([1, 1, 1], size=68).astype(np.float32)
        write_embedding(
            smirk_dir,
            {"full_lmk_faces_idx": faces[None], "full_lmk_bary_coords": weights[None]},
        )
        if parameters == ("gnm",):
            # Exercise the default packaged path using a tiny synthetic asset pair.
            gnm_dir = tmp_path / "bundled"
            monkeypatch.setattr(gnm_integration, "_BUNDLED_ASSETS", gnm_dir)
        else:
            gnm_dir = model_dir / "gnm"
        gnm_dir.mkdir()
        gnm_arrays = model_arrays()
        corners = flame_document["v_template"][flame_document["f"][faces]]
        gnm_arrays["template_vertex_positions"][:68] = np.einsum("nvc,nv->nc", corners, weights)
        model, _ = write_assets(gnm_dir, gnm_arrays)
    config = tmp_path / "talkingfacekit.toml"
    config.write_text("", encoding="utf-8")
    analysis = TalkingFaceSequence.from_video(source_video).analyze()
    extracted: list[FlameResult] = []

    def extract(sequence: TalkingFaceSequence) -> FlameResult:
        result = replace(fake_flame(sequence), model_variant="flame-2020-generic")
        extracted.append(result)
        return result

    output = tmp_path / "dataset"
    manifest = analysis.export_dataset(
        output,
        export_clip=False,
        parameters=parameters,
        meshes=meshes,
        extractor=extract,
        config_file=config,
    )
    (flame,) = extracted
    info = json.loads((output / "dataset_info.json").read_text("utf-8"))
    assert info["failures"] == []
    row = json.loads(manifest.read_text("utf-8"))
    references = [row[name] for name in ("flame", "mesh", "gnm", "gnm_mesh") if row[name]]
    assert {Path(path).name for path in references} == names
    sample = output / "samples" / row["sample_id"]
    assert {path.name for path in sample.iterdir()} == names
    assert info["schema_version"] == 3
    assert info["export_config"]["parameters"] == list(parameters)
    assert info["export_config"]["meshes"] == list(meshes)

    if row["gnm"]:
        assert model is not None
        gnm_path = output / row["gnm"]
        with np.load(gnm_path, allow_pickle=False) as gnm_archive:
            assert "shape" not in gnm_archive.files and "expression" not in gnm_archive.files
        gnm = GnmResult.load(gnm_path)
        assert gnm.provenance["gnm_fit"]
        np.testing.assert_array_equal(gnm.timestamps_seconds, flame.timestamps_seconds)
        np.testing.assert_array_equal(gnm.estimated, flame.estimated)
        standalone = GnmHead(model).decode(gnm)
        assert standalone.vertex_count == 70
        if row["gnm_mesh"]:
            with np.load(output / row["gnm_mesh"], allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["vertices"], standalone.vertices)
    for key in ("mesh", "gnm_mesh"):
        if row[key]:
            with np.load(output / row[key], allow_pickle=False) as archive:
                np.testing.assert_array_equal(
                    archive["timestamps_seconds"], flame.timestamps_seconds
                )
                np.testing.assert_array_equal(archive["frame_indices"], flame.frame_indices)
                np.testing.assert_array_equal(archive["detected"], flame.estimated)


def test_media_only_dataset_skips_facial_estimation(
    tmp_path: Path, source_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(deeptalk, "analyze_sequence", lambda *args, **kwargs: selection((0.4, 1.2)))
    monkeypatch.setattr(model_assets, "require_model", lambda *args, **kwargs: pytest.fail("model"))
    analysis = TalkingFaceSequence.from_video(source_video).analyze()

    manifest = analysis.export_dataset(tmp_path, parameters=(), meshes=(), export_mesh=True)

    row = json.loads(manifest.read_text("utf-8"))
    assert all(row[name] is None for name in ("flame", "mesh", "gnm", "gnm_mesh", "flame_coverage"))
    assert (tmp_path / row["clip"]).is_file()
    assert (row["start_seconds"], row["end_seconds"]) == (0.4, 1.2)


def test_missing_flame_assets_leave_existing_export_usable(
    tmp_path: Path, source_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(deeptalk, "analyze_sequence", lambda *args, **kwargs: selection((0.4, 1.2)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(flame_integration, "_BUNDLED_MODEL", tmp_path / "generic_model.pkl")
    analysis = TalkingFaceSequence.from_video(source_video).analyze()
    output = tmp_path / "dataset"
    manifest = analysis.export_dataset(output, extractor=fake_flame)
    original = manifest.read_bytes()

    with pytest.raises(FileNotFoundError, match="generic_model.pkl"):
        analysis.export_dataset(output, parameters=("gnm",), extractor=fake_flame, overwrite=True)

    assert manifest.read_bytes() == original
    assert (output / json.loads(original)["flame"]).is_file()
    assert not (tmp_path / ".dataset.export.lock").exists()


def test_requested_wav_failure_discards_the_sample_and_continues(
    tmp_path: Path, source_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        deeptalk, "analyze_sequence", lambda *args, **kwargs: selection((0.4, 1.2), (1.6, 2.4))
    )
    analysis = TalkingFaceSequence.from_video(source_video).analyze()
    write_wav = audio_io.write_wav

    def write(
        source: Path, path: Path, *, start_seconds: float, end_seconds: float
    ) -> audio_io.WavExport:
        if start_seconds == 0.4:
            path.write_bytes(b"partial WAV")
            raise OSError("WAV write failed")
        return write_wav(source, path, start_seconds=start_seconds, end_seconds=end_seconds)

    monkeypatch.setattr(audio_io, "write_wav", write)
    output = tmp_path / "dataset"
    manifest = analysis.export_dataset(output, export_wav=True, extractor=fake_flame)

    row = json.loads(manifest.read_text("utf-8"))
    assert row["start_seconds"] == 1.6
    assert (output / row["clip"]).is_file() and (output / row["wav"]).is_file()
    assert len(list((output / "samples").iterdir())) == 1
    info = json.loads((output / "dataset_info.json").read_text("utf-8"))
    assert info["schema_version"] == 2
    assert info["failures"][0]["stage"] == "wav"
    assert info["failures"][0]["message"] == "WAV write failed"


def test_collection_dataset_excludes_misaligned_results_and_retains_analysis_failures(
    tmp_path: Path, source_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"broken")
    monkeypatch.setattr(deeptalk, "analyze_sequence", lambda *args, **kwargs: selection((0.4, 1.2)))
    collection = TalkingFaceCollection.from_videos([bad, source_video]).analyze()

    def misaligned(sequence: TalkingFaceSequence) -> FlameResult:
        result = fake_flame(sequence)
        return replace(result, timestamps_seconds=result.timestamps_seconds + 0.01)

    output = tmp_path / "dataset"
    manifest = collection.export_dataset(output, extractor=misaligned)
    assert manifest.read_text("utf-8") == ""
    info = json.loads((output / "dataset_info.json").read_text("utf-8"))
    assert [failure["stage"] for failure in info["failures"]] == ["analysis", "flame"]
    assert "timestamp" in info["failures"][-1]["message"]
    assert not any((output / "samples").iterdir())


def test_empty_dataset_does_not_load_models(
    tmp_path: Path, source_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(deeptalk, "analyze_sequence", lambda *args, **kwargs: selection())
    monkeypatch.setattr(model_assets, "require_model", lambda *args, **kwargs: pytest.fail("model"))
    monkeypatch.setattr(
        flame_integration, "FlameDecoder", lambda *args, **kwargs: pytest.fail("mesh")
    )
    analysis = TalkingFaceSequence.from_video(source_video).analyze()
    manifest = analysis.export_dataset(tmp_path / "dataset", export_wav=True, export_mesh=True)
    assert manifest.read_text("utf-8") == ""


@pytest.fixture
def folder(tmp_path: Path, source_video: Path) -> Path:
    """Two decodable videos and one corrupt file, discovered as a, b (corrupt), c."""
    videos = tmp_path / "videos"
    videos.mkdir()
    shutil.copyfile(source_video, videos / "a.mkv")
    (videos / "b.mp4").write_bytes(b"corrupt")
    shutil.copyfile(source_video, videos / "c.mkv")
    return videos


def test_folder_dataset_links_videos_segments_and_failures(
    tmp_path: Path, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        deeptalk, "analyze_sequence", lambda *args, **kwargs: selection((0.4, 1.2), (1.6, 2.4))
    )
    output = tmp_path / "dataset"

    videos = build_dataset(
        TalkingFaceCollection.from_folder(folder), output, extract_flame=fake_flame
    )

    assert [item.source.name for item in videos] == ["a.mkv", "b.mp4", "c.mkv"]
    assert [item.directory.name for item in videos] == ["0001-a", "0002-b", "0003-c"]
    assert videos[1].error is not None and videos[1].segments == ()
    assert not videos[1].directory.exists()
    document = json.loads((output / "dataset.json").read_text("utf-8"))
    assert document["kind"] == "talkingfacekit.dataset"
    assert document["schema_version"] == 1
    assert (document["total_videos"], document["completed_videos"]) == (3, 3)
    assert (document["failed_videos"], document["exported_segments"]) == (1, 4)
    assert document["failed_segments"] == 0
    entries = document["videos"]
    assert [entry["status"] for entry in entries] == ["completed", "failed", "completed"]
    assert entries[1]["error"]["type"] == "ValueError"
    assert entries[1]["analysis"] is None and entries[1]["segments"] == []
    for entry, video in zip(entries, ("a.mkv", "b.mp4", "c.mkv"), strict=True):
        assert entry["source"] == str((folder / video).resolve())
    for entry in (entries[0], entries[2]):
        assert (output / entry["analysis"]).is_file()
        bounds = [(item["start_seconds"], item["end_seconds"]) for item in entry["segments"]]
        assert bounds == [(0.4, 1.2), (1.6, 2.4)]
        for item in entry["segments"]:
            assert item["error"] is None and item["face_id"] == 1
            metadata = json.loads((output / item["metadata"]).read_text("utf-8"))
            assert metadata["source"] == entry["source"]
            assert (metadata["start_seconds"], metadata["end_seconds"]) == (
                item["start_seconds"],
                item["end_seconds"],
            )
            segment_directory = (output / item["metadata"]).parent
            assert segment_directory == output / item["directory"]
            flame = FlameResult.load(segment_directory / metadata["flame"]["path"])
            assert flame.source.path.resolve() == Path(entry["source"])
            clip_times = clip_timestamps(segment_directory / metadata["clip"]["path"])
            np.testing.assert_allclose(
                clip_times + metadata["clip"]["source_time_offset_seconds"],
                flame.timestamps_seconds,
                atol=1e-3,
            )


def test_folder_dataset_records_segment_failures_and_continues(
    tmp_path: Path, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        deeptalk, "analyze_sequence", lambda *args, **kwargs: selection((0.4, 1.2), (1.6, 2.4))
    )
    calls = 0

    def fail_first(sequence: TalkingFaceSequence) -> FlameResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("simulated reconstruction failure")
        return fake_flame(sequence)

    output = tmp_path / "dataset"
    build_dataset(TalkingFaceCollection.from_folder(folder), output, extract_flame=fail_first)

    document = json.loads((output / "dataset.json").read_text("utf-8"))
    assert (document["exported_segments"], document["failed_segments"]) == (3, 1)
    failed = document["videos"][0]["segments"][0]
    assert failed["metadata"] is None
    assert failed["error"] == {
        "stage": "flame",
        "type": "RuntimeError",
        "message": "simulated reconstruction failure",
    }
    assert not (output / failed["directory"]).exists()


def test_interrupted_folder_keeps_completed_videos_in_dataset_json(
    tmp_path: Path, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(deeptalk, "analyze_sequence", lambda *args, **kwargs: selection((0.4, 1.2)))
    seen: list[Path] = []

    def interrupt_on_last_video(sequence: TalkingFaceSequence) -> FlameResult:
        seen.append(sequence.source.path)
        if sequence.source.path.name == "c.mkv":
            raise KeyboardInterrupt
        return fake_flame(sequence)

    output = tmp_path / "dataset"
    with pytest.raises(KeyboardInterrupt):
        build_dataset(
            TalkingFaceCollection.from_folder(folder),
            output,
            extract_flame=interrupt_on_last_video,
        )

    document = json.loads((output / "dataset.json").read_text("utf-8"))
    assert (document["total_videos"], document["completed_videos"]) == (3, 2)
    assert document["exported_segments"] == 1
    assert (output / document["videos"][0]["segments"][0]["metadata"]).is_file()
    assert not (output / "0003-c" / "segment_001").exists()


def test_existing_dataset_is_refused_before_analysis_unless_overwrite(
    tmp_path: Path, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []

    def analyze(sequence: TalkingFaceSequence, **kwargs: object) -> ActiveSpeakerResult:
        calls.append(sequence.source.path)
        return selection((0.4, 1.2))

    monkeypatch.setattr(deeptalk, "analyze_sequence", analyze)
    collection = TalkingFaceCollection.from_folder(folder)
    output = tmp_path / "dataset"
    build_dataset(collection, output, extract_flame=fake_flame)
    before = (output / "dataset.json").read_bytes()

    with pytest.raises(FileExistsError):
        build_dataset(collection, output, extract_flame=fake_flame)
    assert len(calls) == 2
    assert (output / "dataset.json").read_bytes() == before

    build_dataset(collection, output, extract_flame=fake_flame, overwrite=True)
    assert len(calls) == 4


def test_empty_folder_writes_an_empty_dataset_without_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbid(*args: object, **kwargs: object) -> ActiveSpeakerResult:
        raise AssertionError("no model may run")

    monkeypatch.setattr(deeptalk, "analyze_sequence", forbid)
    empty = tmp_path / "videos"
    empty.mkdir()

    assert (
        build_dataset(
            TalkingFaceCollection.from_folder(empty), tmp_path / "dataset", extract_flame=fake_flame
        )
        == ()
    )
    document = json.loads((tmp_path / "dataset" / "dataset.json").read_text("utf-8"))
    assert (document["total_videos"], document["completed_videos"]) == (0, 0)
    assert document["videos"] == []
