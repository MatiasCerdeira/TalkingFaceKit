import hashlib
import json
import logging
from pathlib import Path

import pytest

from talkingfacekit import (
    ActiveSpeakerProvenance,
    ActiveSpeakerResult,
    ActiveSpeakerScoreWindow,
    AnalysisConfig,
    AnalysisTimings,
    TalkingFaceSequence,
    VideoAnalysisResult,
    VideoMetadata,
    VideoSource,
    cli,
    performance,
    processing,
    workflows,
)
from talkingfacekit.rendering import metrics as renderer
from talkingfacekit.settings import load_workflow_settings


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> list[AnalysisConfig]:
    configs: list[AnalysisConfig] = []

    class Runner:
        def __init__(self, config: AnalysisConfig) -> None:
            self.config = config
            configs.append(config)

        def analyze(self, sequence: TalkingFaceSequence) -> VideoAnalysisResult:
            if sequence.source.path.stem == "bad":
                raise ValueError("corrupt source")
            return VideoAnalysisResult(
                sequence.source,
                0,
                sequence.end_seconds,
                ActiveSpeakerResult(
                    face_observations=(),
                    speech_intervals=(),
                    score_windows=(ActiveSpeakerScoreWindow(0, 10, {}),),
                    provenance=ActiveSpeakerProvenance("fake"),
                ),
                timings=AnalysisTimings(0.001, total_seconds=0.002),
            )

    monkeypatch.setattr(performance, "VideoAnalyzer", Runner)
    monkeypatch.setattr(processing, "VideoAnalyzer", Runner)
    monkeypatch.setattr(
        TalkingFaceSequence,
        "from_video",
        lambda path: TalkingFaceSequence(VideoSource(path, VideoMetadata(640, 480, 25, 10, True))),
    )
    monkeypatch.setattr(workflows, "require_metrics_renderer", lambda: "/* fixture */")
    monkeypatch.setattr(renderer, "require_metrics_renderer", lambda: "/* fixture */")
    return configs


def test_help_exposes_tasks_and_keeps_technical_options_in_advanced(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as status:
        cli.main(["--help"])
    assert status.value.code == 0
    help_text = capsys.readouterr().out
    assert "analizar" in help_text and "medir" in help_text and "graficar" in help_text
    assert "--sync-minimum-confidence" not in help_text
    assert "avanzado" in help_text
    with pytest.raises(SystemExit) as status:
        cli.main(["avanzado", "--help"])
    assert status.value.code == 0
    assert "analyze-video" in capsys.readouterr().out


@pytest.mark.parametrize("folder", [False, True])
def test_analyze_video_and_folder_share_defaults_and_save_results_once(
    runner: list[AnalysisConfig],
    tmp_path: Path,
    folder: bool,
) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"synthetic")
    output = tmp_path / "analysis"
    assert cli.main(["analizar", str(tmp_path if folder else video), "--salida", str(output)]) == 0
    assert len(runner) == 1 and runner[0].visual_policy is not None
    document = json.loads((output / "performance.json").read_text(encoding="utf-8"))
    assert len(document["trials"]) == 1
    assert document["sampling"]["duration_seconds"] is None
    assert (output / "videos" / "0001-video.json").is_file()
    assert (output / "videos" / "0001-video.html").is_file()
    assert (output / "graficos" / "index.html").is_file()
    assert document["trials"][0]["analysis_output"].endswith("0001-video.json")
    assert document["trials"][0]["selected_segment_durations_seconds"] == []
    assert document["sources"][str(video)]["sha256"] == hashlib.sha256(b"synthetic").hexdigest()


def test_measure_uses_shared_config_and_records_failures_without_replacing_runs(
    runner: list[AnalysisConfig],
    tmp_path: Path,
) -> None:
    video = tmp_path / "video.mp4"
    video.touch()
    config = tmp_path / "custom.toml"
    config.write_text(
        "[analysis]\nvisual_filter = false\n[measurement]\nsample_seconds = 12\nrepetitions = 2\n",
        encoding="utf-8",
    )
    output = tmp_path / "measurement"
    assert cli.main(["medir", str(video), "--config", str(config), "--salida", str(output)]) == 0
    assert runner[0].visual_policy is None
    document = json.loads((output / "performance.json").read_text(encoding="utf-8"))
    assert len(document["trials"]) == 2
    assert document["sampling"]["duration_seconds"] == 12
    assert not (output / "videos").exists()
    with pytest.raises(SystemExit) as status:
        cli.main(["medir", str(video), "--salida", str(output)])
    assert status.value.code == 2
    assert len(runner) == 1  # Reject before constructing another model runner.
    bad = tmp_path / "bad.mp4"
    bad.touch()
    assert cli.main(["medir", str(bad), "--salida", str(tmp_path / "failed")]) == 1


def test_graficar_reuses_saved_data_and_restores_logging(
    runner: list[AnalysisConfig],
    tmp_path: Path,
) -> None:
    video = tmp_path / "video.mp4"
    video.touch()
    assert cli.main(["analizar", str(video), "--salida", str(tmp_path / "analysis")]) == 0
    previous = logging.root.manager.disable
    assert (
        cli.main(["graficar", str(tmp_path / "analysis"), "--salida", str(tmp_path / "graphs")])
        == 0
    )
    assert len(runner) == 1
    assert logging.root.manager.disable == previous


def test_configuration_paths_are_relative_to_file_and_typos_fail_early(tmp_path: Path) -> None:
    config = tmp_path / "options.toml"
    config.write_text(
        '[analysis]\nsyncnet_model="assets/sync.model"\n[smirk]\ncheckpoint="assets/checkpoint.pt"\n',
        encoding="utf-8",
    )
    settings = load_workflow_settings(config)
    assert settings.analysis.syncnet_model == tmp_path / "assets" / "sync.model"
    assert settings.smirk_checkpoint == tmp_path / "assets" / "checkpoint.pt"
    for content in (
        "[measurement]\nrepetitions=true",
        '[analysis]\nvisual_filter="yes"',
        "[analisis]\nvisual_filter=true",
        "[analysis]\nvisual_filter=false\n[visual_policy]\nminimum_face_size_pixels=80",
    ):
        config.write_text(content, encoding="utf-8")
        with pytest.raises((ValueError, TypeError)):
            load_workflow_settings(config)


def test_configuration_sets_the_expected_sync_offset(tmp_path: Path) -> None:
    config = tmp_path / "options.toml"
    config.write_text(
        '[analysis]\nsyncnet_model="sync.model"\n'
        "[synchronization_policy]\nexpected_offset_seconds=0.0\n",
        encoding="utf-8",
    )
    policy = load_workflow_settings(config).analysis.synchronization_policy
    assert policy.expected_offset_seconds == 0.0
    config.write_text('[analysis]\nsyncnet_model="sync.model"\n', encoding="utf-8")
    assert load_workflow_settings(
        config
    ).analysis.synchronization_policy.expected_offset_seconds == (0.08)


def test_empty_selection_flame_loads_no_model(
    runner: list[AnalysisConfig],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from talkingfacekit.integrations import model_assets, smirk

    monkeypatch.setattr(
        smirk, "SmirkEncoder", lambda *a, **kw: pytest.fail("No model for empty selection")
    )
    monkeypatch.setattr(
        model_assets,
        "require_model",
        lambda *a, **kw: pytest.fail("No download for empty selection"),
    )
    video = tmp_path / "video.mp4"
    video.touch()
    source = tmp_path / "analysis"
    assert cli.main(["analizar", str(video), "--salida", str(source)]) == 0
    output = tmp_path / "flame"
    assert cli.main(["extraer-flame", str(source), "--salida", str(output)]) == 0
    document = json.loads((output / "flame.json").read_text(encoding="utf-8"))
    assert document["status"] == "completed" and document["intervals"] == []
    assert document["selected_face_identity_enforced"] is False


def test_evaluate_uses_shared_policy_and_keeps_human_labels_unchanged(
    runner: list[AnalysisConfig],
    tmp_path: Path,
) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"synthetic")
    annotations = tmp_path / "annotations.json"
    labels = json.dumps(
        [{"file": "video.mp4", "start_seconds": 0, "end_seconds": 10, "selected": [[0, 3]]}]
    )
    annotations.write_text(labels, encoding="utf-8")
    output = tmp_path / "evaluation"
    assert (
        cli.main(
            ["evaluar", str(video), "--anotaciones", str(annotations), "--salida", str(output)]
        )
        == 0
    )
    saved = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    assert saved["overall"]["recall"] == 0
    assert saved["cases"][0]["timings"]["total_seconds"] == 0.002
    assert runner[0].visual_policy is not None
    assert annotations.read_text(encoding="utf-8") == labels
    assert (output / "graficos" / "index.html").is_file()


@pytest.mark.parametrize("changed_source", [False, True])
@pytest.mark.parametrize("default_paths", [False, True])
def test_flame_reuses_encoder_and_verifies_source_before_loading(
    runner: list[AnalysisConfig],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed_source: bool,
    default_paths: bool,
) -> None:
    from talkingfacekit.integrations import model_assets, smirk

    video = tmp_path / "video.mp4"
    video.write_bytes(b"synthetic")
    source = tmp_path / "analysis"
    assert cli.main(["analizar", str(video), "--salida", str(source)]) == 0
    evidence_path = source / "videos" / "0001-video.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    evidence["selected_intervals"] = [
        {"source_start_seconds": start, "source_end_seconds": end, "face_id": 1}
        for start, end in ((0, 2), (4, 6))
    ]
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    checkpoint = tmp_path / "checkpoint.pt"
    landmarker = tmp_path / "landmarker.task"
    checkpoint.touch()
    landmarker.touch()
    config = tmp_path / "smirk.toml"
    config.write_text(
        "[smirk]\n"
        if default_paths
        else '[smirk]\ncheckpoint="checkpoint.pt"\nlandmarker="landmarker.task"\n',
        encoding="utf-8",
    )
    models = {model_assets.SMIRK: checkpoint, model_assets.FACE_LANDMARKER: landmarker}
    resolved: list[model_assets.ModelAsset] = []
    loaded: list[Path] = []
    intervals: list[tuple[float, float | None]] = []

    def resolve(asset: model_assets.ModelAsset, *, offline: bool, local_path: Path) -> Path:
        assert default_paths and not offline
        assert local_path == tmp_path / asset.local_path and not local_path.exists()
        resolved.append(asset)
        return models[asset]

    class Result:
        frame_count = 50
        estimated_count = 40

        def save(self, path: Path) -> Path:
            path.write_bytes(b"synthetic parameter archive")
            return path

    class Encoder:
        def __init__(self, checkpoint: Path, *, device: str) -> None:
            loaded.append(checkpoint)

        def extract(self, sequence: TalkingFaceSequence, *, landmarker_model: Path) -> Result:
            assert landmarker_model == landmarker
            intervals.append((sequence.start_seconds, sequence.end_seconds))
            return Result()

    monkeypatch.setattr(model_assets, "require_model", resolve)
    monkeypatch.setattr(smirk, "SmirkEncoder", Encoder)
    if changed_source:
        video.write_bytes(b"changed")
    output = tmp_path / "flame"
    arguments = ["extraer-flame", str(source), "--config", str(config), "--salida", str(output)]
    if changed_source:
        with pytest.raises(SystemExit) as status:
            cli.main(arguments)
        assert status.value.code == 2
        assert not resolved and not loaded
    else:
        assert cli.main(arguments) == 0
        assert resolved == (list(models) if default_paths else [])
        assert loaded == [checkpoint]
        assert intervals == [(0, 2), (4, 6)]
        assert (output / "graficos" / "index.html").is_file()
        saved = json.loads((output / "flame.json").read_text(encoding="utf-8"))
        assert len(saved["intervals"]) == 2
        assert saved["intervals"][0]["estimated_count"] == 40
