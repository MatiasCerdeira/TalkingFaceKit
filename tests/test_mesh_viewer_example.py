import json
import shutil
import subprocess
import sys
import webbrowser
from dataclasses import replace
from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path
from threading import Event, Thread
from types import ModuleType

import pytest
from test_active_speaker_report import extract_report_payload
from test_analysis_api import evidence, sequence

from talkingfacekit import AnalysisConfig, TalkingFaceSequence, VideoAnalysisResult
from talkingfacekit.active_speaker import (
    ActiveSpeakerResult,
    CandidatePolicy,
    PreliminarySegment,
    build_candidate_runs,
)
from talkingfacekit.integrations import deeptalk
from talkingfacekit.settings import WorkflowSettings, load_workflow_settings


@pytest.fixture
def mesh_viewer(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import visualizador

    return visualizador


def test_viewer_evidence_uses_final_visual_decisions(
    mesh_viewer: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = replace(
        evidence(),
        preliminary_segments=(
            PreliminarySegment(9, 10, "rejected", None, ("no_speech",), (), None),
            PreliminarySegment(
                10,
                18,
                "candidate",
                1,
                ("single_visible_face", "positive_raw_active_speaker_score"),
                (1,),
                2.0,
            ),
        ),
    )
    monkeypatch.setattr(deeptalk, "analyze_sequence", lambda *args, **kwargs: raw)
    analysis = TalkingFaceSequence(sequence().source, 9, 19).analyze(visual_filter=True)

    discarded = mesh_viewer._discarded(analysis)
    assert [
        (row["start_seconds"], row["end_seconds"], row["reason_codes"]) for row in discarded
    ] == [
        (9, 10, ("no_speech",)),
        (13, 14, ("head_yaw_exceeded",)),
        (18, 19, ("no_evidence",)),
    ]
    assert mesh_viewer._discarded(analysis, video_end_seconds=18) == discarded[:2]
    clips: list[dict[str, object]] = [{"start_seconds": 14.0, "end_seconds": 18.0, "face_id": 1}]
    mesh_viewer._add_evidence(analysis, clips)
    assert clips[0]["asd_score"] == 2.0
    assert clips[0]["face_coverage"] == 1.0
    assert clips[0]["visual_passing"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("minimum", "pause", "expected", "expected_intervals"),
    [
        (None, 0.0, (3.0, 2.0), ()),
        (0.5, 0.0, (0.5, 0.5), ((10, 10.8), (11.2, 12))),
        (0.5, 0.5, (0.5, 0.5), ((10, 12),)),
    ],
)
def test_viewer_applies_duration_and_pause_limits(
    mesh_viewer: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    minimum: float | None,
    pause: float,
    expected: tuple[float, float],
    expected_intervals: tuple[tuple[float, float], ...],
) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        "[candidate_policy]\nminimum_duration_seconds = 3.0\n"
        "[visual_policy]\nminimum_duration_seconds = 2.0\n",
        encoding="utf-8",
    )
    video = tmp_path / "source.mp4"
    video.touch()
    original = sequence()
    source = replace(original.source, path=video)
    monkeypatch.setattr(
        TalkingFaceSequence, "from_video", lambda path: TalkingFaceSequence(source, 10, 18)
    )
    monkeypatch.setattr(mesh_viewer, "_video_bounds", lambda path: None)

    def analyze(
        sequence: TalkingFaceSequence,
        *,
        candidate_policy: CandidatePolicy,
        score_window_seconds: float,
    ) -> ActiveSpeakerResult:
        assert score_window_seconds == 0.25
        raw = replace(
            evidence(),
            preliminary_segments=(
                PreliminarySegment(
                    10, 10.8, "candidate", 1, ("positive_raw_active_speaker_score",), (1,), 2.0
                ),
                PreliminarySegment(
                    10.8, 11.2, "rejected", 1, ("non_positive_active_speaker_score",), (1,), -1.0
                ),
                PreliminarySegment(
                    11.2, 12, "candidate", 1, ("positive_raw_active_speaker_score",), (1,), 2.0
                ),
            ),
            candidate_policy=candidate_policy,
            candidate_runs=(),
        )
        return replace(raw, candidate_runs=build_candidate_runs(raw))

    monkeypatch.setattr(deeptalk, "analyze_sequence", analyze)

    def export(result: VideoAnalysisResult, output_dir: Path, *, config_file: Path) -> Path:
        assert config_file == config
        assert result.config is not None and result.config.visual_policy is not None
        assert result.config.candidate_policy.maximum_bridge_gap_seconds == pause
        assert result.config.speaker_window_seconds == 0.25
        assert (
            result.config.candidate_policy.minimum_duration_seconds,
            result.config.visual_policy.minimum_duration_seconds,
        ) == expected
        intervals = [
            (segment.start_seconds, segment.end_seconds) for segment in result.selected_segments
        ]
        for interval, expected_interval in zip(intervals, expected_intervals, strict=True):
            assert interval == pytest.approx(expected_interval)
        output_dir.mkdir()
        (output_dir / "dataset_info.json").write_text('{"failures":[]}', encoding="utf-8")
        manifest = output_dir / "manifest.jsonl"
        manifest.touch()
        return manifest

    monkeypatch.setattr(VideoAnalysisResult, "export_dataset", export)
    options = {"maximum_bridge_gap_seconds": pause}
    if minimum is not None:
        options["minimum_duration_seconds"] = minimum
    analysis = mesh_viewer._viewer_config(load_workflow_settings(config).analysis, options)
    result = mesh_viewer._analyze(video, config, analysis, video_name="Interview.mp4")
    assert result["failures"] == []
    assert result["applied_min_duration_seconds"] == expected[0]
    assert result["applied_max_pause_seconds"] == pause
    assert result["has_report"] is True
    assert isinstance(result["discarded"], list)
    rejected_pause = {
        "start_seconds": 10.8,
        "end_seconds": 11.2,
        "status": "rejected",
        "reason_codes": ("non_positive_active_speaker_score",),
    }
    assert (rejected_pause in result["discarded"]) == (pause == 0)
    report = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert 'data-theme="light"' in report
    assert extract_report_payload(report)["video"] == {
        "name": "Interview.mp4",
        "url": "source.mp4",
        "width": 640,
        "height": 480,
    }


def test_viewer_can_disable_and_enable_visual_filter(mesh_viewer: ModuleType) -> None:
    base = WorkflowSettings().analysis
    disabled = mesh_viewer._viewer_config(base, {"visual_filter": False})
    assert disabled.visual_policy is None
    enabled = mesh_viewer._viewer_config(disabled, {"visual_filter": True})
    assert enabled.visual_policy == base.visual_policy


def test_viewer_launcher_opens_its_own_address(
    mesh_viewer: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    opened = Event()
    addresses: list[str] = []

    def open_browser(url: str) -> None:
        addresses.append(url)
        opened.set()

    def serve(server: HTTPServer) -> None:
        assert opened.wait(timeout=5)
        assert addresses == [f"http://127.0.0.1:{server.server_port}/"]

    monkeypatch.setattr(sys, "argv", ["visualizador.py"])
    monkeypatch.setattr(webbrowser, "open", open_browser)
    monkeypatch.setattr(mesh_viewer._Server, "serve_forever", serve)
    mesh_viewer.main()
    assert capsys.readouterr().out.strip() == addresses[0]


def test_local_browser_upload_download_and_lazy_mesh(
    mesh_viewer: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the example's HTTP entry points over loopback with an in-memory model substitute."""
    sample = "b" * 24
    uploaded = b"synthetic upload"
    encoded_clip = b"synthetic clip"
    config = tmp_path / "config.toml"
    preset = "[candidate_policy]\nminimum_raw_score = 0.3\nminimum_face_coverage = 0.82\n"
    config.write_text(preset, encoding="utf-8")
    mesh_calls: list[Path] = []
    received_durations: list[float | None] = []

    def analyze(
        video: Path, settings: Path, selected: AnalysisConfig, *, video_name: str
    ) -> dict[str, object]:
        assert settings == config
        assert video_name == "./my clip.mp4"
        assert video.read_bytes() == uploaded
        assert selected.candidate_policy.minimum_raw_score == 0.7
        assert selected.candidate_policy.minimum_face_coverage == 0.82
        assert selected.candidate_policy.maximum_bridge_gap_seconds == 0.6
        assert selected.candidate_policy.maximum_face_gap_seconds == 0.15
        assert selected.visual_policy is not None
        assert selected.visual_policy.maximum_absolute_yaw_degrees == 52
        assert selected.visual_policy.minimum_face_size_pixels == 90
        received_durations.append(selected.candidate_policy.minimum_duration_seconds)
        directory = video.parent / "dataset" / "samples" / sample
        directory.mkdir(parents=True)
        (directory / "clip.mp4").write_bytes(encoded_clip)
        (video.parent / "report.html").write_bytes(b"<title>Diagnostics</title>")
        return {"clips": [{"sample_id": sample}], "selected_count": 1, "has_report": True}

    def render(clip: Path, output: Path) -> None:
        mesh_calls.append(output)
        output.write_text("<title>Mesh</title>", encoding="utf-8")

    monkeypatch.setattr(mesh_viewer, "_analyze", analyze)
    monkeypatch.setattr(mesh_viewer, "_render_mesh", render)
    with mesh_viewer._Server(0, tmp_path, config) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            connection.request("GET", "/")
            response = connection.getresponse()
            assert response.status == 200 and response.getheader("Cache-Control") == "no-store"
            page = response.read()
            assert b'data-viewer-server="4"' in page
            assert b"TalkingFaceKit \xc2\xb7 Visualizador" in page
            assert b'"minimum_raw_score": 0.3' in page
            assert b'"maximum_bridge_gap_seconds": 0.0' in page
            assert b'"preset_maximum_pause_seconds": 1.25' in page
            assert b'id="minimum_face_coverage"' not in page
            assert b"keep-full" not in page

            options = {
                "minimum_duration_seconds": 1.5,
                "minimum_raw_score": 0.7,
                "maximum_bridge_gap_seconds": 0.6,
                "maximum_face_gap_seconds": 0.15,
                "maximum_absolute_yaw_degrees": 52,
                "minimum_face_size_pixels": 90,
                "mesh_model": "gnm",
            }
            headers = {"X-Video-Name": ".%2Fmy%20clip.mp4", "X-Viewer-Options": json.dumps(options)}
            connection.request("POST", "/analyze", uploaded, headers)
            response = connection.getresponse()
            assert response.status == 200
            body = json.loads(response.read())
            assert body["name"] == "./my clip.mp4"
            assert body["selected_count"] == 1
            assert body["has_report"] is True
            assert body["mesh_model"] == "gnm"
            assert config.read_text(encoding="utf-8") == preset
            run = f"/{body['run']}"
            connection.request("GET", f"{run}/report.html")
            response = connection.getresponse()
            assert response.status == 200 and response.read() == b"<title>Diagnostics</title>"
            connection.request("GET", f"{run}/source.mp4", headers={"Range": "bytes=0-4"})
            response = connection.getresponse()
            assert response.status == 206 and response.read() == uploaded[:5]
            assert not mesh_calls
            assert received_durations == [1.5]

            for invalid in (0, -1, float("nan"), float("inf")):
                bad_options = {**options, "minimum_duration_seconds": invalid}
                connection.request(
                    "POST",
                    "/analyze",
                    uploaded,
                    {**headers, "X-Viewer-Options": json.dumps(bad_options)},
                )
                response = connection.getresponse()
                assert response.status == 422 and b"finite and positive" in response.read()
            assert received_durations == [1.5]

            directory = f"/{body['run']}/dataset/samples/{sample}"
            connection.request("GET", f"{directory}/clip.mp4")
            response = connection.getresponse()
            assert response.status == 200 and response.read() == encoded_clip

            connection.request("GET", f"{directory}/clip.mp4", headers={"Range": "bytes=2-5"})
            response = connection.getresponse()
            assert response.status == 206
            assert response.getheader("Content-Range") == f"bytes 2-5/{len(encoded_clip)}"
            assert response.read() == encoded_clip[2:6]

            connection.request("GET", f"{directory}/clip.mp4", headers={"Range": "bytes=-4"})
            response = connection.getresponse()
            assert response.status == 206 and response.read() == encoded_clip[-4:]

            for mesh_page in ("mesh.html", "gnm.html"):
                for _ in range(2):
                    connection.request("GET", f"{directory}/{mesh_page}")
                    response = connection.getresponse()
                    assert response.status == 200 and response.read() == b"<title>Mesh</title>"
            assert [item.name for item in mesh_calls] == ["mesh.html", "gnm.html"]
        finally:
            connection.close()
            server.shutdown()
            thread.join()


def test_viewer_drop_processes_folder_batches() -> None:
    """Run the page's JavaScript in Node with synthetic browser directory entries."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the browser-free directory drop test")
    harness = Path(__file__).with_name("mesh_viewer_drop.cjs")
    page = harness.parent.parent / "examples" / "mesh_viewer.html"
    completed = subprocess.run(
        [node, str(harness), str(page)], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
