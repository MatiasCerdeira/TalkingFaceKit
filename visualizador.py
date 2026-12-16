"""Serve a local drag-and-drop example built on the TalkingFaceKit public API."""

import argparse
import json
import re
import webbrowser
from bisect import bisect_right
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from mimetypes import guess_type
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from typing import cast
from urllib.parse import unquote
from uuid import uuid4

import av

from talkingfacekit import TalkingFaceSequence
from talkingfacekit.analysis import AnalysisConfig, VideoAnalysisResult
from talkingfacekit.demo import render_active_speaker_report
from talkingfacekit.flame import FlameResult
from talkingfacekit.integrations.flame import FlameDecoder
from talkingfacekit.integrations.gnm import GnmHead
from talkingfacekit.integrations.model_assets import (
    FLAME2020,
    SMIRK_LEFT_EYELID,
    SMIRK_RIGHT_EYELID,
    require_model,
)
from talkingfacekit.rendering import render_face_mesh_html
from talkingfacekit.settings import load_workflow_settings
from talkingfacekit.visual import VisualPolicy

_SAMPLE = re.compile(
    r"/([0-9a-f]{32})/dataset/samples/([0-9a-f]{24})/(clip\.mp4|mesh\.html|gnm\.html)"
)
_REPORT = re.compile(r"/([0-9a-f]{32})/(report\.html|source\.[a-zA-Z0-9]{1,8})")
_CHUNK = 1024 * 1024
_PROJECT_ROOT = Path(__file__).resolve().parent
_CANDIDATE_FIELDS = (
    "minimum_duration_seconds",
    "minimum_raw_score",
    "maximum_bridge_gap_seconds",
    "maximum_face_gap_seconds",
)
_VISUAL_FIELDS = ("maximum_absolute_yaw_degrees", "minimum_face_size_pixels")
_GNM_ASSETS = (
    Path("models/gnm/gnm_head.npz"),
    Path("models/gnm/head_sparse_68.txt"),
    Path("models/smirk/landmark_embedding.npy"),
)


def _viewer_defaults(config: AnalysisConfig) -> dict[str, object]:
    visual = config.visual_policy or VisualPolicy()
    return {
        **{key: getattr(config.candidate_policy, key) for key in _CANDIDATE_FIELDS},
        **{key: getattr(visual, key) for key in _VISUAL_FIELDS},
        "minimum_duration_seconds": 0.5,
        "maximum_bridge_gap_seconds": 0.0,
        "preset_minimum_seconds": config.candidate_policy.minimum_duration_seconds,
        "preset_maximum_pause_seconds": config.candidate_policy.maximum_bridge_gap_seconds,
        "visual_filter": config.visual_policy is not None,
        "gnm_available": all((_PROJECT_ROOT / path).is_file() for path in _GNM_ASSETS),
    }


def _viewer_config(base: AnalysisConfig, options: dict[str, object]) -> AnalysisConfig:
    numeric = {}
    for key in (*_CANDIDATE_FIELDS, *_VISUAL_FIELDS):
        if key in options:
            value = options[key]
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise ValueError(f"{key} must be a number")
            numeric[key] = float(value)
    enabled = options.get("visual_filter", base.visual_policy is not None)
    if not isinstance(enabled, bool):
        raise TypeError("visual_filter must be true or false")
    candidate = replace(
        base.candidate_policy,
        **{key: numeric[key] for key in _CANDIDATE_FIELDS if key in numeric},
    )
    visual = None
    if enabled:
        visual = replace(
            base.visual_policy or VisualPolicy(),
            **{
                key: numeric[key]
                for key in (*_VISUAL_FIELDS, "minimum_duration_seconds")
                if key in numeric
            },
        )
    return replace(
        base, candidate_policy=candidate, visual_policy=visual, speaker_window_seconds=0.25
    )


def _discarded(
    analysis: VideoAnalysisResult, *, video_end_seconds: float | None = None
) -> list[dict[str, object]]:
    preliminary = analysis.active_speaker.preliminary_segments
    final = analysis.segments
    stages: list[list[tuple[float, float, str, tuple[str, ...]]]] = [
        [(item.start_seconds, item.end_seconds, item.status, item.reason_codes) for item in final],
        [
            (item.source_start_seconds, item.source_end_seconds, item.status, item.reason_codes)
            for item in preliminary
        ],
    ]
    starts = [[item[0] for item in stage] for stage in stages]
    bounds = {analysis.start_seconds}
    for stage in stages:
        bounds.update(point for start, end, _, _ in stage for point in (start, end))
    end = analysis.end_seconds or analysis.source.metadata.stream_duration_seconds
    if end is not None and end > analysis.start_seconds:
        bounds.add(end)
    discarded: list[dict[str, object]] = []
    if video_end_seconds is not None:
        bounds = {point for point in bounds if analysis.start_seconds <= point < video_end_seconds}
        bounds.add(video_end_seconds)
    for start, stop in pairwise(sorted(bounds)):
        if stop - start < 1e-8:
            continue
        status = "unassessed"
        reasons: tuple[str, ...] = ("no_evidence",)
        for index, stage in enumerate(stages):
            row = bisect_right(starts[index], start) - 1
            if row >= 0 and start < stage[row][1]:
                _, _, status, reasons = stage[row]
                if index == 1 and status == "candidate":
                    status, reasons = "unassessed", ("no_final_decision",)
                break
        if status == "candidate":
            continue
        if (
            discarded
            and discarded[-1]["end_seconds"] == start
            and discarded[-1]["status"] == status
            and discarded[-1]["reason_codes"] == reasons
        ):
            discarded[-1]["end_seconds"] = stop
        else:
            discarded.append(
                {
                    "start_seconds": start,
                    "end_seconds": stop,
                    "status": status,
                    "reason_codes": reasons,
                }
            )
    return discarded


def _video_bounds(video: Path) -> tuple[float, float] | None:
    with av.open(video) as media:
        stream = media.streams.video[0]
        if stream.time_base is None or stream.duration is None:
            return None
        start = stream.start_time or 0
        return float(start * stream.time_base), float((start + stream.duration) * stream.time_base)


def _add_evidence(analysis: VideoAnalysisResult, clips: list[dict[str, object]]) -> None:
    runs = analysis.active_speaker.candidate_runs
    starts = [run.source_start_seconds for run in runs]
    visual = (
        {
            (item.source_start_seconds, item.source_end_seconds, item.face_id): item.metrics
            for item in analysis.visual_filter.decisions
        }
        if analysis.visual_filter
        else {}
    )
    sync = (
        {
            (item.source_start_seconds, item.source_end_seconds, item.face_id): item
            for item in analysis.synchronization.decisions
        }
        if analysis.synchronization
        else {}
    )
    for clip in clips:
        start = cast(float, clip["start_seconds"])
        end = cast(float, clip["end_seconds"])
        face = cast(int, clip["face_id"])
        index = bisect_right(starts, start + 1e-8) - 1
        if index >= 0:
            run = runs[index]
            if run.face_id == face and end <= run.source_end_seconds + 1e-8:
                clip["asd_score"] = run.raw_score_mean
                clip["face_coverage"] = run.face_visibility_fraction
                decision = sync.get((run.source_start_seconds, run.source_end_seconds, face))
                if decision is not None:
                    clip["sync_offset"] = decision.estimated_offset_seconds
        metrics = visual.get((start, end, face))
        if metrics is not None:
            clip["visual_passing"] = metrics.passing_fraction
            clip["max_pose"] = metrics.maximum_absolute_yaw_pitch_roll_degrees
            clip["min_face_size"] = metrics.minimum_face_size_pixels
            clip["max_clipped"] = metrics.maximum_clipped_fraction


def _analyze(
    video: Path, config: Path, analysis_config: AnalysisConfig, *, video_name: str | None = None
) -> dict[str, object]:
    sequence = TalkingFaceSequence.from_video(video)
    analysis = sequence.analyze(analysis_config)
    video_bounds = _video_bounds(video)
    manifest = analysis.export_dataset(video.parent / "dataset", config_file=config)
    clips: list[dict[str, object]] = [
        json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
    ]
    _add_evidence(analysis, clips)
    info = json.loads(manifest.with_name("dataset_info.json").read_text(encoding="utf-8"))
    render_active_speaker_report(
        sequence,
        analysis.active_speaker,
        video.parent / "report.html",
        synchronization=analysis.synchronization,
        visual_filter=analysis.visual_filter,
        relative_video_url=True,
        light_theme=True,
        video_name=video_name,
    )
    return {
        "clips": clips,
        "has_report": True,
        "selected_count": len(analysis.selected_segments),
        "applied_min_duration_seconds": analysis_config.candidate_policy.minimum_duration_seconds,
        "applied_min_raw_score": analysis_config.candidate_policy.minimum_raw_score,
        "applied_max_pause_seconds": analysis_config.candidate_policy.maximum_bridge_gap_seconds,
        "discarded": _discarded(
            analysis, video_end_seconds=video_bounds[1] if video_bounds else None
        ),
        "failures": info["failures"],
    }


def _render_mesh(clip: Path, output: Path) -> None:
    use_gnm = output.name == "gnm.html"
    gnm_model, gnm_landmarks, embedding = (_PROJECT_ROOT / path for path in _GNM_ASSETS)
    if use_gnm and not all(path.is_file() for path in (gnm_model, gnm_landmarks, embedding)):
        raise FileNotFoundError("GNM requires local model, landmark and FLAME embedding files")
    result = FlameResult.load(clip.with_name("flame.npz"))
    model = require_model(FLAME2020)
    eyelids = (require_model(SMIRK_LEFT_EYELID), require_model(SMIRK_RIGHT_EYELID))
    decoder = FlameDecoder(
        model, smirk_eyelids=eyelids, landmark_embedding=embedding if use_gnm else None
    )
    mesh = decoder.decode(result)
    if use_gnm:
        gnm = GnmHead(gnm_model, landmarks=gnm_landmarks)
        mesh = gnm.decode(gnm.fit(result, decoder.landmarks(mesh)))
    render_face_mesh_html(
        mesh,
        output,
        title="Malla GNM" if use_gnm else "Malla FLAME",
        source_video=clip,
        video_time_offset_seconds=result.start_seconds,
        relative_video_url=True,
    )


class _Server(ThreadingHTTPServer):
    def __init__(self, port: int, root: Path, config: Path) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.root = root
        self.config = config
        self.analysis = load_workflow_settings(config).analysis
        self.processing = Lock()


class _Handler(BaseHTTPRequestHandler):
    def _local_request(self) -> bool:
        host = f"127.0.0.1:{cast(_Server, self.server).server_port}"
        if self.headers.get("Host") == host and self.headers.get("Origin") in (
            None,
            f"http://{host}",
        ):
            return True
        self.send_error(HTTPStatus.FORBIDDEN)
        return False

    def _json(self, status: HTTPStatus, data: dict[str, object]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._respond(status, "application/json; charset=utf-8", body)

    def _respond(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        """Stream an uploaded video to disk and return its selection and export results."""
        if not self._local_request():
            return
        if self.path != "/analyze" or "X-Video-Name" not in self.headers:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        server = cast(_Server, self.server)
        if not server.processing.acquire(blocking=False):
            self._json(HTTPStatus.CONFLICT, {"error": "Ya hay un video en procesamiento."})
            return
        payload: dict[str, object]
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0:
                raise ValueError("The upload must contain a video")
            options = json.loads(self.headers.get("X-Viewer-Options", "{}"))
            if not isinstance(options, dict) or set(options) - {
                *_CANDIDATE_FIELDS,
                *_VISUAL_FIELDS,
                "visual_filter",
                "mesh_model",
            }:
                raise ValueError("Invalid viewer options")
            analysis_config = _viewer_config(server.analysis, options)
            mesh_model = options.get("mesh_model", "flame")
            if mesh_model not in ("flame", "gnm"):
                raise ValueError("Mesh model must be FLAME or GNM")
            name = unquote(self.headers["X-Video-Name"])
            suffix = re.search(r"\.[a-zA-Z0-9]{1,8}$", name)
            run = server.root / uuid4().hex
            run.mkdir()
            video = run / ("source" + (suffix[0] if suffix else ".mp4"))
            keep_source = False
            try:
                with video.open("wb") as stream:
                    while size:
                        chunk = self.rfile.read(min(size, _CHUNK))
                        if not chunk:
                            raise ValueError("The video upload ended early")
                        stream.write(chunk)
                        size -= len(chunk)
                results = _analyze(video, server.config, analysis_config, video_name=name)
                keep_source = results.get("has_report") is True
            finally:
                if not keep_source:
                    video.unlink(missing_ok=True)
        except Exception as error:  # noqa: BLE001 - Report processing failures to the browser.
            status, payload = HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(error)}
        else:
            status, payload = (
                HTTPStatus.OK,
                {"name": name, "run": run.name, "mesh_model": mesh_model, **results},
            )
        finally:
            server.processing.release()
        self._json(status, payload)

    def do_GET(self) -> None:
        """Serve the viewer, diagnostics and source, or a clip and its on-demand mesh."""
        if not self._local_request():
            return
        server = cast(_Server, self.server)
        if self.path == "/":
            page = (_PROJECT_ROOT / "examples" / "mesh_viewer.html").read_bytes()
            defaults = json.dumps(_viewer_defaults(server.analysis)).encode("utf-8")
            body = page.replace(b"__TFK_VIEWER_SERVER__", b"4").replace(
                b"__TFK_VIEWER_DEFAULTS__", defaults
            )
            self._respond(HTTPStatus.OK, "text/html; charset=utf-8", body)
            return
        report = _REPORT.fullmatch(self.path)
        if report is not None:
            run, name = report.groups()
            directory = server.root / run
            target = directory / name
            if (directory / "report.html").is_file() and target.is_file():
                self._file(target, video=name != "report.html")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
            return
        match = _SAMPLE.fullmatch(self.path)
        if match is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        run, sample, name = match.groups()
        directory = server.root / run / "dataset" / "samples" / sample
        clip, target = directory / "clip.mp4", directory / name
        if not clip.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if name != "clip.mp4" and not target.exists():
            if not server.processing.acquire(blocking=False):
                self.send_error(HTTPStatus.CONFLICT, "Another video is being processed")
                return
            try:
                if not target.exists():
                    _render_mesh(clip, target)
            except Exception as error:  # noqa: BLE001 - Keep the clip available on mesh failure.
                self.send_error(HTTPStatus.UNPROCESSABLE_ENTITY, "Mesh unavailable", str(error))
                return
            finally:
                server.processing.release()
        self._file(target, video=name == "clip.mp4")

    def _file(self, path: Path, *, video: bool) -> None:
        content_type = "text/html; charset=utf-8"
        if video:
            mime, _ = guess_type(path.name)
            content_type = (
                mime if mime and mime.startswith("video/") else "application/octet-stream"
            )
        with path.open("rb") as stream:
            size = path.stat().st_size
            start, end = 0, size - 1
            requested = self.headers.get("Range") if video else None
            if requested:
                match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", requested)
                if match and match[1]:
                    start = int(match[1])
                    end = min(end, int(match[2])) if match[2] else end
                elif match and match[2]:
                    start = max(0, size - int(match[2]))
                else:
                    match = None
                if not match or start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(HTTPStatus.PARTIAL_CONTENT if requested else HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(end - start + 1))
            if video:
                self.send_header("Accept-Ranges", "bytes")
            if requested:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if not requested:
                copyfileobj(stream, self.wfile, _CHUNK)
                return
            stream.seek(start)
            while chunk := stream.read(min(end - start + 1, _CHUNK)):
                self.wfile.write(chunk)
                start += len(chunk)


def main() -> None:
    """Open the browser viewer and serve it locally until Ctrl+C removes its temporary files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", type=int, default=0, help="Use a fixed port (default: a free port)"
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="Print the address without opening it"
    )
    parser.add_argument("--config", type=Path, default=_PROJECT_ROOT / "talkingfacekit.toml")
    args = parser.parse_args()
    with (
        TemporaryDirectory(prefix="talkingfacekit-") as work,
        _Server(args.port, Path(work), args.config) as server,
    ):
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        try:
            if not args.no_browser:
                Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
