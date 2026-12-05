# TalkingFaceKit

TalkingFaceKit is a Python library for finding and exporting intervals where a visible face appears
to produce the audible speech. Use it to screen local videos for talking-face datasets, inspect
the evidence behind each selection, and export clips with optional facial animation parameters.

- **Find segments.** Detect speech, track visible faces, and identify candidate intervals. Add
  checks for head pose, face size, framing, or audio–video synchronization as needed.
- **Review decisions.** Save analysis evidence and reason codes as JSON, or inspect them alongside
  the original video in an interactive HTML report.
- **Export data.** Write selected clips as MP4 and optionally pair each clip with per-frame FLAME
  parameters and source metadata.

## Installation

Install from source with Git and uv. The core package supports Python 3.11 and 3.12.
The examples use Python 3.11, the repository default.
[Install uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/MatiasCerdeira/TalkingFaceKit.git
cd TalkingFaceKit
uv sync
```

This installs the core tools for reading video metadata, streaming video frames and audio chunks,
and exporting MP4 clips. Install extras when you need model inference or mesh rendering.

## Quick start

### Analyze a video from the command line

From the repository root, replace `interview.mp4` with the path to a local video containing
speech. The same command also accepts a folder of videos.

```bash
uv sync --extra active-speaker-deeptalk --extra rendering
uv run talkingfacekit analizar interview.mp4 --salida reports/interview
```

The experimental DeepTalk-ASD backend downloads missing model files on first use. Once the models
are cached, set `DEEPTALK_ASD_OFFLINE=1` to disable model downloads. To prepare the cache ahead of
time, run `uv run python -m deeptalk_asd download-models` after installing the extra.

Open the diagnostic HTML under `reports/interview/videos/` to review face tracks, speech intervals,
and decisions alongside the video. The same folder contains the JSON evidence. Open
`reports/interview/graficos/index.html` for timing and selection charts. Keep source files at their
original paths for playback.

The checkout's [configuration file](talkingfacekit.toml) enables the visual filter by default.
Use `--config` to supply a different TOML file. `--salida` takes a new or empty output directory.
For explicit output filenames or a shorter interval, see
`uv run talkingfacekit avanzado analyze-video --help`.

### Analyze and export clips from Python

With the same extra installed, save this example as `analyze.py` and run `uv run python analyze.py`.
It prints the source timestamps of each selected segment and writes one MP4 per segment.

```python
from talkingfacekit import AnalysisConfig, TalkingFaceSequence, VisualPolicy

sequence = TalkingFaceSequence.from_video("interview.mp4")
result = sequence.analyze(AnalysisConfig(visual_policy=VisualPolicy()))

for index, segment in enumerate(result.selected_segments, start=1):
    print(segment.start_seconds, segment.end_seconds, segment.reason_codes)
    segment.to_sequence().export_clip(f"clips/segment_{index:03d}.mp4")
```

Analysis intervals are half-open `[start, end)` in seconds on the original video's timeline.
Exported MP4s use clip-relative timestamps. An empty `selected_segments` means that no interval
met every enabled criterion. Use `result.segments` to inspect decisions on assessed runs and
`result.active_speaker.preliminary_segments` to inspect earlier speech and face decisions.

## Analyze a folder

```python
from talkingfacekit import AnalysisConfig, TalkingFaceCollection, VisualPolicy

collection = TalkingFaceCollection.from_folder("videos", recursive=True)
batch = collection.analyze(
    AnalysisConfig(visual_policy=VisualPolicy()),
    output_dir="reports/batch",
)

for failure in batch.failures:
    print(failure.path, failure.message)
```

Videos are processed sequentially. Each successful analysis is saved as JSON, and
`collection.json` records progress and per-video failures. Use `batch.selected_segments` to
access the selected intervals across videos.
[Folder example with progress and HTML reports](examples/preprocess_folder.py).

<a name="medir-tiempos-para-el-informe"></a>

## Measure and evaluate results

These commands use the same configuration and extras as the quick start.

| Command | What it does |
| --- | --- |
| `uv run talkingfacekit medir videos` | Measure processing time on samples from a video or folder. The defaults are up to 60 seconds per video and three passes. |
| `uv run talkingfacekit evaluar videos` | Compare selected intervals with human annotations. Pass `--anotaciones` to select a manifest, JSON label file, or label directory. |
| `uv run talkingfacekit graficar reports/interview` | Generate HTML charts and CSV and JSON summaries from saved results. Pass multiple paths to compare runs without running inference again. |

See the [measurement guide](docs/performance.md) and the [benchmark guide](benchmark/README.md).

## Optional features

Install an extra with `uv sync --extra NAME`. Repeat `--extra` in the same command to combine
features.

| Feature | Extra | Model files |
| --- | --- | --- |
| Active-speaker analysis and visual filtering | `active-speaker-deeptalk` | Managed by DeepTalk-ASD |
| Audio–video synchronization checks | `synchronization-syncnet` | [SyncNet-v2 checkpoint](https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model) |
| Facial landmarks and MediaPipe meshes | `tracking-mediapipe` | [MediaPipe Face Landmarker](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task) |
| Per-frame FLAME parameter estimation | `tracking-smirk` | [SMIRK checkpoint](https://github.com/georgeretsi/smirk#installation) and MediaPipe Face Landmarker |
| Metrics charts and interactive meshes | `rendering` | FLAME meshes require the [FLAME2020 generic model](https://flame.is.tue.mpg.de/download.php) and, for SMIRK results, [SMIRK eyelid assets](https://github.com/georgeretsi/smirk/tree/main/assets) |

To enable synchronization checks alongside active-speaker analysis, install both extras and pass
`--syncnet-model models/syncnet_v2.model` to `analyze-video`, or set
`AnalysisConfig(syncnet_model=Path("models/syncnet_v2.model"))` in Python with `Path` from
`pathlib`. For `analizar`, set `analysis.syncnet_model` in the TOML configuration and keep the
`rendering` extra installed. The default tolerance is ±80 ms around an expected offset of +80 ms.
This affects selection only. Exported clips retain the source audio timing.
[Synchronization benchmark](docs/research/benchmark_final.md).

For standalone landmark extraction, see `uv run talkingfacekit avanzado extract-landmarks --help`.

The selection and FLAME estimation workflows are experimental. Review the selected intervals and
check frame-level estimation coverage before using the outputs for training.

## Export clips with FLAME parameters

Install both extras and place the SMIRK checkpoint at `models/smirk/SMIRK_em1.pt` and the Face
Landmarker model at `models/face_landmarker.task`. The example accepts custom paths through
`--checkpoint` and `--landmarker`.

```bash
uv sync --extra active-speaker-deeptalk --extra tracking-smirk
uv run python examples/build_dataset.py interview.mp4 dataset/interview
```

Each exported segment has a directory with three files.

| File | Contents |
| --- | --- |
| `clip.mp4` | Video and available audio for the selected interval |
| `flame.npz` | Per-frame parameters, original frame indices and timestamps, and a mask marking frames with estimates |
| `segment.json` | Source interval, face ID, selection reasons, and the timestamp offset that maps clip time to source time |

Use `talkingfacekit.dataset.build_dataset` for a collection-wide export with a `dataset.json`
index. To produce parameter archives and coverage charts from saved analysis, install
`tracking-smirk` and `rendering` together and run
`uv run talkingfacekit extraer-flame reports/interview`. This creates one NPZ per interval and a
`flame.json` summary. SMIRK estimates one face per frame, so review identity in multi-face footage.

For an interval you choose yourself or to render a saved result, see the
[SMIRK example](examples/smirk_parameters.py) and the [FLAME mesh example](examples/flame_mesh.py).
To fit GNM Head v3.0 to the reconstructed FLAME landmarks, see the experimental
[GNM example](examples/gnm_mesh.py) and its
[model asset requirements](docs/research/flame_integration.md#extensión-gnm-head-v30-28-de-noviembre-de-2026).

## Documentation

- **Command-line reference.** Run `uv run talkingfacekit --help` for everyday workflows and
  `uv run talkingfacekit avanzado --help` for lower-level commands.
- **Python API.** See the [runnable examples](examples/) and the docstrings for
  [sequences](src/talkingfacekit/sequence.py), [analysis results](src/talkingfacekit/analysis.py),
  and [dataset exports](src/talkingfacekit/dataset.py).
- **Technical details.** Read about processing stages, timestamps, and data contracts.
  [Architecture](docs/architecture.md).
- **Third-party assets.** Model providers set the terms for their respective assets.
  [Third-party notices](THIRD_PARTY_NOTICES.md).
