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

`uv sync` installs the dependencies for analysis, FLAME export, synchronization and rendering.
Use `uv sync --no-default-groups` to install only the core package. Analysis and FLAME parameter
extraction prepare their default model files on first use.

## Quick start

### Export a dataset from Python

Save this as `export_dataset.py` and run it with `uv run python export_dataset.py`. Replace
`interview.mp4` with a local video that has audio.

```python
from talkingfacekit import TalkingFaceSequence

video = TalkingFaceSequence.from_video("interview.mp4")
analysis = video.analyze()
manifest = analysis.export_dataset("dataset/interview")
print(manifest)
```

`analysis.selected_segments` gives you the selected intervals in source seconds. Call
`analysis.save("reports/interview.json")` to save the decisions and evidence, or
`analysis.render_report("reports/interview.html")` to review them against the original video.
Create the report's parent directory first if you only write HTML.

### Customize selection and export

Pass options to the operation they affect. This example keeps segments of at least three seconds,
applies the visual filter and exports pairs with at least 95% FLAME coverage.

```python
analysis = video.analyze(min_duration_seconds=3.0, visual_filter=True)
manifest = analysis.export_dataset(
    "dataset/interview-filtered",
    min_flame_coverage=0.95,
    device="cpu",
)
```

| Operation | Options |
| --- | --- |
| `video.clip(start_seconds, end_seconds)` | Restrict processing to a range on the original video's timeline. |
| `video.analyze(...)` | Set `min_duration_seconds` and `min_face_coverage`. Use `visual_filter=True` to check pose, face size and framing, or `check_sync=True` to check audio–video synchronization. |
| `analysis.export_dataset(...)` | Set `min_flame_coverage`, choose `device`, or opt in to replacing a previous export with `overwrite=True`. Advanced users can pass a custom `extractor` callable. |

Both coverage thresholds are fractions from 0 to 1. In Python, visual and synchronization
checks are opt-in. To reuse detailed settings, pass `config_file="talkingfacekit.toml"` to
either operation. Explicit keyword arguments take precedence. Existing `AnalysisConfig`
calls continue to work.

### Read the exported dataset

| File | Contents |
| --- | --- |
| `manifest.jsonl` | One row per exported pair, with relative paths, source interval and FLAME coverage. `export_dataset()` returns its path. |
| `dataset_info.json` | Effective settings, model provenance and failures that occurred during analysis or export. |
| `samples/<id>/clip.mp4` | The selected video interval with its audio. |
| `samples/<id>/flame.npz` | FLAME parameters per frame, original timestamps and a mask of valid estimates. |

Export checks that the MP4 frames match the NPZ timestamps. Pairs that fail validation or
fall below the requested coverage are recorded in `dataset_info.json`. Use the
[FLAME mesh example](examples/flame_mesh.py) to reconstruct a mesh from an exported NPZ.

### Where models are stored

DeepTalk manages its own weights on first analysis. With the default model paths,
`extraer-flame` and `export_dataset()` reuse verified SMIRK and Face Landmarker files under
`models/` or in the per-user cache. If they are missing, the first extraction downloads them
to the cache. Both workflows accept custom local paths in the TOML preset and resolve models
only when the analysis selected at least one interval. `check_sync=True` uses the same cache
mechanism for SyncNet.

The cache is `~/.cache/talkingfacekit/` on macOS and Linux, or
`%LOCALAPPDATA%\talkingfacekit\` on Windows. If `XDG_CACHE_HOME` is set, its
`talkingfacekit/` subdirectory takes precedence. Set `TALKINGFACEKIT_MODEL_CACHE` to use
a specific directory. Set `TALKINGFACEKIT_OFFLINE=1` to require local or cached copies
of these models, or pass `offline=True` for offline export alone.
`DEEPTALK_ASD_OFFLINE=1` controls DeepTalk's downloads separately.

### Analyze a video from the command line

From the repository root, replace `interview.mp4` with the path to a local video containing
speech. The same command also accepts a folder of videos.

```bash
uv run talkingfacekit analizar interview.mp4 --salida reports/interview
```

Open the diagnostic HTML under `reports/interview/videos/` to review face tracks, speech intervals,
and decisions alongside the video. The same folder contains the JSON evidence. Open
`reports/interview/graficos/index.html` for timing and selection charts. Keep source files at their
original paths for playback. When DeepTalk returns a non-finite score, the analysis keeps the
window and treats that face's score as missing.

The checkout's [configuration file](talkingfacekit.toml) enables the visual filter by default.
Use `--config` to supply a different TOML file. `--salida` takes a new or empty output directory.
For explicit output filenames or a shorter interval, see
`uv run talkingfacekit avanzado analyze-video --help`.

### Analyze and export clips from Python

Save this example as `analyze.py` and run `uv run python analyze.py`.
It prints the source timestamps of each selected segment and writes one MP4 per segment.

```python
from talkingfacekit import TalkingFaceSequence

sequence = TalkingFaceSequence.from_video("interview.mp4")
result = sequence.analyze(visual_filter=True)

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
from talkingfacekit import TalkingFaceCollection

collection = TalkingFaceCollection.from_folder("videos", recursive=True)
batch = collection.analyze(
    visual_filter=True,
    output_dir="reports/batch",
)
manifest = batch.export_dataset("dataset/batch")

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

The checkout installs the pipeline extras by default. For other installations, select the
extras that the workflow needs.

| Feature | Extra | Model files |
| --- | --- | --- |
| Active-speaker analysis and visual filtering | `active-speaker-deeptalk` | Managed by DeepTalk-ASD |
| Audio–video synchronization checks | `synchronization-syncnet` | [SyncNet-v2 checkpoint](https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model), prepared by `check_sync=True` |
| Facial landmarks and MediaPipe meshes | `tracking-mediapipe` | [MediaPipe Face Landmarker](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task) |
| Per-frame FLAME parameter estimation | `tracking-smirk` | [SMIRK checkpoint](https://github.com/georgeretsi/smirk#installation) and MediaPipe Face Landmarker, prepared by `extraer-flame` or `export_dataset()` |
| Metrics charts and interactive meshes | `rendering` | FLAME meshes require the [FLAME2020 generic model](https://flame.is.tue.mpg.de/download.php) and, for SMIRK results, [SMIRK eyelid assets](https://github.com/georgeretsi/smirk/tree/main/assets) |

Use `video.analyze(check_sync=True)` in Python. To supply an explicit checkpoint, set
`analysis.syncnet_model` in the TOML configuration or pass `--syncnet-model` to
`avanzado analyze-video`. The default tolerance is ±80 ms around an expected offset of +80 ms.
Exported clips retain the source audio timing.
[Synchronization benchmark](docs/research/benchmark_final.md).

For standalone landmark extraction, see `uv run talkingfacekit avanzado extract-landmarks --help`.

The selection and FLAME estimation workflows are experimental. Review the selected intervals and
check frame-level estimation coverage before using the outputs for training.

## Existing FLAME tools and explicit model paths

The lower-level single-video example accepts local model assets. Place the SMIRK checkpoint
at `models/smirk/SMIRK_em1.pt` and the Face Landmarker model at `models/face_landmarker.task`,
or pass their paths through `--checkpoint` and `--landmarker`.

```bash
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

For an interval you choose yourself, see the [SMIRK example](examples/smirk_parameters.py).
To render a saved result, run the [FLAME mesh example](examples/flame_mesh.py).

```bash
uv run python examples/flame_mesh.py parameters.npz --output reports/flame.html
```

On the first render, the script downloads missing FLAME2020 and SMIRK eyelid files into the model
cache and verifies their hashes. If FLAME2020 is missing, use an interactive terminal such as
PowerShell on Windows and sign in with an account that has accepted the [FLAME model license](https://flame.is.tue.mpg.de/modellicense.html).
The script keeps the verified model in the cache and asks for credentials only when it needs to
download FLAME2020. Use `--model` or `--smirk-eyelids` to supply existing files.

### Review clips and meshes in a local browser

1. Run `uv run python visualizador.py` from the repository root. It opens the viewer in the
   browser. For a terminal-only start, pass `--no-browser` and open the printed address.
2. Set the selection controls and drop videos or a folder onto the page. The duration starts at
   0.5 seconds and applies both before and after visual filtering. The controls also allow
   changing the raw speaker-score threshold, maximum pause, maximum face gap, and visual limits.
   The maximum pause starts at 0 seconds. Face coverage uses the preset.
   Hover over a control or focus it with the keyboard to see its description.
   Blank fields use the preset. Use `--config path.toml` to select the preset. Changes in the
   viewer apply to the submitted batch and are never written back to the TOML file.
   The viewer scores active speakers in 0.25-second windows. Pauses longer than the configured
   limit split clips. A candidate shorter than one second is discarded when all
   one-second windows covering it score the same face as inactive.
3. Open **Ver diagnóstico completo** to review the source video with face boxes, the timeline,
   and the evidence behind each decision. Download each MP4 or open its synchronized 3D mesh.
   Choose FLAME or GNM Head before submitting the batch. The mesh is generated on first view.
   GNM requires the local assets listed in the [GNM example notes](docs/research/flame_integration.md#extensión-gnm-head-v30-28-de-noviembre-de-2026).
   If FLAME2020 needs an initial sign-in, complete it in the terminal running the viewer.

The viewer runs on `127.0.0.1` and picks a free port by default. Pass `--port` to request a
specific port. Outputs are temporary, so download the clips you want to keep
before stopping the example with Ctrl+C. The standalone `flame_mesh.py ... --with-video`
comparison uses the same layout and its video must remain at the referenced path.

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
