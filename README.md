# TalkingFaceKit

TalkingFaceKit is a Python library for building audio–video talking-face datasets. It detects
intervals where a visible person is speaking and exports clips, audio, and facial parameters
aligned to the original video timeline.

## Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open the TalkingFaceKit
repository folder. Python 3.11 is the default.

```sh
uv sync --locked
```

The inference models are prepared on first use. An internet connection may be needed.

## Quick start

Create a file called `example.py` in the repository root, and replace `interview.mp4` with your
own video.

```python
from talkingfacekit import TalkingFaceSequence

video = TalkingFaceSequence.from_video("interview.mp4")
analysis = video.analyze()
analysis.export_dataset("dataset", export_wav=True)
```

Run it:

```sh
uv run --locked python example.py
```

The `dataset/` folder contains a manifest and one subfolder per exported segment:

- `clip.mp4` — the selected video with audio.
- `audio.wav` — the audio as a separate file.
- `flame.npz` — facial parameters for each frame, source timestamps and a validity mask.

`manifest.jsonl` lists the samples; `dataset_info.json` records any export failures.
Use a new output directory for each run. Review the exported samples before training.

## Integrate with a training pipeline

You can also work directly with the selected source intervals, audio samples, and facial
parameters in memory. No dataset export or temporary video files are required.

```python
from talkingfacekit import TalkingFaceSequence
from talkingfacekit.integrations.model_assets import FACE_LANDMARKER, SMIRK, require_model
from talkingfacekit.integrations.smirk import SmirkEncoder
from talkingfacekit.io.audio import stream_audio_chunks

analysis = TalkingFaceSequence.from_video("interview.mp4").analyze()
encoder = SmirkEncoder(require_model(SMIRK))
landmarker = require_model(FACE_LANDMARKER)

for segment in analysis.selected_segments:
    clip = segment.to_sequence()
    face = encoder.extract(clip, landmarker_model=landmarker)
    audio = list(stream_audio_chunks(
        clip.source.path,
        start_seconds=clip.start_seconds,
        end_seconds=clip.end_seconds,
    ))

    # Feed audio and face into your own training pipeline.
    print(face.expression.shape, face.estimated_count)
```

`audio` contains timestamped NumPy sample buffers, and `face` contains frame-aligned NumPy
arrays for shape, expression, head pose and jaw pose. Both retain the original source timestamps.
Use `face.estimated` to mask missing facial estimates. See [in-memory processing](docs/usage.md#in-memory-processing)
for details on audio timing and accessing RGB frames.

## Customize your workflow

```python
video = video.clip(7, 13)  # Optional: restrict the source interval in seconds.
analysis = video.analyze(visual_filter=True, check_sync=True)
analysis.save("reports/analysis.json")
analysis.export_dataset("dataset_filtered", min_flame_coverage=0.95, export_wav=True)
```

For more examples, including folder processing, optional outputs (GNM and meshes), GPU setup,
and model files, see the [usage guide](docs/usage.md).

## Reproduce the example

Download the [Piers Sellers NASA interview](https://science.nasa.gov/svs/piers-sellers-media-resources/)
as `data/interview.mp4`, then run the provided example:

```sh
uv run --locked python examples/quickstart.py data/interview.mp4 --start 7 --end 13
```

This uses the six-second interval from the reference video and writes to `reports/quickstart/`.
Use `--output` for subsequent runs.

## Further documentation

- [Usage and GPU setup](docs/usage.md)
- [Runnable examples](examples/) and [Python API](src/talkingfacekit/__init__.py)
- [Architecture](docs/architecture.md)
- [Performance measurement](docs/performance.md) and [benchmark results](docs/research/benchmark_final.md)
