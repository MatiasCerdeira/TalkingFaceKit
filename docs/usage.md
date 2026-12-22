# Usage guide

See the [README](../README.md) for installation and a minimal Python example. The repository
supports Python 3.11 and 3.12 and defaults to 3.11. Run examples from the repository root.

## Analyze and export

```python
from talkingfacekit import TalkingFaceSequence

video = TalkingFaceSequence.from_video("interview.mp4")
analysis = video.analyze(min_duration_seconds=3.0, visual_filter=True, check_sync=True)
analysis.save("reports/interview.json")
analysis.render_report("reports/interview.html")
manifest = analysis.export_dataset("dataset/interview", export_wav=True)
```

`analysis.selected_segments` contains the selected intervals in source seconds. Visual and
synchronization checks are opt-in. The HTML report references the original video, so keep it at its
original path.

Use `min_face_coverage` and `min_flame_coverage` to set minimum fractions of valid observations
and facial estimates (between 0 and 1). `analysis.export_dataset()` accepts `overwrite=True` to
replace an existing dataset. Pass `config_file="talkingfacekit.toml"` to analysis or export to
load settings; explicit keyword arguments take precedence.

## In-memory processing

The [training pipeline example](../README.md#integrate-with-a-training-pipeline) provides audio
chunks (`DecodedAudioChunk`) and a facial parameter result (`FlameResult`) for each selected
interval, without writing a dataset to disk. The encoder is loaded once and reused across segments.

- `audio[i].samples`: float32 NumPy audio array, shaped `(samples, channels)`.
- `audio[i].sample_rate_hz` and `audio[i].start_timestamp_seconds`: original audio timing.
- `face.shape`, `face.expression`, `face.global_pose`, `face.jaw_pose`: per-frame parameter arrays.
- `face.timestamps_seconds`: source video presentation timestamps for the parameter rows.
- `face.estimated`: boolean validity mask. Missing parameter rows contain NaN.

Use the source timestamps to align audio and facial parameters in your training pipeline.
Audio chunks retain their original sample rate and timing; account for any gaps or overlaps
when assembling a continuous waveform, and resample if your model requires a different rate.
The list in the example materializes audio for just one segment; you can also iterate over
chunks lazily. Do not feed missing parameter values to a model without handling the mask.

To access the original RGB frames for the same selected interval, use `stream_video_frames`:

```python
from talkingfacekit.io.video import stream_video_frames

for frame in stream_video_frames(
    clip.source.path,
    start_seconds=clip.start_seconds,
    end_seconds=clip.end_seconds,
):
    print(frame.rgb.shape, frame.timestamp_seconds)
```

Frames are decoded lazily as uint8 RGB arrays with their source indices and timestamps.
Review multi-face footage: SMIRK estimates one face per frame and does not enforce the
active-speaker track identity.

## Process a folder

```python
from talkingfacekit import TalkingFaceCollection

videos = TalkingFaceCollection.from_folder("videos", recursive=True)
analysis = videos.analyze(visual_filter=True)
analysis.export_dataset("dataset/batch", export_wav=True)
```

Videos are processed sequentially. See the [folder example](../examples/preprocess_folder.py) for
progress reporting and per-video reports.

## Select the outputs

```python
analysis.export_dataset(
    "dataset/custom",
    export_clip=True,
    export_wav=True,
    parameters=("flame", "gnm"),
    meshes=("flame", "gnm"),
)
```

`parameters` and `meshes` each accept `("flame",)`, `("gnm",)`, `("flame", "gnm")`, or `()`
to omit that output. By default, export writes an MP4 and FLAME parameters, with no separate WAV
or meshes. Each facial archive contains source timestamps and a validity mask; meshes additionally
contain frame-aligned vertices and shared triangles. See the [asset guide](research/flame_integration.md)
for the additional files required by mesh and GNM export.

## Models and GPU

DeepTalk, SMIRK, MediaPipe Face Landmarker, and SyncNet obtain their weights when first used.
Set `DEEPTALK_ASD_CACHE_DIR` and `TALKINGFACEKIT_MODEL_CACHE` to choose their cache directories.
Set `DEEPTALK_ASD_OFFLINE=1` and `TALKINGFACEKIT_OFFLINE=1` to use only local or cached files.

The internal distribution includes the FLAME2020 and GNM models. SMIRK-based meshes also require
`l_eyelid.npy` and `r_eyelid.npy` under `models/smirk/`. GNM fitting additionally requires
`landmark_embedding.npy` in that directory. See the [model asset guide](research/flame_integration.md)
and [third-party notices](../THIRD_PARTY_NOTICES.md).

SMIRK runs on CPU by default. For GPU inference, use a separate environment with matching PyTorch
2.14 and TorchVision 0.29 builds for your hardware. See the [PyTorch installation guide](https://pytorch.org/get-started/locally/)
or the [AMD ROCm installation guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html).

Check your GPU environment:

```sh
python -c "import torch; print(torch.cuda.is_available())"
```

If the result is `True`, call `analysis.export_dataset("dataset_gpu", device="cuda")` using that
environment's Python. PyTorch uses `cuda` for both CUDA and ROCm. On macOS, use `device="mps"`
when `torch.backends.mps.is_available()` returns `True`. This accelerates SMIRK inference; MediaPipe
preprocessing, geometry reconstruction and media export remain on CPU.

## Command line

```sh
uv run --locked talkingfacekit analizar data/interview.mp4 --salida reports/review
```

| Command | Purpose |
| --- | --- |
| `analizar` | Analyze a video or directory and write JSON and diagnostic HTML. |
| `medir` | Measure processing time on a video or directory. |
| `evaluar` | Compare selections with human annotations. |
| `graficar` | Generate charts and tables from saved results. |

Run `uv run --locked talkingfacekit --help` for the command reference and
`uv run --locked talkingfacekit avanzado --help` for lower-level tools.
