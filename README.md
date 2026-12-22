# TalkingFaceKit

TalkingFaceKit is a Python library for finding intervals in video where a visible person is speaking.
Use it to build talking-face datasets with video, audio, and facial parameters aligned to the
source timeline. Each analysis records the evidence behind its selections for review.

## Installation

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Replace `REPOSITORY_URL` with the clone URL provided for the internal distribution. The checkout
defaults to Python 3.11. The package supports Python 3.11 and 3.12.

```sh
git clone "REPOSITORY_URL" TalkingFaceKit
cd TalkingFaceKit
uv sync --locked
```

## Quick start

Place a video with audio at `data/interview.mp4` and run the
[Python example](examples/quickstart.py) from the repository root.

```sh
uv run --locked python examples/quickstart.py data/interview.mp4
```

For a reproducible example, download `Piers_Sellers_JSC_2016_interview.mp4` as
`data/interview.mp4` and run the command below. Expect one six-second sample with 180 facial
estimates. [NASA source video](https://science.nasa.gov/svs/piers-sellers-media-resources/)

```sh
uv run --locked python examples/quickstart.py data/interview.mp4 --start 7 --end 13
```

The example writes `reports/quickstart/analysis.json` and a dataset with MP4, WAV, and FLAME
parameters. Open `reports/quickstart/dataset/manifest.jsonl` for the exported sample paths.
Choose a new directory with `--output` for each run. For a directory of videos, see the
[folder example](examples/preprocess_folder.py).

## Analysis and export options

| Operation | Options |
| --- | --- |
| `video.analyze(...)` | Set `min_duration_seconds` and `min_face_coverage`. Enable pose and framing checks with `visual_filter=True` and audio–video verification with `check_sync=True`. |
| `analysis.export_dataset(...)` | Set `min_flame_coverage`, choose `device`, and select the output files. Use `overwrite=True` to replace an existing dataset. |

Pass `config_file` to either method to load settings from [a TOML file](talkingfacekit.toml).
Explicit keyword arguments take precedence. Coverage values range from 0 to 1.

| Output | Contents |
| --- | --- |
| `manifest.jsonl` | One row per exported sample, with relative file paths, the source interval, and estimation coverage. |
| `dataset_info.json` | Effective settings, model provenance, and any export failures. |
| `clip.mp4` | Selected video and audio. Set `export_clip=False` to omit it. |
| `audio.wav` | Source audio as float32 PCM. Enable with `export_wav=True`. |
| `flame.npz`, `gnm.npz` | Per-frame facial parameters, source timestamps, and a validity mask. Choose with `parameters`. FLAME is the default. |
| `mesh.npz`, `gnm_mesh.npz` | Frame-aligned vertices and shared triangles. Choose with `meshes`. |

The `parameters` and `meshes` options each accept `("flame",)`, `("gnm",)`, `("flame", "gnm")`,
or `()` to omit that output. Review the selected intervals and frame coverage before using exports
for training.

## Models and GPU

DeepTalk, SMIRK, MediaPipe Face Landmarker, and SyncNet obtain their weights when first used.
Set `DEEPTALK_ASD_CACHE_DIR` and `TALKINGFACEKIT_MODEL_CACHE` to choose their cache directories.
Set `DEEPTALK_ASD_OFFLINE=1` and `TALKINGFACEKIT_OFFLINE=1` to use only local or cached files.

The internal distribution includes the FLAME2020 and GNM models. SMIRK-based meshes also require
`l_eyelid.npy` and `r_eyelid.npy` under `models/smirk/`. GNM fitting additionally requires
`landmark_embedding.npy` in that directory. See the [model asset guide](docs/research/flame_integration.md)
and [third-party notices](THIRD_PARTY_NOTICES.md).

SMIRK runs on CPU by default. For GPU inference, use a separate environment with matching PyTorch
2.14 and TorchVision 0.29 builds for your hardware. [PyTorch installation](https://pytorch.org/get-started/locally/)
and [AMD ROCm installation](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html).

Run this check in the GPU environment:

```sh
python -c "import torch; print(torch.cuda.is_available())"
```

If it prints `True`, pass `device="cuda"` to `export_dataset()` and run the script with that
environment's Python. PyTorch uses `cuda` for both NVIDIA CUDA and AMD ROCm. This option accelerates
SMIRK inference. MediaPipe preprocessing, geometry reconstruction, and media export run on CPU.
On macOS, use `device="mps"` when `torch.backends.mps.is_available()` returns `True`.

<a name="medir-tiempos-para-el-informe"></a>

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

## Documentation

- [Runnable examples](examples/) and [Python API](src/talkingfacekit/__init__.py)
- [Architecture and data contracts](docs/architecture.md)
- [Performance measurement](docs/performance.md) and [benchmark results](docs/research/benchmark_final.md)
