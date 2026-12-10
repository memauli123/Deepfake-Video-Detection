# Deepfake Video Detection

Student project: **Continual Spatial-Frequency-Temporal Learning for Generalizable Deepfake Video Detection**.

The project explores a detector that combines spatial, frequency, and temporal evidence to classify real and manipulated media. On `integration/pilot-dataset`, shared crop loading, a spatial ResNet-18 baseline, frequency FFT/CNN, mask-aware temporal BiLSTM, a trainable fused classifier, and upload-time inference are implemented. Full dataset training and evaluation have not yet been run; explainability remains unfinished.

## Project status

Development is phased. Spatial-only and fused training commands are provided, and both use the shared manifest and crop cache. See [the shared dataset guide](docs/shared_pilot_dataset.md), [roadmap](docs/roadmap.md), and [spatial training guide](docs/spatial_training.md).

## Create a 2,000-video pilot manifest

The pilot generator reads the existing source-aware FF-C23 CSV and writes a separate manifest plus a JSON summary. It preserves the input manifest's split assignment when every source group is assigned to exactly one recognized split. If the existing split is invalid or has source-group leakage, it creates new deterministic group-level splits. It samples videos within groups, aims for the requested REAL/FAKE targets, and distributes fake videos as evenly as possible among the manipulation categories. Source groups are never divided across splits. Counts can fall short of targets when the source-group or category availability makes an exact target infeasible.

In a Kaggle notebook, first clone the repository into `/kaggle/working/Deepfake-Video-Detection` and attach the manifest dataset under `/kaggle/input`. Then run:

```bash
%cd /kaggle/working/Deepfake-Video-Detection
!python scripts/create_pilot_manifest.py \
  --input-manifest "$(find /kaggle/input -type f -name ff_c23_manifest.csv -print -quit)" \
  --output-manifest /kaggle/working/ff_c23_pilot_manifest.csv \
  --target-real 1000 --target-fake 1000 --seed 42 \
  --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15
```

The command leaves the original manifest untouched. It writes `ff_c23_pilot_manifest.csv` and `ff_c23_pilot_manifest_summary.json` in `/kaggle/working`. The pilot CSV keeps the input columns and adds a stable `video_id`, with selected rows and group-safe split values. The JSON and console summary include selected total and class counts, class counts per split, manipulation-category counts, unique source groups, source groups crossing splits, duplicate paths, missing required values, seed, and whether the original split was preserved. Download both output files from the Kaggle notebook's output panel if needed.

To build the single shared face-crop cache for all three model branches, persist and reuse it across Kaggle notebooks, and load its RGB/spatial frame views, follow the [shared pilot dataset guide](docs/shared_pilot_dataset.md). The guide documents the spatial ResNet-18, frequency FFT/CNN, and temporal LSTM interfaces and their current implementation status.

## Setup

Use Python 3.10 or newer in a virtual environment. Install PyTorch and torchvision using the command appropriate for your operating system and compute device from the official PyTorch installation selector, then install the remaining project dependencies:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip install "retina-face[pytorch]"
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` instead. Install the project with `python -m pip install -e .`, then install RetinaFace with its PyTorch backend. Videos, crops, local-path manifests, and checkpoints are excluded from Git; keep them in Kaggle or ignored local folders.

## Repository layout

```text
configs/                  Experiment configuration (to be added with Phase 1)
data/                     Dataset setup notes; actual data is not tracked
docs/                     Roadmap and requirement mapping
notebooks/                Exploratory notebooks
src/deepfake_detection/   Application and model package
tests/                    Automated checks added with implementation
```

## Collaboration

Use a descriptive feature branch for each task, keep `main` stable, and open a pull request for substantial changes. Read [CONTRIBUTING.md](CONTRIBUTING.md) before starting work. Coordinate changes to data labels, splits, and model input/output interfaces before parallel implementation.

## Requirements source

The project presentation is the primary requirements source. Planned behavior is not implemented functionality: check the roadmap and future evaluation results before making claims about model performance or generalization.
