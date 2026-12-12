# DeepGuard AI — Deepfake Video Detection

DeepGuard AI is a student research prototype that classifies a video as REAL or FAKE using spatial, frequency and temporal evidence. It provides a Streamlit dashboard for a trained spatial-frequency-temporal (SFT) fusion checkpoint.

## Phase 1 status

- The shared FF-C23 pilot contains 2,000 videos: 1,000 REAL and 1,000 FAKE, split by source group into train, validation and test sets (1,400 / 300 / 300 before crop failures).
- One RetinaFace five-landmark preprocessing pipeline creates ordered, aligned 224 × 224 RGB crops for all branches.
- Spatial model: ResNet-18, 512 frame features, ImageNet-normalized RGB.
- Frequency model: RGB FFT/CNN, 128 frame features from the same crop before ImageNet normalization.
- Temporal model: two-layer bidirectional LSTM over the concatenated 640 frame features, with packed-sequence lengths and right-padding masks.
- The saved SFT checkpoint was trained for eight epochs and selects the best validation-loss epoch (epoch 8). Spatial-only and fusion model checkpoints are external artifacts; they are not in Git.
- Streamlit uploads are passed through RetinaFace alignment and the trained SFT model. Explainability and continual learning pages remain placeholders for later project phases.

## Reported pilot evaluation

The metrics below are documented from the team's Kaggle evaluation. The checkpoint, per-video predictions, and metrics JSON are not included in this Git checkout, so a reviewer cannot recompute them from the repository alone.

At the currently used 0.50 threshold, the held-out pilot test results for the SFT checkpoint are:

| Metric | Result |
|---|---:|
| Accuracy | 63.33% |
| Precision | 60.31% |
| Recall | 78.00% |
| F1-score | 68.02% |
| ROC-AUC | 0.68436 |

Confusion matrix (rows: actual REAL/FAKE; columns: predicted REAL/FAKE): `[[73, 77], [33, 117]]`. This model has a high false-positive count on real videos. Threshold selection using validation-only predictions is still pending. Present this as a research prototype, not a production-ready detector.

The spatial-only baseline results are accuracy 63.67%, precision 65.19%, recall 58.67%, F1-score 61.75% and ROC-AUC 0.6815. The current comparison does not establish that fusion is better overall.

## Windows setup (PowerShell)

Use Python 3.10 or newer. If you need a particular CUDA-enabled PyTorch build, first install the matching `torch` and `torchvision` commands from the official [PyTorch installation selector](https://pytorch.org/get-started/locally/). For CPU-only inference, use:

```powershell
git clone --branch integration/deepguard-fusion https://github.com/memauli123/Deepfake-Video-Detection.git
Set-Location Deepfake-Video-Detection
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[retinaface]"
```

If PowerShell blocks virtual-environment activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that PowerShell window, then activate again.

## Configure the trained checkpoint

Checkpoints are large and are intentionally not committed. Share `spatiotemporal_fusion_best.pt` separately through the team's agreed shared drive. Copy it to a local location, then:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set the template value to the local path, for example:

```text
DEEPFAKE_CHECKPOINT=C:/path/to/spatiotemporal_fusion_best.pt
```

Alternatively, set it only for the current PowerShell window:

```powershell
$env:DEEPFAKE_CHECKPOINT = "C:\path\to\spatiotemporal_fusion_best.pt"
```

The Video Detection page also has a checkpoint path field. It must point to the trained fusion checkpoint. A missing or incompatible checkpoint is reported as an error; the app does not substitute random/untrained weights. Only load a trusted project checkpoint because PyTorch checkpoint files can contain executable metadata.

## Run the dashboard

```powershell
streamlit run app.py
```

Open the local address printed by Streamlit. Choose **Video Detection**, confirm the checkpoint path, upload an MP4/MOV/AVI video, and select **Analyze video**. The app samples 10 uniformly spaced frames, uses RetinaFace at the configured confidence, aligns faces using the same five-point transform as training, displays successful face crops, and shows the video-level FAKE score and threshold decision. If no face is detected in the sampled frames or a video cannot be decoded, the app reports that instead of guessing. Inference uses CUDA when available and CPU otherwise.

Training used a 0.90 RetinaFace threshold, 10 frames, JPEG quality 95 crops, RGB ordering, 224 × 224 resize, ImageNet normalization for the spatial view, unnormalized [0,1] RGB for the FFT view, ordered valid frames and a 0.50 decision threshold. Keep the UI face threshold at 0.90 for the closest preprocessing match. The score is a model output and is not calibrated as a real-world probability.

## Shared dataset and training

The original videos, pilot manifest, generated crop cache and model weights are not stored in Git. To create the pilot manifest and generate or persist the shared face crops in Kaggle, follow [the shared pilot dataset guide](docs/shared_pilot_dataset.md). The same `video_manifest.csv`, `crop_index.csv`, source groups and splits must be used for all branches.

Training commands and architecture details are documented in [spatial training](docs/spatial_training.md) and [shared pilot data](docs/shared_pilot_dataset.md). Do not retrain merely to run the dashboard.

## Directory overview

```text
app.py                               DeepGuard Streamlit dashboard
src/deepfake_detection/inference.py  Checkpoint loading and upload inference
src/deepfake_detection/data/         Manifest, shared crops, alignment pipeline
src/deepfake_detection/models/       Spatial, frequency, temporal, fusion models
src/deepfake_detection/train_*.py    Spatial and SFT training scripts
scripts/                             Manifest, metadata packaging, and pilot tooling
docs/                                Dataset and experiment guides
tests/                               Synthetic and model interface tests
```

## Commands for contributors

Run these from the repository root after activating the virtual environment:

    python scripts/package_csvs.py --help
    python scripts/build_manifest.py --help
    python scripts/create_pilot_manifest.py --help
    python -m deepfake_detection.train_spatial --help
    python -m deepfake_detection.train_fusion --help

The first three commands prepare/validate metadata; training commands require the shared crop cache and manifest described in the data guide. For dashboard inference, every teammate needs the same trusted fusion checkpoint shared separately and must set DEEPFAKE_CHECKPOINT in a local, ignored .env file. Do not commit the checkpoint, .env, dataset, or generated crops.

## Checks

Install test dependencies and run the suite from the repository root:

```powershell
python -m pip install -e ".[retinaface,test]"
python -m pytest -q
```

These tests use small synthetic frames and do not download the dataset or start training. A full dashboard smoke test with the actual checkpoint still requires a real sample video with a detectable face and RetinaFace runtime dependencies installed.

## Known limitations

- Held-out test accuracy is 63.33%, with 77 false positives among 150 real pilot videos at threshold 0.50.
- Validation-only threshold selection has not been completed; keep the test set untouched for any threshold choice.
- The checkpoint and dataset must be shared separately, and this repository does not contain either.
- RetinaFace downloads/loads its detector weights on first use and may require a working internet connection during initial setup.
- A short video with no detected face in the 10 sampled frames cannot be classified by the current upload path.
- Explainability, continual learning, and generalization experiments are not implemented by this dashboard integration.
