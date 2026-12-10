# Shared 2,000-video pilot dataset

The pilot is a single video-level manifest and one aligned face-crop cache for all project branches. Spatial and frequency experiments must read the same saved crops. Temporal experiments must use the same video IDs, labels, source groups, split assignments, and frame order. No branch should sample videos or assign its own train/validation/test splits.

## Inspected branch interfaces

- **Spatial (`feature/spatial-branch`):** `SpatialCNN` accepts ImageNet-normalized `(B, 3, 224, 224)` frames. `extract_features` returns 512 features per frame. `FaceCropVideoDataset` already reads the crop index and normalizes crops; it has been updated to resolve portable relative crop paths and order crops by `frame_index`.
- **Frequency:** `FrequencyFaceCropDataset` wraps the common loader and derives FFT spectra from its unnormalized RGB `[0,1]` tensors. `FrequencyCNN` maps each frame spectrum to 128 features.
- **Temporal:** `TemporalLSTM` consumes `(B,T,640)` fused features. It accepts per-video lengths or a boolean padding mask (`True` means padding), preserves right-padded sequences and returns zero sequence outputs at padded positions plus a valid final video vector.

The shared crop dataset in this branch supplies the inputs and frame metadata for those interfaces. It does not claim to integrate or train the frequency or temporal models.

## Directory layout

After running face preparation, save this folder as the reusable dataset artifact:

```text
shared_pilot_dataset/
├── video_manifest.csv       # one row/video: video_id, video_path, label,
│                            # manipulation, source_id, split, source metadata
├── crop_index.csv           # one row/sampled frame: video_id, source frame
│                            # index/time, relative crop path, status, detector
├── dataset_metadata.json    # schema, source-manifest hash, crop contract,
│                            # processing counts, branch input notes
└── crops/
    └── <video_id>/
        ├── 00000000.jpg
        └── ...               # successful frames, named by original frame index
```

`video_id` is a deterministic SHA-256 prefix derived from `video_path`. `video_manifest.csv` is the authoritative video-level label and split table. `crop_index.csv` links every successful crop (and failed detection/unreadable status) back to that exact video row and source frame. Crop paths are relative to the shared dataset folder so they remain valid after moving or attaching the artifact in another Kaggle notebook.

The crops are stored once as aligned RGB JPEGs (quality 95), decoded as uint8 and left unnormalized on disk. The shared loader creates two views from the same decoded pixels: `rgb_frames` in `[0, 1]` for FFT processing, and `spatial_frames` normalized with ImageNet mean and standard deviation. No second detector or face-crop pass is needed for the frequency branch.

## Create and persist the cache in Kaggle

First generate `/kaggle/working/ff_c23_pilot_manifest.csv` using the command in the repository README. Attach the FF-C23 dataset to the notebook, then run:

```bash
%cd /kaggle/working/Deepfake-Video-Detection
!python -m pip install -e .
!python -m pip install "retina-face[pytorch]"
!python -m deepfake_detection.data.prepare_faces \
  --manifest /kaggle/working/ff_c23_pilot_manifest.csv \
  --dataset-root /kaggle/input/datasets/xdxd003/ff-c23/FaceForensics++_C23 \
  --output-dir /kaggle/working/shared_pilot_dataset \
  --frames-per-video 10
```

The preprocessing command writes `video_manifest.csv`, `crop_index.csv`, `dataset_metadata.json`, and `crops/` under the output directory. Keep the pilot manifest and crop cache together. Inspect the final frame and video counts before treating a run as complete; videos with no successful crop are recorded and excluded by the shared loader.

To reuse the data after a Kaggle session ends, save the notebook version with its output files and attach that saved notebook output as an input to each spatial, frequency, or temporal notebook. Point each notebook at the attached `shared_pilot_dataset` folder. Do not save crops or the full video dataset in Git. If you use a Kaggle Dataset instead, upload the same four output items as one private/versioned dataset and attach that dataset to each notebook.

## Read the same rows in each branch

Each notebook creates the shared loader once and selects a split from the single `video_manifest.csv`. No branch resamples videos or assigns splits. For variable valid crop counts, use the shared collator:

```python
from pathlib import Path
from torch.utils.data import DataLoader
from deepfake_detection.data.shared_dataset import SharedFaceCropDataset, collate_shared_videos
from deepfake_detection.data.frequency_dataset import FrequencyFaceCropDataset

shared_root = Path("/kaggle/input/<your-saved-output>/shared_pilot_dataset")
train_data = SharedFaceCropDataset(shared_root, split="train")
sample = train_data[0]
train_batches = DataLoader(train_data, batch_size=8, shuffle=True,
                           collate_fn=collate_shared_videos)
frequency_data = FrequencyFaceCropDataset(shared_root, split="train")
```

The same `sample` includes `video_id`, `video_path`, `label`, `source_id`, `split`, `frame_indices`, `timestamps_ms`, `rgb_frames`, and `spatial_frames`. The loader checks that crop-index metadata matches the video manifest, rejects duplicate frame indices, resolves relative crop paths, and returns successful frames in ascending source-frame order. Failed detections remain visible as gaps in the frame index/time sequence.

- **Spatial:** pass `sample["spatial_frames"]` to `SpatialCNN.extract_features`; it has shape `(T, 3, 224, 224)` and returns `(T, 512)`.
- **Frequency:** `FrequencyFaceCropDataset` returns the same metadata and frame order, plus `frequency_spectra`. It uses raw RGB `[0,1]`; do not ImageNet-normalize before FFT. `FrequencyCNN.extract_features` returns `(T,128)`.
- **Temporal:** concatenate spatial `(T,512)` and frequency `(T,128)` vectors in the common frame order into `(T,640)`. Batch with `collate_shared_videos`; pass the resulting `lengths` and `padding_mask` to `TemporalLSTM`. This loader's `True` mask marks padding. Videos without any successful face crop are omitted consistently by all branches and counted by `excluded_video_count`.

The spatial trainer also reads `SharedFaceCropDataset` and uses the same collator. It averages logits over valid frames only, rather than repeating the last crop to fill a fixed length. For manual spatial or frequency DataLoader batches, index valid frames with `~batch["padding_mask"]` before passing them to the CNNs.

Use `split="train"`, `"validation"`, or `"test"` in every branch. Never regenerate the pilot manifest or select a new subset inside an individual branch notebook. Compare the attached `video_manifest.csv` hash/IDs and split counts if notebooks use separate saved copies.

## Reproducibility and scope

The pilot manifest records its seed, requested targets, category/split counts, and whether the full manifest split was preserved. The crop metadata records the SHA-256 of the source pilot manifest, detector, threshold, frame sampling policy, and extraction outcomes. Re-running the crop pipeline with the same manifest/settings deterministically selects source frame indices and crop filenames, although library/model-version changes can alter detector results or JPEG bytes.

The fused detector applies the spatial encoder and frequency CNN to corresponding valid frames, concatenates 512+128 features, runs the mask-aware temporal BiLSTM, and predicts one video label. The spatial-only and fused training scripts use source-aware splits and the shared crop cache. Synthetic tests verify runtime paths, but no training or model-quality evaluation has yet been run on FF-C23. The temporal component is trained as part of the fused model; there is not a separate frequency-only or temporal-only training script yet. Review source-group mappings and crop quality before reporting results.

## Train and run the fused classifier

Once preprocessing completes, you can first train the spatial baseline using the command in `docs/spatial_training.md`. Then initialize the fused run with that spatial checkpoint. The fused run trains the frequency, temporal, fusion, and video-classifier layers while keeping the spatial ResNet backbone frozen by default:

```bash
!python -m deepfake_detection.train_fusion \
  --dataset-dir /kaggle/working/shared_pilot_dataset \
  --output-dir /kaggle/working/fusion_run \
  --spatial-checkpoint /kaggle/working/spatial_run_frozen/spatial_resnet18_best.pt \
  --epochs 8 --batch-size 2 --learning-rate 0.0001
```

For a later fine-tuning experiment, add `--fine-tune-layer4`; this makes the spatial ResNet's final block trainable. Save `spatiotemporal_fusion_best.pt` from the Kaggle output. For the spatial baseline instead, run `python -m deepfake_detection.train_spatial` with the original manifest and crop-index paths as shown in `docs/spatial_training.md`.

After downloading the trained **fusion** checkpoint to a local path and setting `DEEPFAKE_CHECKPOINT`, run:

```bash
streamlit run app.py
```

The DeepGuard dashboard on `integration/deepguard-fusion` loads the spatial-frequency-temporal checkpoint strictly and does not fall back to random weights. It applies the same 10-frame uniform sampling, RetinaFace threshold and five-point alignment as training, then creates a JPEG-quality-95 decode before producing the ImageNet-normalized spatial view and raw [0,1] RGB frequency view. The temporal model receives the successful crops in ascending source frame order and the valid sequence length. The current fake-class score is not calibrated confidence. At threshold 0.50, the confirmed pilot test accuracy is 63.33%; validation-only threshold selection is still pending, and the prototype is not production-ready.

## Exact Kaggle setup and generation commands

Attach both the FF-C23 Kaggle dataset and the existing full manifest dataset to the notebook, then run:

```bash
%cd /kaggle/working
!git clone --branch integration/deepguard-fusion https://github.com/memauli123/Deepfake-Video-Detection.git
%cd /kaggle/working/Deepfake-Video-Detection
!python -m pip install -e .
!python -m pip install "retina-face[pytorch]"
!python scripts/create_pilot_manifest.py \
  --input-manifest "$(find /kaggle/input -type f -name ff_c23_manifest.csv -print -quit)" \
  --output-manifest /kaggle/working/ff_c23_pilot_manifest.csv \
  --target-real 1000 --target-fake 1000 --seed 42 \
  --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15
!python -m deepfake_detection.data.prepare_faces \
  --manifest /kaggle/working/ff_c23_pilot_manifest.csv \
  --dataset-root /kaggle/input/datasets/xdxd003/ff-c23/FaceForensics++_C23 \
  --output-dir /kaggle/working/shared_pilot_dataset \
  --frames-per-video 10
```

The manifest command produces a CSV and JSON summary; face preparation produces the shared folder described above. Persist the entire `shared_pilot_dataset/` directory as a Kaggle notebook output or versioned Kaggle Dataset, then attach that saved output to later notebooks. Do not attempt the 7,000-video source scan again in each branch notebook.
