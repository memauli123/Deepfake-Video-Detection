# Shared 2,000-video pilot dataset

The pilot is a single video-level manifest and one aligned face-crop cache for all project branches. Spatial and frequency experiments must read the same saved crops. Temporal experiments must use the same video IDs, labels, source groups, split assignments, and frame order. No branch should sample videos or assign its own train/validation/test splits.

## Inspected branch interfaces

- **Spatial (`feature/spatial-branch`):** `SpatialCNN` accepts ImageNet-normalized `(B, 3, 224, 224)` frames. `extract_features` returns 512 features per frame. `FaceCropVideoDataset` already reads the crop index and normalizes crops; it has been updated to resolve portable relative crop paths and order crops by `frame_index`.
- **Frequency (`feature/frequency-branch`):** `fft_magnitude_spectrum` accepts float RGB batches `(B, C, H, W)` and returns log FFT magnitude. `FrequencyCNN` maps each spectrum to 128 features. It has no shared-crop loader in that branch yet.
- **Temporal (`feature/temporal-dashboard`):** `TemporalLSTM` is a prototype that accepts `(B, T, 640)` frame features, expected to be the concatenation of spatial 512 and frequency 128 features. It returns sequence features and a video vector; the prototype has no dataset loader, masking, classifier, or training loop.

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

Each notebook creates the shared loader once and selects a split from the single `video_manifest.csv`:

```python
from pathlib import Path
from deepfake_detection.data.shared_dataset import SharedFaceCropDataset

shared_root = Path("/kaggle/input/<your-saved-output>/shared_pilot_dataset")
train_data = SharedFaceCropDataset(shared_root, split="train")
sample = train_data[0]
```

The same `sample` includes `video_id`, `video_path`, `label`, `source_id`, `split`, `frame_indices`, `timestamps_ms`, `rgb_frames`, and `spatial_frames`. The loader checks that crop-index metadata matches the video manifest, rejects duplicate frame indices, resolves relative crop paths, and returns successful frames in ascending source-frame order. Failed detections remain visible as gaps in the frame index/time sequence.

- **Spatial:** pass `sample["spatial_frames"]` to `SpatialCNN.extract_features`; it has shape `(T, 3, 224, 224)` and returns `(T, 512)`.
- **Frequency:** pass `sample["rgb_frames"]` to `fft_magnitude_spectrum`; the time dimension acts as the frame batch, producing `(T, 3, 224, 224)`. Pass that spectrum batch to `FrequencyCNN` for `(T, 128)`.
- **Temporal:** concatenate the per-frame spatial and frequency outputs along the feature dimension in their existing frame order to get `(T, 640)`, then add the batch dimension for `TemporalLSTM`, `(1, T, 640)`. The current LSTM prototype does not accept a frame mask or sequence lengths; process one video at a time or implement masking before batching videos with different successful-frame counts.

Use `split="train"`, `"validation"`, or `"test"` in every branch. Never regenerate the pilot manifest or select a new subset inside an individual branch notebook. Compare the attached `video_manifest.csv` hash/IDs and split counts if notebooks use separate saved copies.

## Reproducibility and scope

The pilot manifest records its seed, requested targets, category/split counts, and whether the full manifest split was preserved. The crop metadata records the SHA-256 of the source pilot manifest, detector, threshold, frame sampling policy, and extraction outcomes. Re-running the crop pipeline with the same manifest/settings deterministically selects source frame indices and crop filenames, although library/model-version changes can alter detector results or JPEG bytes.

The crop cache and loader are data plumbing only. They do not make the frequency or temporal prototype trained, evaluated, or integrated, and a crop-quality/source-group review is still needed before reporting model performance.
