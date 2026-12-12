# Phase 1 data pipeline: current contract and status

This page describes the checked-in implementation and separates it from local/Kaggle artifacts that are not present in this repository.

## Shared data contract

- One video manifest supplies video ID/path, label (0 REAL, 1 FAKE), manipulation, source ID, and train/validation/test split to every branch.
- Source groups must remain within one split. The generator infers source relations from metadata and filename conventions; this is a reproducible grouping rule, not independent proof that every inferred source relationship is correct.
- The pilot generator writes a separate manifest and JSON summary; it does not overwrite the full manifest.
- One RetinaFace five-landmark pipeline samples up to ten frames, aligns a face crop to 224 x 224 RGB, and records crop status, source frame index, and timestamp where available.
- The crop cache is shared. Spatial input is ImageNet-normalized; frequency input uses the same decoded RGB crop in [0,1]. Temporal processing uses the ordered valid-frame feature sequence.
- Dataset, manifests, crops, checkpoints, and run outputs remain outside Git.

## Implementation locations

- scripts/build_manifest.py: source-grouped full manifest generation.
- scripts/create_pilot_manifest.py: deterministic pilot selection and validation.
- src/deepfake_detection/data/prepare_faces.py: shared face extraction and crop index generation.
- src/deepfake_detection/data/shared_dataset.py: shared crop loading, metadata, and padding collator.
- src/deepfake_detection/models/spatial_cnn.py, frequency.py, frequency_cnn.py, temporal.py, fusion.py: spatial, frequency, temporal, and fused models.
- src/deepfake_detection/train_spatial.py and train_fusion.py: spatial baseline and full-fusion training/evaluation entry points.

## Reproducibility checks

Before training, verify that required columns are present, video IDs and paths are unique, every path resolves, source IDs have exactly one split, and all requested splits contain both labels. Record the manifest hash, crop-cache metadata, seed, command-line arguments, package versions, checkpoint, metrics, and per-video predictions for each experiment.

The grouping code can confirm that assigned source IDs do not cross splits. It cannot confirm source identity if the inferred source IDs themselves are wrong; manually audit the mapping against the dataset's metadata and sample filenames.

## Current project status

The repository contains shared preprocessing, the spatial baseline, a frequency feature extractor, a temporal BiLSTM, a full spatial-frequency-temporal training path, inference, and a Streamlit demo. It does not contain a frequency-only or temporal-only classifier/training experiment. The README documents pilot test metrics, but raw checkpoints, prediction files, and metrics JSON are external and cannot be recomputed from this checkout. Validation-only threshold selection and matched branch ablations remain necessary for a complete Phase 1 evaluation.

## Dataset and Kaggle

Attach the approved FF-C23 source dataset and the generated pilot manifest as Kaggle inputs. Keep outputs under /kaggle/working while processing. Save the shared_pilot_dataset directory as a versioned Kaggle dataset or download it before ending the session; notebook output storage should not be the only durable copy of the crop cache. See docs/shared_pilot_dataset.md for the exact preparation and training commands.
