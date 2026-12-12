# Data pipeline

This package contains the reusable data path:

- manifest.py validates video manifests and split/source-group contracts.
- prepare_faces.py samples videos, runs RetinaFace five-point detection/alignment, and writes the shared crop cache.
- shared_dataset.py loads ordered crops for all model branches and pads variable-length video batches.
- face_dataset.py, frequency_dataset.py, dataset.py, and video_loader.py contain compatibility or legacy dataset paths; check trainer imports before using them for new experiments.
- landmarks.py contains face landmark alignment helpers.

The FF-C23 videos, generated manifests, crop cache, and run outputs are external data. Keep them out of Git. Start with docs/shared_pilot_dataset.md for the current data contract and Kaggle commands.
