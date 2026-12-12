# Tests

The tests use synthetic manifests, frames, and tensors to check data contracts, preprocessing helpers, model shapes, and inference interfaces without requiring the full dataset or trained checkpoints.

Run from the repository root after installing the test extra:

    python -m pip install -e ".[retinaface,test]"
    python -m pytest -q

Tests establish only the behavior they exercise; shape and interface checks do not establish model accuracy or dataset generalization.
