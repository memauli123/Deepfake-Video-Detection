# Python package

deepfake_detection is installed from the repository src/ layout using:

    python -m pip install -e ".[retinaface]"

## Main entry points

- deepfake_detection.data.prepare_faces: create the shared RetinaFace crop cache.
- deepfake_detection.train_spatial: train/evaluate the spatial baseline.
- deepfake_detection.train_fusion: train/evaluate the full spatial-frequency-temporal model.
- deepfake_detection.inference: checkpoint loading and upload-time inference used by the Streamlit app.
- deepfake_detection.models: ResNet-18, FFT/CNN, BiLSTM, and fusion implementations.

Run module entry points from the repository root after installing the package. Use each command's --help to inspect supported arguments. Data and checkpoints are not included in the repository.
