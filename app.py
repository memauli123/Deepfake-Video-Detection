"""Teacher-facing demo for spatial-baseline or fused video checkpoints."""

from pathlib import Path
import tempfile

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from deepfake_detection.data.manifest import IMAGENET_MEAN, IMAGENET_STD
from deepfake_detection.data.prepare_faces import align_face, make_detector, sample_indices
from deepfake_detection.models.fusion import SpatialFrequencyTemporalDetector
from deepfake_detection.models.spatial_cnn import SpatialCNN


@st.cache_resource(show_spinner="Loading trained model...")
def load_model(checkpoint_path: str, device_name: str):
    device = torch.device(device_name)
    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_type = saved.get("model_type", "spatial")
    if model_type == "spatial_frequency_temporal":
        model = SpatialFrequencyTemporalDetector(
            pretrained_spatial=False,
            trainable_spatial_stages=tuple(saved.get("trainable_spatial_stages", [])),
            temporal_hidden_size=int(saved.get("temporal_hidden_size", 256)),
            temporal_layers=int(saved.get("temporal_layers", 2)),
        )
    else:
        model = SpatialCNN(pretrained=False,
                           trainable_stages=tuple(saved.get("trainable_stages", [])))
    model.load_state_dict(saved["model_state_dict"])
    model.to(device).eval()
    return model_type, model


st.set_page_config(page_title="Deepfake Detection Demo", page_icon="🔎", layout="wide")
st.title("Deepfake Video Detection")
st.caption("Upload a video to inspect aligned face crops and the trained model's video-level score.")

with st.sidebar:
    st.header("Inference settings")
    checkpoint_path = st.text_input("Checkpoint", "outputs/spatial_resnet18_best.pt")
    frame_count = st.slider("Frames sampled from video", 1, 20, 10)
    threshold = st.slider("RetinaFace confidence", 0.5, 0.99, 0.9, 0.01)
    decision_threshold = st.slider("Fake decision threshold", 0.1, 0.9, 0.5, 0.01)

upload = st.file_uploader("Upload a video or an already aligned face image",
                          type=["mp4", "mov", "avi", "jpg", "jpeg", "png"])
if upload is not None:
    is_image = upload.type.startswith("image/")
    rgb_frames: list[np.ndarray] = []
    if is_image:
        rgb_frames.append(np.asarray(Image.open(upload).convert("RGB")))
    else:
        temp_path = None
        capture = None
        try:
            with tempfile.NamedTemporaryFile(prefix="deepfake_demo_", suffix=Path(upload.name).suffix,
                                             delete=False) as temporary:
                temporary.write(upload.getvalue())
                temp_path = Path(temporary.name)
            capture = cv2.VideoCapture(str(temp_path))
            if not capture.isOpened():
                st.error("Could not open the uploaded video. Try an MP4 encoded with H.264.")
            else:
                indices = sample_indices(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), frame_count)
                detector = make_detector(threshold)
                for frame_index in indices:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    success, bgr = capture.read()
                    if success and bgr is not None:
                        aligned = align_face(bgr, detector)
                        if aligned is not None:
                            rgb_frames.append(aligned)
        finally:
            if capture is not None:
                capture.release()
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    if is_image:
        st.warning("Image input is treated as an already aligned face crop. Video input uses RetinaFace five-point alignment.")
    if not rgb_frames:
        st.error("No usable face crops were found. Try a clearer video with a visible face.")
    elif not Path(checkpoint_path).is_file():
        st.warning("No trained checkpoint is available at that path. Train a model and set its checkpoint path here.")
        st.image(rgb_frames, caption=[f"Aligned crop {i + 1}" for i in range(len(rgb_frames))], width=180)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_type, model = load_model(checkpoint_path, str(device))
        images = [Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR) for rgb in rgb_frames]
        rgb_batch = torch.stack([TF.to_tensor(image) for image in images]).to(device)
        spatial_batch = torch.stack([TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
                                     for image in images]).to(device)
        with torch.inference_mode():
            if model_type == "spatial_frequency_temporal":
                length = len(images)
                logits = model(spatial_batch.unsqueeze(0), rgb_batch.unsqueeze(0),
                               torch.tensor([length]), torch.zeros((1, length), dtype=torch.bool, device=device))
                fake_score = float(logits.softmax(dim=1)[0, 1])
                display_name = "Spatial + frequency + temporal model"
            else:
                frame_probabilities = model(spatial_batch).softmax(dim=1)[:, 1]
                fake_score = float(frame_probabilities.mean())
                display_name = "Spatial baseline"
        prediction = "Fake" if fake_score >= decision_threshold else "Real"
        left, right = st.columns([1, 2])
        left.metric("Prediction", prediction)
        left.metric("Fake-class score", f"{fake_score:.1%}")
        left.caption(f"{display_name} · {len(rgb_frames)} detected crop(s) · decision threshold {decision_threshold:.0%}")
        right.image(rgb_frames, caption=[f"Aligned crop {i + 1}" for i in range(len(rgb_frames))], width=150)
        st.caption("The fake-class score is a model output, not a calibrated probability. Review it with validation results.")
else:
    st.markdown("### Demo workflow")
    st.write("1. Generate the shared pilot crops. 2. Train the spatial baseline or fused classifier. "
             "3. Point the checkpoint field to the downloaded checkpoint. 4. Upload a short video.")
