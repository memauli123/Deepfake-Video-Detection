"""DeepGuard AI dashboard for the trained spatial-frequency-temporal model."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st
import torch

from deepfake_detection.inference import (
    classify_fake_score,
    load_fusion_model,
    predict_fake_score,
    read_aligned_video_crops,
)


def load_local_checkpoint_setting() -> None:
    """Read the single documented .env setting without another dependency."""
    env_file = Path(__file__).with_name(".env")
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        setting = line.strip()
        if not setting or setting.startswith("#") or "=" not in setting:
            continue
        key, value = setting.split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if key == "DEEPFAKE_CHECKPOINT" and value:
            os.environ.setdefault(key, value)


load_local_checkpoint_setting()
st.set_page_config(
    page_title="DeepGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #F5F7FB; }
    [data-testid="stMain"] h1, [data-testid="stMain"] h2,
    [data-testid="stMain"] h3, [data-testid="stMain"] p,
    [data-testid="stMain"] th, [data-testid="stMain"] td { color: #111827; }
    [data-testid="stSidebar"] { background-color: #111D32; }
    [data-testid="stSidebar"] * { color: white; }
    .main-title { font-size: 34px; font-weight: 750; color: #172554; }
    .subtitle { color: #334155; font-size: 15px; }
    .metric-card { background: white; padding: 20px; border-radius: 12px;
      border: 1px solid #E2E8F0; box-shadow: 0 2px 6px rgba(0,0,0,.04); }
    .metric-label { color: #334155; font-size: 14px; }
    .metric-value { color: #172554; font-size: 27px; font-weight: bold; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the trained fusion checkpoint…")
def cached_model(checkpoint_path: str, device_name: str, checkpoint_mtime_ns: int):
    """Load once per checkpoint path and device for the Streamlit session."""
    return load_fusion_model(checkpoint_path, device_name)


with st.sidebar:
    st.markdown("# 🛡️ DeepGuard AI")
    st.caption("Spatial · Frequency · Temporal deepfake detection")
    st.divider()
    pages = ["Dashboard", "Video Detection", "Explainability", "Continual Learning", "Evaluation"]
    start_page = st.session_state.pop("deepguard_page", "Dashboard")
    page = st.radio("NAVIGATION", pages, index=pages.index(start_page))
    st.divider()
    st.markdown("### Model branches")
    st.markdown("🔵 Spatial — ResNet-18\n\n🟢 Frequency — RGB FFT CNN\n\n🟣 Temporal — BiLSTM\n\n🟠 Fusion — video classifier")
    st.divider()
    st.caption("Phase 1 demonstration · 2026")


if page == "Dashboard":
    st.markdown('<div class="main-title">Deepfake Detection Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">DeepGuard AI combines appearance, frequency artifacts, and frame-to-frame evidence.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    columns = st.columns(4)
    cards = [("Training pilot", "2,000 videos"), ("Detection branches", "3"),
             ("Crop resolution", "224 × 224"), ("Fusion test accuracy", "63.33%")]
    for column, (label, value) in zip(columns, cards):
        with column:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div></div>',
                unsafe_allow_html=True,
            )
    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Detection workflow")
        st.info("1. Sample 10 ordered video frames")
        st.info("2. Detect and align faces with RetinaFace five-point landmarks")
        st.info("3. Feed the same RGB crop to the normalized spatial path and raw RGB frequency path")
        st.info("4. Fuse 512 spatial + 128 frequency features across time and classify the video")
    with right:
        st.subheader("Model overview")
        st.markdown(
            "| Branch | Role |\n|---|---|\n| Spatial | ResNet-18, 512 features |\n"
            "| Frequency | FFT CNN, 128 features |\n| Temporal | 2-layer bidirectional LSTM |\n"
            "| Classifier | Video-level REAL / FAKE |"
        )
    st.warning("This is a research prototype. Held-out pilot test accuracy was 63.33%; it is not a production-ready detector.")
    if st.button("Analyze a video"):
        st.session_state["deepguard_page"] = "Video Detection"
        st.rerun()

elif page == "Video Detection":
    st.markdown('<div class="main-title">Video Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Upload a video to inspect aligned face crops and the trained model score.</div>', unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("### Inference settings")
        checkpoint_default = os.environ.get("DEEPFAKE_CHECKPOINT", "")
        checkpoint_path = st.text_input("Fusion checkpoint", checkpoint_default,
                                        help="Set DEEPFAKE_CHECKPOINT or enter the .pt file path.")
        decision_threshold = st.slider("Fake decision threshold", 0.05, 0.95, 0.50, 0.01)
        face_threshold = st.slider("RetinaFace confidence", 0.50, 0.99, 0.90, 0.01)
        st.caption("Training used 10 uniformly sampled frames and a 0.90 face threshold.")

    upload = st.file_uploader("Choose a video", type=["mp4", "mov", "avi"], help="Maximum upload size: 500 MB.")
    if upload is not None:
        if upload.size > 500 * 1024 * 1024:
            st.error("This file is larger than the 500 MB application limit.")
        else:
            upload_signature = (getattr(upload, "file_id", ""), upload.name, upload.size)
            first, second = st.columns([1, 1])
            with first:
                st.video(upload.getvalue())
            with second:
                st.markdown("### Video information")
                st.metric("File", upload.name)
                st.metric("Size", f"{upload.size / (1024 * 1024):.2f} MB")
                st.metric("Format", Path(upload.name).suffix.upper())
            st.divider()
            if st.button("Analyze video", type="primary", use_container_width=True):
                st.session_state.pop("deepguard_result", None)
                if not checkpoint_path.strip():
                    st.error("Choose the trained fusion checkpoint in the sidebar or set DEEPFAKE_CHECKPOINT.")
                elif not Path(checkpoint_path).expanduser().is_file():
                    st.error(f"Checkpoint not found: {checkpoint_path}")
                else:
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    try:
                        checkpoint_file = Path(checkpoint_path).expanduser().resolve()
                        model = cached_model(str(checkpoint_file), str(device), checkpoint_file.stat().st_mtime_ns)
                        with tempfile.NamedTemporaryFile(suffix=Path(upload.name).suffix, delete=False) as temp:
                            temp.write(upload.getvalue())
                            video_path = Path(temp.name)
                        try:
                            with st.spinner("Sampling frames, aligning faces and running the model…"):
                                crops = read_aligned_video_crops(
                                    video_path, frames_per_video=10, face_threshold=face_threshold
                                )
                                fake_score = predict_fake_score(model, [crop for _, crop in crops], device)
                        finally:
                            video_path.unlink(missing_ok=True)

                        label = classify_fake_score(fake_score, decision_threshold)
                        st.session_state["deepguard_result"] = {
                            "name": upload.name, "crops": crops, "score": fake_score,
                            "label": label, "threshold": decision_threshold, "device": str(device),
                            "face_threshold": face_threshold,
                            "upload_signature": upload_signature,
                        }
                    except Exception as exc:
                        st.error(f"Analysis could not be completed ({type(exc).__name__}): {exc}")

            result = st.session_state.get("deepguard_result")
            if result and result.get("upload_signature") == upload_signature:
                st.divider()
                st.subheader("Prediction")
                col_result, col_score, col_threshold = st.columns(3)
                col_result.metric("Video classification", result["label"])
                col_score.metric("Fake-class score", f"{result['score']:.1%}")
                col_threshold.metric("Decision threshold", f"{result['threshold']:.0%}")
                st.caption(
                    f"Fusion model · {len(result['crops'])} detected crop(s) · {result['device']}. "
                    f"Face threshold used: {result['face_threshold']:.2f}. "
                    "The fake-class score is not calibrated as a real-world probability."
                )
                st.markdown("### Aligned face crops")
                st.image([crop for _, crop in result["crops"]],
                         caption=[f"Frame {index}" for index, _ in result["crops"]], width=150)
                st.info("Interpret results cautiously: this prototype's held-out pilot accuracy is 63.33% at threshold 0.50.")
    else:
        st.info("Upload a short video to preview it and run the trained fusion detector.")

elif page == "Evaluation":
    st.markdown('<div class="main-title">Phase 1 Evaluation</div>', unsafe_allow_html=True)
    st.markdown("Confirmed held-out pilot test metrics at the current 0.50 threshold.")
    cols = st.columns(5)
    for col, label, value in zip(cols, ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
                                 ["63.33%", "60.31%", "78.00%", "68.02%", "0.68436"]):
        col.metric(label, value)
    st.subheader("Confusion matrix")
    st.caption("Rows are actual labels and columns are predicted labels; order is REAL, FAKE.")
    st.table({"Actual \\ Predicted": ["REAL", "FAKE"], "REAL": [73, 33], "FAKE": [77, 117]})
    st.warning("The fusion model has elevated false positives on real videos. The score threshold has not yet been replaced by validation-only threshold selection.")
    st.markdown("**Spatial baseline:** accuracy 63.67%, precision 65.19%, recall 58.67%, F1 61.75%, ROC-AUC 0.6815.")

elif page == "Explainability":
    st.markdown('<div class="main-title">Explainability Analysis</div>', unsafe_allow_html=True)
    st.info("Grad-CAM, FFT visualizations and temporal explanations are planned for a later research phase. They are not implemented in this Phase 1 demo.")

elif page == "Continual Learning":
    st.markdown('<div class="main-title">Continual Learning</div>', unsafe_allow_html=True)
    st.info("Continual adaptation and distribution-shift experiments are outside the current Phase 1 scope.")
