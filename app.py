
import streamlit as st
import os
from pathlib import Path
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DeepGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F5F7FB;
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] p,
    [data-testid="stMain"] th,
    [data-testid="stMain"] td {
    color: black !important;
}
    div.stButton > button,
    div.stButton > button p,
    div.stButton > button span {
    color: white !important;
}

}

[data-testid="stSidebar"] {
    background-color: #111D32;
}

[data-testid="stSidebar"] * {
    color: white;
}

.main-title {
    font-size: 34px;
    font-weight: 750;
    color: #172554;
}

.subtitle {
    color: black;
    font-size: 15px;
}

.metric-card {
    background-color: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 6px rgba(0,0,0,0.04);
}

.metric-label {
    color: black;
    font-size: 14px;
}

.metric-value {
    color: #172554;
    font-size: 28px;
    font-weight: bold;
}

.section-title {
    color: #172554;
    font-size: 21px;
    font-weight: 650;
}

div.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 22px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "uploaded_video" not in st.session_state:
    st.session_state.uploaded_video = None

if "upload_name" not in st.session_state:
    st.session_state.upload_name = None


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 🛡️ DeepGuard AI")
    st.caption("Explainable Deepfake Detection")

    st.divider()

    default_page = st.session_state.pop(
    "navigation_target", "Dashboard"
    )

    page_options = [
    "Dashboard",
    "Video Detection",
    "Explainability",
    "Continual Learning",
    "Evaluation"
    ]

    page = st.radio(
    "NAVIGATION",
    page_options,
    index=page_options.index(default_page),
    label_visibility="visible"
    )

    st.divider()

    st.markdown("### Project Architecture")

    st.markdown("""
    🔵 Spatial Branch

    🟢 Frequency Branch

    🟣 Temporal Branch

    🟠 Feature Fusion
    """)

    st.divider()

    st.caption("Project Prototype | 2026")


# --------------------------------------------------
# DASHBOARD PAGE
# --------------------------------------------------

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Deepfake Detection Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Continual Spatial-Frequency-Temporal Learning '
        'for Generalizable Deepfake Video Detection</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # Metrics
    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        (col1, "Dataset Videos", "7,000"),
        (col2, "Detection Branches", "3"),
        (col3, "Input Resolution", "224 × 224"),
        (col4, "Frames per Video", "10")
    ]

    for col, label, value in metrics:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")
    st.markdown(
        '<div class="section-title">System Overview</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1.4, 1])

    with left:
        st.markdown("### Detection Pipeline")

        st.info("1. Input video and face preprocessing")

        st.info("2. Spatial, frequency and temporal feature extraction")

        st.info("3. Feature fusion and classification")

        st.info("4. Explainability and final prediction")

    with right:
        st.markdown("### Model Components")

        st.markdown("""
        | Component | Purpose |
        |---|---|
        | Spatial | Facial appearance |
        | Frequency | Frequency artifacts |
        | Temporal | Frame consistency |
        | Fusion | Combined features |
        | Classifier | Real / Fake |
        """)

    st.write("")
    st.markdown(
        '<div class="section-title">Get Started</div>',
        unsafe_allow_html=True
    )

    st.write("Upload a video to begin deepfake analysis.")

    if st.button("Go to Video Detection"):
        st.session_state.navigation_target = "Video Detection"
        st.rerun()


# --------------------------------------------------
# VIDEO DETECTION PAGE
# --------------------------------------------------

elif page == "Video Detection":

    st.markdown(
        '<div class="main-title">Video Detection</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Upload a video for deepfake analysis.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown("### Upload Video")

    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=["mp4", "avi", "mov"],
        help="Upload an MP4, AVI or MOV video."
    )

    if uploaded_file is not None:

        # 500 MB application-level limit
        MAX_SIZE = 500 * 1024 * 1024

        if uploaded_file.size > MAX_SIZE:
            st.error("File exceeds the 500 MB application limit.")
            st.session_state.uploaded_video = None
            st.session_state.upload_name = None

        else:
            st.session_state.uploaded_video = uploaded_file.getvalue()
            st.session_state.upload_name = uploaded_file.name

            st.success("Video uploaded successfully!")

    # Display video preview
    if st.session_state.uploaded_video is not None:

        st.markdown("### Video Preview")

        st.video(st.session_state.uploaded_video)

        st.markdown("### Video Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("File Name", st.session_state.upload_name)

        with col2:
            size_mb = len(st.session_state.uploaded_video) / (1024 * 1024)
            st.metric("File Size", f"{size_mb:.2f} MB")

        with col3:
            st.metric("Format", Path(st.session_state.upload_name).suffix.upper())

        st.divider()

        st.markdown("### Ready for Analysis")

        st.info(
            "Video upload and preview are ready. "
            "Model inference will be integrated in the next development phase."
        )

        if st.button("Remove Uploaded Video"):
            st.session_state.uploaded_video = None
            st.session_state.upload_name = None
            st.rerun()

    else:

        st.info("Please upload a video to see its preview and information.")


# --------------------------------------------------
# PLACEHOLDER PAGES FOR FUTURE PHASES
# --------------------------------------------------

elif page == "Explainability":

    st.markdown(
        '<div class="main-title">Explainability Analysis</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Grad-CAM, FFT visualizations and temporal explanations "
        "will be integrated in a later phase."
    )

elif page == "Continual Learning":

    st.markdown(
        '<div class="main-title">Continual Learning</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Distribution shift detection, continual adaptation, "
        "knowledge distillation and replay memory will be integrated later."
    )

elif page == "Evaluation":

    st.markdown(
        '<div class="main-title">Generalization Evaluation</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Cross-dataset, cross-generator, cross-compression and "
        "unseen-manipulation evaluation will be integrated later."
    )
