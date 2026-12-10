"""Checkpoint loading and upload-time inference for the trained fusion model."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torchvision.transforms import functional as TF

from deepfake_detection.data.manifest import IMAGENET_MEAN, IMAGENET_STD
from deepfake_detection.data.prepare_faces import align_face, make_detector, sample_indices
from deepfake_detection.models.fusion import SpatialFrequencyTemporalDetector


class InferenceError(RuntimeError):
    """A user-correctable problem while preparing a video for inference."""


def build_fusion_model(checkpoint: dict[str, object]) -> SpatialFrequencyTemporalDetector:
    """Construct the trained architecture without downloading ImageNet weights."""
    if checkpoint.get("model_type") != "spatial_frequency_temporal":
        raise ValueError("Checkpoint is not a spatial-frequency-temporal model.")
    hidden_size = int(checkpoint.get("temporal_hidden_size", 256))
    layers = int(checkpoint.get("temporal_layers", 2))
    if int(checkpoint.get("spatial_feature_dim", 512)) != 512:
        raise ValueError("Checkpoint spatial feature dimension must be 512.")
    if int(checkpoint.get("frequency_feature_dim", 128)) != 128:
        raise ValueError("Checkpoint frequency feature dimension must be 128.")
    return SpatialFrequencyTemporalDetector(
        pretrained_spatial=False,
        trainable_spatial_stages=tuple(checkpoint.get("trainable_spatial_stages", [])),
        temporal_hidden_size=hidden_size,
        temporal_layers=layers,
    )


def load_fusion_model(
    checkpoint_path: str | Path,
    device: torch.device | str,
    *,
    model_factory: Callable[[dict[str, object]], nn.Module] = build_fusion_model,
) -> nn.Module:
    """Load a trusted project checkpoint strictly; never use random weights."""
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Fusion checkpoint not found: {path}")
    target = torch.device(device)
    # The project's training checkpoint includes NumPy scalar metadata, which
    # older and current PyTorch safe loaders do not consistently allowlist.
    # This loader is for the project's own trusted checkpoint only; never point
    # it at an untrusted .pt file supplied by an upload.
    try:
        checkpoint = torch.load(path, map_location=target, weights_only=False)
    except TypeError:  # Older supported PyTorch versions lack this argument.
        checkpoint = torch.load(path, map_location=target)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state_dict"), dict):
        raise ValueError("Checkpoint must contain model_type and model_state_dict fields.")
    model = model_factory(checkpoint)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(target)
    model.eval()
    return model


def read_aligned_video_crops(
    video_path: str | Path,
    *,
    frames_per_video: int = 10,
    face_threshold: float = 0.9,
) -> list[tuple[int, np.ndarray]]:
    """Sample, RetinaFace-detect and align crops using the training pipeline."""
    if frames_per_video < 1:
        raise ValueError("frames_per_video must be at least 1")
    if not 0 < face_threshold <= 1:
        raise ValueError("face_threshold must be in (0, 1]")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise InferenceError("Could not open this video. Try an MP4, MOV or AVI file.")

    indices: list[int] = []
    crops: list[tuple[int, np.ndarray]] = []
    try:
        detector = make_detector(face_threshold)
        indices = sample_indices(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), frames_per_video)
        for frame_index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, bgr = capture.read()
            if not ok or bgr is None:
                continue
            rgb = align_face(bgr, detector)
            if rgb is not None:
                crops.append((frame_index, rgb))
    finally:
        capture.release()
    if not indices:
        raise InferenceError("The uploaded video has no readable frames.")
    if not crops:
        raise InferenceError("RetinaFace did not find a usable face in the sampled frames.")
    return crops


def prepare_crop_views(crops: list[np.ndarray]) -> tuple[Tensor, Tensor]:
    """Mirror training JPEG-95 decode and return raw RGB and normalized views."""
    if not crops:
        raise ValueError("At least one aligned crop is required.")
    raw_frames: list[Tensor] = []
    for crop in crops:
        if crop.ndim != 3 or crop.shape[2] != 3 or crop.dtype != np.uint8:
            raise ValueError("Each crop must be an RGB uint8 image with shape (H, W, 3).")
        encoded_ok, encoded = cv2.imencode(
            ".jpg",
            cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        if not encoded_ok:
            raise InferenceError("Could not encode a detected face crop for preprocessing.")
        with Image.open(BytesIO(encoded.tobytes())) as image:
            decoded = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            raw_frames.append(TF.to_tensor(decoded))
    rgb_frames = torch.stack(raw_frames)
    spatial_frames = torch.stack([TF.normalize(frame, IMAGENET_MEAN, IMAGENET_STD)
                                  for frame in raw_frames])
    return spatial_frames, rgb_frames


def predict_fake_score(
    model: nn.Module,
    crops: list[np.ndarray],
    device: torch.device | str,
) -> float:
    """Return the model's class-1 (FAKE) softmax score for one video."""
    target = torch.device(device)
    spatial, rgb = prepare_crop_views(crops)
    spatial = spatial.unsqueeze(0).to(target)
    rgb = rgb.unsqueeze(0).to(target)
    length = len(crops)
    lengths = torch.tensor([length], dtype=torch.long)
    padding_mask = torch.zeros((1, length), dtype=torch.bool, device=target)
    model.eval()
    with torch.inference_mode():
        logits = model(spatial, rgb, lengths, padding_mask)
        if logits.shape != (1, 2):
            raise ValueError(f"Expected one video prediction with shape (1, 2); got {tuple(logits.shape)}")
        return float(logits.softmax(dim=1)[0, 1].item())


def classify_fake_score(fake_score: float, threshold: float = 0.5) -> str:
    """Apply the documented binary decision threshold."""
    if not 0.0 <= fake_score <= 1.0 or not 0.0 <= threshold <= 1.0:
        raise ValueError("fake_score and threshold must be in [0, 1]")
    return "FAKE" if fake_score >= threshold else "REAL"
