"""Unit checks for trusted checkpoint loading and upload inference contracts."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from deepfake_detection.inference import (
    InferenceError,
    classify_fake_score,
    load_fusion_model,
    predict_fake_score,
    prepare_crop_views,
    read_aligned_video_crops,
)
import deepfake_detection.inference as inference_module


class TinyVideoModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.seen_shapes = None

    def forward(self, spatial_frames, rgb_frames, lengths, padding_mask):
        self.seen_shapes = (tuple(spatial_frames.shape), tuple(rgb_frames.shape),
                            tuple(lengths.shape), tuple(padding_mask.shape))
        return torch.stack((self.weight * 0, self.weight * 1)).reshape(1, 2)


def test_checkpoint_loading_is_strict_and_missing_file_is_clear(tmp_path: Path):
    model = TinyVideoModel()
    checkpoint = tmp_path / "tiny.pt"
    torch.save({"model_type": "spatial_frequency_temporal",
                "model_state_dict": model.state_dict()}, checkpoint)
    loaded = load_fusion_model(checkpoint, "cpu", model_factory=lambda _saved: TinyVideoModel())
    assert not loaded.training
    assert torch.equal(loaded.weight, model.weight)
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        load_fusion_model(tmp_path / "missing.pt", "cpu")


def test_crop_views_keep_raw_rgb_and_make_matching_imagenet_view():
    crop = np.zeros((224, 224, 3), dtype=np.uint8)
    crop[:, :, 0] = 220  # red channel verifies RGB ordering
    crop[:, :, 1] = 80
    spatial, rgb = prepare_crop_views([crop])
    assert spatial.shape == rgb.shape == (1, 3, 224, 224)
    assert rgb.min() >= 0 and rgb.max() <= 1
    assert rgb[0, 0].mean() > rgb[0, 2].mean()
    mean = rgb.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = rgb.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    assert torch.allclose(spatial, (rgb - mean) / std)


def test_prediction_uses_one_ordered_video_sequence_and_fake_class_index_one():
    model = TinyVideoModel()
    crops = [np.full((224, 224, 3), i * 30, dtype=np.uint8) for i in (1, 2, 3)]
    score = predict_fake_score(model, crops, "cpu")
    assert model.seen_shapes == ((1, 3, 3, 224, 224), (1, 3, 3, 224, 224), (1,), (1, 3))
    assert score == pytest.approx(torch.softmax(torch.tensor([0.0, 1.0]), dim=0)[1].item())


def test_video_crop_extraction_keeps_uniform_frame_order_and_releases_capture(
    synthetic_video, monkeypatch, tmp_path
):
    monkeypatch.setattr(inference_module, "make_detector", lambda _threshold: object())
    monkeypatch.setattr(
        inference_module,
        "align_face",
        lambda bgr, _detector: np.full((224, 224, 3), int(bgr[0, 0, 0]), dtype=np.uint8),
    )
    crops = read_aligned_video_crops(tmp_path / "synthetic.avi", frames_per_video=5)
    assert [index for index, _ in crops] == [0, 2, 5, 8, 11]
    assert [int(crop[0, 0, 0]) for _, crop in crops] == [0, 2, 5, 8, 11]
    assert synthetic_video[0].released


def test_video_with_no_detected_faces_fails_without_fake_prediction(
    synthetic_video, monkeypatch, tmp_path
):
    monkeypatch.setattr(inference_module, "make_detector", lambda _threshold: object())
    monkeypatch.setattr(inference_module, "align_face", lambda _bgr, _detector: None)
    with pytest.raises(InferenceError, match="did not find a usable face"):
        read_aligned_video_crops(tmp_path / "no-face.avi", frames_per_video=3)
    assert synthetic_video[0].released


@pytest.mark.parametrize(("score", "threshold", "expected"), [
    (0.50, 0.50, "FAKE"),
    (0.49, 0.50, "REAL"),
    (0.90, 0.75, "FAKE"),
])
def test_threshold_decision(score, threshold, expected):
    assert classify_fake_score(score, threshold) == expected
