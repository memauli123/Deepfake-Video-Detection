"""Synthetic contract tests for shared spatial/frequency/temporal inputs."""

import csv
import hashlib

import pytest
import torch
from PIL import Image

from deepfake_detection.data.frequency_dataset import FrequencyFaceCropDataset
from deepfake_detection.data.shared_dataset import SharedFaceCropDataset, collate_shared_videos
from deepfake_detection.models.frequency_cnn import FrequencyCNN
from deepfake_detection.models.spatial_cnn import SpatialCNN
from deepfake_detection.models.temporal import TemporalLSTM


def _fixture(root):
    root.mkdir(parents=True)
    videos = []
    for split in ("train", "validation", "test"):
        for label in (0, 1):
            path = f"{'original' if label == 0 else 'FaceSwap'}/{split}-{label}.mp4"
            videos.append({"video_path": path, "video_id": hashlib.sha256(path.encode()).hexdigest()[:16],
                           "label": str(label), "manipulation": "original" if not label else "FaceSwap",
                           "source_id": f"{split}-{label}", "split": split})
    missing_path = "original/train-no-face.mp4"
    videos.append({"video_path": missing_path,
                   "video_id": hashlib.sha256(missing_path.encode()).hexdigest()[:16],
                   "label": "0", "manipulation": "original", "source_id": "train-no-face",
                   "split": "train"})
    with (root / "video_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=videos[0].keys()); writer.writeheader(); writer.writerows(videos)
    fields = ["video_id", "video_path", "label", "manipulation", "source_id", "split",
              "frame_index", "timestamp_ms", "crop_path", "status"]
    crops = []
    for video in videos:
        if video["split"] != "train" or video["source_id"] == "train-no-face":
            continue
        # Different valid lengths test common ordering and padding. The no-face
        # row for the real video must not become a model frame.
        indices = [1, 4] if video["label"] == "0" else [1, 3, 8]
        for index in indices:
            rel = f"crops/{video['video_id']}/{index:08d}.jpg"
            target = root / rel; target.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (224, 224), (20 * index, 40, 160)).save(target)
            crops.append({**video, "frame_index": str(index), "timestamp_ms": str(index * 40),
                          "crop_path": rel, "status": "ok"})
        if video["label"] == "0":
            crops.append({**video, "frame_index": "2", "timestamp_ms": "80", "crop_path": "",
                          "status": "no_face"})
    with (root / "crop_index.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(crops)


def test_frequency_adapter_uses_shared_ids_rgb_and_fft_shapes(tmp_path):
    root = tmp_path / "shared"; _fixture(root)
    spatial = SharedFaceCropDataset(root, "train")
    frequency = FrequencyFaceCropDataset(root, "train")
    assert spatial.excluded_video_count == frequency.excluded_video_count == 1
    assert [spatial[i]["video_id"] for i in range(len(spatial))] == [frequency[i]["video_id"] for i in range(len(frequency))]
    sample = frequency[0]
    assert sample["frame_indices"].tolist() == [1, 4]
    assert sample["rgb_frames"].shape == sample["frequency_spectra"].shape == (2, 3, 224, 224)
    assert sample["rgb_frames"].min() >= 0 and sample["rgb_frames"].max() <= 1
    assert FrequencyCNN().eval().extract_features(sample["frequency_spectra"]).shape == (2, 128)


def test_temporal_packed_lengths_and_mask_match_single_video_runs():
    torch.manual_seed(7)
    model = TemporalLSTM(input_size=640, hidden_size=8, num_layers=1).eval()
    x = torch.randn(2, 4, 640)
    lengths = torch.tensor([2, 4])
    mask = torch.arange(4)[None, :] >= lengths[:, None]
    seq, video = model(x, lengths=lengths, padding_mask=mask)
    one_seq, one_video = model(x[:1, :2])
    assert seq.shape == (2, 4, 16) and video.shape == (2, 16)
    assert torch.equal(seq[0, 2:], torch.zeros_like(seq[0, 2:]))
    assert torch.allclose(seq[0, :2], one_seq[0], atol=1e-6)
    assert torch.allclose(video[0], one_video[0], atol=1e-6)
    with pytest.raises(ValueError, match="right-padding"):
        model(x, padding_mask=torch.tensor([[False, True, False, True], [False] * 4]))


def test_synthetic_end_to_end_shared_crops_through_three_branches(tmp_path):
    root = tmp_path / "shared"; _fixture(root)
    spatial_data = SharedFaceCropDataset(root, "train")
    frequency_data = FrequencyFaceCropDataset(root, "train")
    s = [spatial_data[i] for i in range(len(spatial_data))]
    f = [frequency_data[i] for i in range(len(frequency_data))]
    assert [(x["video_id"], x["label"].item(), x["split"]) for x in s] == [
        (x["video_id"], x["label"].item(), x["split"]) for x in f]
    batch = collate_shared_videos(f)
    valid = ~batch["padding_mask"]
    spatial_model = SpatialCNN(pretrained=False).eval()
    frequency_model = FrequencyCNN().eval()
    with torch.inference_mode():
        spatial_features = spatial_model.extract_features(batch["spatial_frames"][valid])
        frequency_features = frequency_model.extract_features(batch["frequency_spectra"][valid])
        fused = torch.cat((spatial_features, frequency_features), dim=-1)
        fused_padded = fused.new_zeros((*valid.shape, 640)); fused_padded[valid] = fused
        temporal_model = TemporalLSTM(input_size=640, hidden_size=8, num_layers=1).eval()
        seq, video = temporal_model(fused_padded, lengths=batch["lengths"], padding_mask=batch["padding_mask"])
    assert spatial_features.shape == (5, 512)
    assert frequency_features.shape == (5, 128)
    assert seq.shape == (2, 3, 16) and video.shape == (2, 16)
    assert batch["frame_indices"][0, :2].tolist() == [1, 4]
    assert batch["frame_indices"][1, :3].tolist() == [1, 3, 8]
