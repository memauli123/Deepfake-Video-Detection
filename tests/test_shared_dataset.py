"""Synthetic checks for shared RGB crops and ordered frame metadata."""

import csv
import hashlib

import torch
from PIL import Image

from deepfake_detection.data.face_dataset import FaceCropVideoDataset, IMAGENET_MEAN, IMAGENET_STD
from deepfake_detection.data.shared_dataset import SharedFaceCropDataset


def _video_id(video_path):
    return hashlib.sha256(video_path.encode("utf-8")).hexdigest()[:16]


def _write_shared_fixture(root):
    root.mkdir(parents=True, exist_ok=True)
    manifest_fields = ["video_path", "video_id", "label", "manipulation", "source_id", "split"]
    videos = []
    for split in ("train", "validation", "test"):
        for label in (0, 1):
            video_path = f"{'original' if label == 0 else 'FaceSwap'}/{split}-{label}.mp4"
            videos.append({
                "video_path": video_path,
                "video_id": _video_id(video_path),
                "label": str(label),
                "manipulation": "original" if label == 0 else "FaceSwap",
                "source_id": f"{split}-source-{label}",
                "split": split,
            })
    with (root / "video_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(videos)

    crop_fields = [
        "video_id", "video_path", "label", "manipulation", "source_id", "split",
        "frame_index", "timestamp_ms", "crop_path", "status",
    ]
    crop_rows = []
    for video in videos:
        if video["split"] != "train":
            continue
        for frame_index, color in ((9, (255, 0, 0)), (2, (0, 128, 255))):
            relative_path = f"crops/{video['video_id']}/{frame_index:08d}.jpg"
            target = root / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (224, 224), color).save(target, quality=95)
            crop_rows.append({
                **{key: video[key] for key in ("video_id", "video_path", "label", "manipulation", "source_id", "split")},
                "frame_index": str(frame_index),
                "timestamp_ms": f"{frame_index * 40.0:.1f}",
                "crop_path": relative_path,
                "status": "ok",
            })
    with (root / "crop_index.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=crop_fields)
        writer.writeheader()
        writer.writerows(crop_rows)
    return videos


def test_shared_loader_returns_same_rgb_pixels_and_ordered_metadata(tmp_path):
    videos = _write_shared_fixture(tmp_path / "shared_pilot_dataset")
    dataset = SharedFaceCropDataset(tmp_path / "shared_pilot_dataset", split="train")
    spatial_dataset = FaceCropVideoDataset(
        tmp_path / "shared_pilot_dataset" / "video_manifest.csv",
        tmp_path / "shared_pilot_dataset" / "crop_index.csv",
        split="train",
        frames_per_video=2,
    )

    sample = dataset[0]
    video = next(row for row in videos if row["video_id"] == sample["video_id"])
    assert sample["video_id"] == video["video_id"]
    assert sample["video_path"] == video["video_path"]
    assert sample["source_id"] == video["source_id"]
    assert sample["label"].item() == int(video["label"])
    assert sample["split"] == "train"
    assert sample["frame_indices"].tolist() == [2, 9]
    assert sample["timestamps_ms"].tolist() == [80.0, 360.0]
    assert sample["rgb_frames"].shape == (2, 3, 224, 224)
    assert sample["rgb_frames"].min() >= 0 and sample["rgb_frames"].max() <= 1
    expected_spatial = (sample["rgb_frames"] - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    assert torch.allclose(sample["spatial_frames"], expected_spatial)

    normalized_frames, label, video_path = spatial_dataset[0]
    assert video_path == sample["video_path"]
    assert label.item() == sample["label"].item()
    assert torch.allclose(normalized_frames, sample["spatial_frames"])


def test_shared_loader_rejects_crop_metadata_from_a_different_split(tmp_path):
    root = tmp_path / "shared_pilot_dataset"
    _write_shared_fixture(root)
    crop_index = root / "crop_index.csv"
    with crop_index.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
        fields = rows[0].keys()
    rows[0]["source_id"] = "wrong-source"
    with crop_index.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    try:
        SharedFaceCropDataset(root, split="train")
    except ValueError as exc:
        assert "metadata mismatch" in str(exc)
    else:
        raise AssertionError("Expected stale crop-index metadata to be rejected")
