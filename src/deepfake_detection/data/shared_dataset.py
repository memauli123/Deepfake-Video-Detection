"""Read one saved face-crop cache consistently for spatial, frequency, and temporal work."""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from deepfake_detection.data.manifest import IMAGENET_MEAN, IMAGENET_STD, validate_manifest


def stable_video_id(video_path: str) -> str:
    """Match the deterministic ID used by ``create_pilot_manifest.py``."""
    canonical_path = video_path.strip().replace("\\", "/")
    return hashlib.sha256(canonical_path.encode("utf-8")).hexdigest()[:16]


class SharedFaceCropDataset(Dataset[dict[str, object]]):
    """Yield one video's ordered shared RGB crops and both branch input views.

    ``rgb_frames`` remain unnormalized in [0, 1] for the FFT branch.
    ``spatial_frames`` are an ImageNet-normalized view of those exact same
    decoded RGB pixels. Frames are returned in ascending source-frame order;
    failed detections are omitted, while their frame indices remain visible as
    gaps in ``frame_indices`` and ``timestamps_ms``.

    Successful crop paths are resolved relative to the shared dataset folder,
    so the folder can move between Kaggle notebooks or be attached from a
    versioned Kaggle notebook output without rewriting the crop index.
    """

    def __init__(self, dataset_dir: Path, split: str, *, manifest_path: Path | None = None,
                 crop_index_path: Path | None = None):
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be train, validation, or test")
        self.dataset_dir = Path(dataset_dir)
        self.manifest_path = Path(manifest_path) if manifest_path else self.dataset_dir / "video_manifest.csv"
        self.crop_index_path = Path(crop_index_path) if crop_index_path else self.dataset_dir / "crop_index.csv"
        if not self.manifest_path.is_file() or not self.crop_index_path.is_file():
            raise FileNotFoundError(
                "Shared dataset must contain video_manifest.csv and crop_index.csv: "
                f"{self.dataset_dir}"
            )

        manifest_rows = validate_manifest(self.manifest_path)
        by_id: dict[str, dict[str, str]] = {}
        for row in manifest_rows:
            video_id = (row.get("video_id") or "").strip() or stable_video_id(row["video_path"])
            if video_id in by_id:
                raise ValueError(f"Duplicate video_id in video manifest: {video_id}")
            normalized = dict(row)
            normalized["video_id"] = video_id
            by_id[video_id] = normalized

        selected = {video_id: row for video_id, row in by_id.items() if row["split"] == split}
        self.manifest_video_count = len(selected)
        if not selected:
            raise ValueError(f"No manifest videos for split={split!r}")

        crops: dict[str, list[dict[str, str]]] = defaultdict(list)
        with self.crop_index_path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise ValueError("crop_index.csv has no header row")
            required_crop_fields = {"video_id", "video_path", "frame_index", "timestamp_ms", "crop_path", "status"}
            missing = required_crop_fields - set(reader.fieldnames)
            if missing:
                raise ValueError(f"crop_index.csv is missing columns: {sorted(missing)}")
            for crop_row in reader:
                video_id = (crop_row.get("video_id") or "").strip()
                if crop_row.get("status") != "ok" or video_id not in selected:
                    continue
                video = selected[video_id]
                for field in ("video_path", "source_id", "split", "label"):
                    if crop_row.get(field) != video.get(field):
                        raise ValueError(
                            f"crop_index metadata mismatch for {video_id}: field {field!r} "
                            f"does not match video_manifest.csv"
                        )
                crops[video_id].append(crop_row)

        self.records: list[tuple[dict[str, str], list[tuple[int, float, Path]]]] = []
        for video_id, video in selected.items():
            frames: list[tuple[int, float, Path]] = []
            seen_indices: set[int] = set()
            for crop in crops.get(video_id, []):
                try:
                    frame_index = int(crop["frame_index"])
                    timestamp_ms = float(crop["timestamp_ms"])
                except ValueError as exc:
                    raise ValueError(f"Invalid frame metadata for video_id={video_id}") from exc
                if frame_index < 0:
                    raise ValueError(f"Successful crop has negative frame_index for {video_id}")
                if frame_index in seen_indices:
                    raise ValueError(f"Duplicate crop frame_index={frame_index} for video_id={video_id}")
                seen_indices.add(frame_index)
                crop_path = Path(crop["crop_path"])
                if not crop_path.is_absolute():
                    crop_path = self.dataset_dir / crop_path
                if not crop_path.is_file():
                    raise FileNotFoundError(f"Crop file missing for video_id={video_id}: {crop_path}")
                frames.append((frame_index, timestamp_ms, crop_path))
            if frames:
                frames.sort(key=lambda item: item[0])
                self.records.append((video, frames))

        if not self.records:
            raise ValueError(f"No successful face crops for split={split!r}")
        self.excluded_video_count = self.manifest_video_count - len(self.records)
        self.split = split

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        video, frames = self.records[index]
        rgb_tensors: list[Tensor] = []
        for _, _, path in frames:
            with Image.open(path) as image:
                rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                pixels = np.asarray(rgb, dtype=np.uint8).copy()
            tensor = torch.from_numpy(pixels).permute(2, 0, 1).to(torch.float32).div_(255.0)
            rgb_tensors.append(tensor)
        rgb_frames = torch.stack(rgb_tensors)
        mean = rgb_frames.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = rgb_frames.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
        spatial_frames = (rgb_frames - mean) / std
        return {
            "video_id": video["video_id"],
            "video_path": video["video_path"],
            "source_id": video["source_id"],
            "label": torch.tensor(int(video["label"]), dtype=torch.long),
            "manipulation": video.get("manipulation", ""),
            "split": video["split"],
            "frame_indices": torch.tensor([item[0] for item in frames], dtype=torch.long),
            "timestamps_ms": torch.tensor([item[1] for item in frames], dtype=torch.float32),
            "rgb_frames": rgb_frames,
            "spatial_frames": spatial_frames,
        }


def collate_shared_videos(samples: list[dict[str, object]]) -> dict[str, object]:
    """Right-pad video frame tensors and mark padding with a True mask value."""
    if not samples:
        raise ValueError("cannot collate an empty video batch")
    lengths = torch.tensor([len(sample["frame_indices"]) for sample in samples], dtype=torch.long)
    if (lengths <= 0).any():
        raise ValueError("every collated video must have at least one successful crop")
    max_frames = int(lengths.max())
    batch: dict[str, object] = {
        "video_id": [sample["video_id"] for sample in samples],
        "video_path": [sample["video_path"] for sample in samples],
        "source_id": [sample["source_id"] for sample in samples],
        "manipulation": [sample["manipulation"] for sample in samples],
        "split": [sample["split"] for sample in samples],
        "label": torch.stack([sample["label"] for sample in samples]),
        "lengths": lengths,
        "padding_mask": torch.arange(max_frames).unsqueeze(0) >= lengths.unsqueeze(1),
    }
    for key, pad_value in (("rgb_frames", 0.0), ("spatial_frames", 0.0),
                           ("frequency_spectra", 0.0),
                           ("frame_indices", -1), ("timestamps_ms", -1.0)):
        if key not in samples[0]:
            continue
        shape = (len(samples), max_frames, *samples[0][key].shape[1:])
        padded = samples[0][key].new_full(shape, pad_value)
        for row, sample in enumerate(samples):
            count = int(lengths[row])
            padded[row, :count] = sample[key]
        batch[key] = padded
    return batch
