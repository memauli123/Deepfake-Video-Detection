"""Manifest-backed dataset of RetinaFace crops for spatial training."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from deepfake_detection.data.manifest import IMAGENET_MEAN, IMAGENET_STD, validate_manifest


class FaceCropVideoDataset(Dataset[tuple[Tensor, Tensor, str]]):
    """Returns fixed-length ``(T, 3, 224, 224)`` normalized face crops per video.

    ``crop_index.csv`` is emitted by ``prepare_faces.py``. Videos with no
    successful face crops are excluded; short clips are deterministically
    padded by repeating their final crop so default collation stays simple.
    """

    def __init__(self, manifest: Path, crop_index: Path, split: str, frames_per_video: int = 10):
        if frames_per_video < 1:
            raise ValueError("frames_per_video must be positive")
        rows = validate_manifest(manifest)
        selected = {row["video_path"]: row for row in rows if row["split"] == split}
        if not selected:
            raise ValueError(f"No manifest videos for split={split!r}")
        self.manifest_video_count = len(selected)
        crops: dict[str, list[tuple[int, Path]]] = defaultdict(list)
        with crop_index.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if row.get("status") == "ok" and row.get("video_path") in selected:
                    crop_path = Path(row["crop_path"])
                    if not crop_path.is_absolute():
                        crop_path = crop_index.parent / crop_path
                    crops[row["video_path"]].append((int(row["frame_index"]), crop_path))
        self.records = []
        for video_path, row in selected.items():
            crop_paths = [path for _, path in sorted(crops.get(video_path, []))]
            if crop_paths:
                self.records.append((video_path, int(row["label"]), crop_paths))
        if not self.records:
            raise ValueError(f"No successful face crops found for split={split!r}; run prepare_faces.py")
        self.excluded_video_count = self.manifest_video_count - len(self.records)
        self.frames_per_video = frames_per_video

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, str]:
        video_path, label, paths = self.records[index]
        if len(paths) >= self.frames_per_video:
            picks = [round(i * (len(paths) - 1) / (self.frames_per_video - 1))
                     if self.frames_per_video > 1 else len(paths) // 2
                     for i in range(self.frames_per_video)]
            chosen = [paths[i] for i in picks]
        else:
            chosen = paths + [paths[-1]] * (self.frames_per_video - len(paths))
        images = []
        for path in chosen:
            with Image.open(path) as image:
                rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                images.append(TF.normalize(TF.to_tensor(rgb), IMAGENET_MEAN, IMAGENET_STD))
        return torch.stack(images), torch.tensor(label, dtype=torch.long), video_path
