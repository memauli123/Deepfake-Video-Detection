"""Compatibility adapter for the authoritative shared face-crop loader."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset

from deepfake_detection.data.manifest import IMAGENET_MEAN, IMAGENET_STD, validate_manifest
from deepfake_detection.data.shared_dataset import SharedFaceCropDataset


class FaceCropVideoDataset(Dataset[tuple[Tensor, Tensor, str]]):
    """Legacy fixed-frame spatial interface backed by shared crop metadata.

    New multi-branch experiments should use :class:`SharedFaceCropDataset`
    with ``collate_shared_videos`` to preserve variable sequence lengths.
    """

    def __init__(self, manifest: Path, crop_index: Path, split: str, frames_per_video: int = 10):
        if frames_per_video < 1:
            raise ValueError("frames_per_video must be positive")
        manifest, crop_index = Path(manifest), Path(crop_index)
        shared = SharedFaceCropDataset(crop_index.parent, split,
                                       manifest_path=manifest, crop_index_path=crop_index)
        self.manifest_video_count = shared.manifest_video_count
        self.excluded_video_count = shared.excluded_video_count
        self.frames_per_video = frames_per_video
        self.records: list[tuple[str, int, list[Path]]] = []
        for video, frames in shared.records:
            self.records.append((video["video_path"], int(video["label"]),
                                 [path for _, _, path in frames]))
        self.shared = shared

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, str]:
        video_path, label, paths = self.records[index]
        if len(paths) >= self.frames_per_video:
            if self.frames_per_video == 1:
                indices = [len(paths) // 2]
            else:
                indices = [round(i * (len(paths) - 1) / (self.frames_per_video - 1))
                           for i in range(self.frames_per_video)]
            chosen = [paths[i] for i in indices]
        else:
            chosen = paths + [paths[-1]] * (self.frames_per_video - len(paths))
        sample = self.shared[index]
        frame_by_path = {path: sample["spatial_frames"][i]
                         for i, (_, _, path) in enumerate(self.shared.records[index][1])}
        frames = torch.stack([frame_by_path[path] for path in chosen])
        return frames, torch.tensor(label, dtype=torch.long), video_path


__all__ = ["FaceCropVideoDataset", "IMAGENET_MEAN", "IMAGENET_STD", "validate_manifest"]
