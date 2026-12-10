"""Shared video-manifest validation and image-normalization constants."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def validate_manifest(path: Path) -> list[dict[str, str]]:
    """Load and validate a source-aware video manifest before model use."""
    required = {"video_path", "label", "source_id", "split"}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Manifest needs columns: {sorted(required)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")

    group_splits: dict[str, set[str]] = defaultdict(set)
    split_labels: dict[str, set[int]] = defaultdict(set)
    video_paths: set[str] = set()
    video_ids: set[str] = set()
    for row in rows:
        video_path = (row.get("video_path") or "").strip()
        source_id = (row.get("source_id") or "").strip()
        split = (row.get("split") or "").strip()
        if not video_path or not source_id or split not in {"train", "validation", "test"}:
            raise ValueError("Manifest has missing video/source IDs or non-final split values")
        if video_path in video_paths:
            raise ValueError(f"Manifest contains duplicate video_path: {video_path}")
        video_paths.add(video_path)
        video_id = (row.get("video_id") or "").strip()
        if video_id:
            if video_id in video_ids:
                raise ValueError(f"Manifest contains duplicate video_id: {video_id}")
            video_ids.add(video_id)
        try:
            label = int(row["label"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Manifest has invalid label for {video_path}: {row.get('label')!r}") from exc
        if label not in (0, 1):
            raise ValueError(f"Expected binary label 0/1 for {video_path}, received {label}")
        row.update(video_path=video_path, source_id=source_id, split=split, label=str(label))
        group_splits[source_id].add(split)
        split_labels[split].add(label)

    crossing = [group for group, splits in group_splits.items() if len(splits) != 1]
    if crossing:
        raise ValueError(f"Source groups cross splits ({len(crossing)} groups)")
    for split in ("train", "validation", "test"):
        if split_labels.get(split) != {0, 1}:
            raise ValueError(f"Split {split!r} must contain both labels; got {split_labels.get(split)}")
    return rows
