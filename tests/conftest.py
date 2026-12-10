"""Synthetic media fixtures; repository tests do not require user data."""

import csv

import cv2
import numpy as np
import pytest


class SyntheticCapture:
    def __init__(self, frame_count=12):
        self.frame_count = frame_count
        self.position = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, property_id):
        if property_id == cv2.CAP_PROP_FRAME_COUNT:
            return self.frame_count
        return 25.0

    def set(self, _property_id, value):
        self.position = int(value)
        return True

    def read(self):
        frame = np.full((240, 320, 3), self.position, dtype=np.uint8)
        return True, frame

    def release(self):
        self.released = True


@pytest.fixture
def synthetic_video(monkeypatch):
    """Replace the decoder with predictable frames for loader tests."""
    captures = []

    def open_capture(_path):
        capture = SyntheticCapture()
        captures.append(capture)
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", open_capture)
    return captures


def write_minimal_manifest(path, video_path):
    row = {
        "video_path": str(video_path), "label": "0", "manipulation": "original",
        "source_id": "synthetic-source", "split": "train",
    }
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    return path
