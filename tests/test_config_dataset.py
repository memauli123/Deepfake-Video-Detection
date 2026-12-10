
import json

from deepfake_detection.data.dataset import (
    create_dataset_from_config
)
from conftest import write_minimal_manifest


def test_config_dataset(synthetic_video, tmp_path):
    manifest = write_minimal_manifest(tmp_path / "manifest.csv", tmp_path / "synthetic.avi")
    config = {
        "dataset": {"manifest": str(manifest), "frames_per_video": 10, "image_size": 224},
        "labels": {"real": 0, "fake": 1}, "model": {}, "training": {},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    dataset = create_dataset_from_config(split="train", config_path=config_path)

    frames, label = dataset[0]

    print("Config-based dataset test passed!")
    print("Number of videos:", len(dataset))
    print("Frames shape:", frames.shape)
    print("Label:", label.item())

    assert frames.shape == (10, 3, 224, 224)


if __name__ == "__main__":
    test_config_dataset()
