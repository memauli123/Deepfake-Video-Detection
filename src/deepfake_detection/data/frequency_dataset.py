"""Frequency-branch adapter over the common face-crop cache."""

from pathlib import Path

from torch.utils.data import Dataset

from deepfake_detection.data.shared_dataset import SharedFaceCropDataset
from deepfake_detection.models.frequency import fft_magnitude_spectrum


class FrequencyFaceCropDataset(Dataset[dict[str, object]]):
    """Provide ordered, unnormalized shared RGB crops plus their FFT view."""

    def __init__(self, dataset_dir: Path, split: str):
        self.shared = SharedFaceCropDataset(dataset_dir, split)
        self.manifest_video_count = self.shared.manifest_video_count
        self.excluded_video_count = self.shared.excluded_video_count
        self.split = split

    def __len__(self) -> int:
        return len(self.shared)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.shared[index]
        sample["frequency_spectra"] = fft_magnitude_spectrum(sample["rgb_frames"])
        return sample
