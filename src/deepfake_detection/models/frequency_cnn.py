"""Frequency CNN that emits the branch's 128-dimensional frame feature."""

import torch
from torch import Tensor, nn


class FrequencyCNN(nn.Module):
    FEATURE_DIM = 128

    def __init__(self, output_features: int = 128):
        super().__init__()
        if output_features < 1:
            raise ValueError("output_features must be positive")
        self.output_features = output_features
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, output_features)

    def extract_features(self, spectra: Tensor) -> Tensor:
        if not isinstance(spectra, Tensor):
            raise TypeError("spectra must be a PyTorch tensor")
        if spectra.ndim != 4 or spectra.shape[1] != 3:
            raise ValueError(f"Expected (B, 3, H, W), got {tuple(spectra.shape)}")
        if not spectra.is_floating_point():
            raise TypeError("spectra must be floating point")
        x = self.features(spectra)
        return self.classifier(torch.flatten(x, start_dim=1))

    def forward(self, spectra: Tensor) -> Tensor:
        return self.extract_features(spectra)
