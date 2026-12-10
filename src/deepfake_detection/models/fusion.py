"""Trainable spatial-frequency-temporal video classifier."""

import torch
from torch import Tensor, nn

from deepfake_detection.models.frequency import fft_magnitude_spectrum
from deepfake_detection.models.frequency_cnn import FrequencyCNN
from deepfake_detection.models.spatial_cnn import SpatialCNN
from deepfake_detection.models.temporal import TemporalLSTM


class SpatialFrequencyTemporalDetector(nn.Module):
    """Fuse shared-crop spatial and FFT features, then classify each video.

    Inputs are padded batches from ``collate_shared_videos``. Spatial frames
    are ImageNet-normalized, RGB frames remain in [0,1], and True mask entries
    identify padding. All branch features for a frame come from the same crop.
    """

    def __init__(self, pretrained_spatial: bool = True,
                 trainable_spatial_stages: tuple[str, ...] = (),
                 temporal_hidden_size: int = 256, temporal_layers: int = 2):
        super().__init__()
        self.spatial = SpatialCNN(pretrained=pretrained_spatial,
                                  trainable_stages=trainable_spatial_stages)
        self.frequency = FrequencyCNN(output_features=128)
        self.temporal = TemporalLSTM(input_size=640, hidden_size=temporal_hidden_size,
                                     num_layers=temporal_layers, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(temporal_hidden_size * 2, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(128, 2),
        )

    def forward(self, spatial_frames: Tensor, rgb_frames: Tensor,
                lengths: Tensor, padding_mask: Tensor) -> Tensor:
        if spatial_frames.ndim != 5 or rgb_frames.ndim != 5:
            raise ValueError("spatial_frames and rgb_frames must have shape (B, T, 3, H, W)")
        if spatial_frames.shape != rgb_frames.shape or spatial_frames.shape[2:] != (3, 224, 224):
            raise ValueError("both frame views must have matching (B, T, 3, 224, 224) shapes")
        batch, steps = spatial_frames.shape[:2]
        if padding_mask.shape != (batch, steps):
            raise ValueError("padding_mask must have shape (B, T)")
        valid = ~padding_mask.to(dtype=torch.bool, device=spatial_frames.device)
        if not valid.any(dim=1).all():
            raise ValueError("every video needs at least one successful crop")

        spatial_valid = self.spatial.extract_features(spatial_frames[valid])
        raw_valid = rgb_frames.to(spatial_frames.device)[valid]
        frequency_valid = self.frequency.extract_features(fft_magnitude_spectrum(raw_valid))
        fused_valid = torch.cat((spatial_valid, frequency_valid), dim=-1)
        fused = fused_valid.new_zeros((batch, steps, 640))
        fused[valid] = fused_valid
        _, video_features = self.temporal(fused, lengths=lengths, padding_mask=padding_mask)
        return self.classifier(video_features)
