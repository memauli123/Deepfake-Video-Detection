"""Frequency-domain transforms for RGB face crops."""

import torch
from torch import Tensor


def fft_magnitude_spectrum(images: Tensor) -> Tensor:
    """Return centered log-magnitude FFT spectra for ``(B, C, H, W)`` RGB.

    Input pixels must be floating point in [0, 1], decoded from the shared
    crop cache before any ImageNet normalization.
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected (B, 3, H, W), got {tuple(images.shape)}")
    if not images.is_floating_point():
        raise TypeError("images must be floating point")
    if not torch.isfinite(images).all():
        raise ValueError("images contain non-finite values")
    if images.numel() and (images.min() < 0 or images.max() > 1):
        raise ValueError("frequency inputs must be RGB pixels in [0, 1]")
    spectrum = torch.fft.fft2(images, dim=(-2, -1))
    spectrum = torch.fft.fftshift(spectrum, dim=(-2, -1))
    return torch.log1p(spectrum.abs())
