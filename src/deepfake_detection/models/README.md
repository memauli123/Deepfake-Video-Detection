# Model implementations

The model code lives in this package:

| File | Role | Interface |
| --- | --- | --- |
| [spatial_cnn.py](spatial_cnn.py) | ResNet-18 face encoder and spatial-only classifier | 224 x 224 RGB frame to 512 features; optional two-class frame logits |
| [frequency.py](frequency.py) | 2-D FFT magnitude transform | RGB [0,1] crop to log-magnitude spectrum |
| [frequency_cnn.py](frequency_cnn.py) | CNN projection over the spectrum | Spectrum to 128 features |
| [temporal.py](temporal.py) | Bidirectional LSTM with variable-length sequence handling | Ordered 640-D sequence to 512-D video representation |
| [fusion.py](fusion.py) | Spatial-frequency-temporal classifier | 512 + 128 features per frame to sequence model to two video logits |

Spatial and frequency inputs originate from the same aligned face crop. Spatial RGB is ImageNet-normalized; FFT input remains in [0,1]. Padding positions are masked and sequence lengths are respected by the temporal model.

These modules implement model computation; data preparation and training entry points live in the data package and the parent package. A defined model interface is not evidence of measured branch performance: trained checkpoints and raw run artifacts are not in this checkout.
