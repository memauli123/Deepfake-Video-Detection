"""Mask-aware temporal BiLSTM over frame-level fused features."""

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class TemporalLSTM(nn.Module):
    """Bidirectional LSTM accepting padded ``(B, T, D)`` sequences.

    ``padding_mask`` follows PyTorch key-padding convention: True marks a
    padded frame. Valid frames must be left-aligned/right-padded. The returned
    sequence tensor is zero at padded positions; video features use the true
    final forward/backward states from packed sequences.
    """

    def __init__(self, input_size: int = 640, hidden_size: int = 256,
                 num_layers: int = 2, bidirectional: bool = True, dropout: float = 0.2):
        super().__init__()
        if input_size < 1 or hidden_size < 1 or num_layers < 1:
            raise ValueError("input_size, hidden_size and num_layers must be positive")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                            batch_first=True, bidirectional=bidirectional,
                            dropout=dropout if num_layers > 1 else 0.0)

    def forward(self, features: Tensor, lengths: Tensor | None = None,
                padding_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if features.ndim != 3 or features.shape[-1] != self.input_size:
            raise ValueError(f"Expected (B, T, {self.input_size}), got {tuple(features.shape)}")
        batch, steps, _ = features.shape
        if batch < 1 or steps < 1:
            raise ValueError("batch and sequence dimensions must be non-empty")
        if padding_mask is not None:
            if padding_mask.shape != (batch, steps) or padding_mask.dtype != torch.bool:
                raise ValueError("padding_mask must be boolean with shape (B, T)")
            inferred = (~padding_mask).sum(dim=1)
            expected = torch.arange(steps, device=features.device)[None, :] >= inferred[:, None]
            if not torch.equal(expected, padding_mask.to(features.device)):
                raise ValueError("only right-padding is supported; valid frames must be contiguous")
            if lengths is not None and not torch.equal(lengths.to(inferred.device), inferred):
                raise ValueError("lengths and padding_mask disagree")
            lengths = inferred
        if lengths is None:
            lengths = torch.full((batch,), steps, dtype=torch.long, device=features.device)
        else:
            lengths = torch.as_tensor(lengths, dtype=torch.long, device=features.device)
        if lengths.shape != (batch,) or (lengths < 1).any() or (lengths > steps).any():
            raise ValueError("lengths must have shape (B,) with values in [1, T]")
        packed = pack_padded_sequence(features, lengths.detach().cpu(), batch_first=True,
                                      enforce_sorted=False)
        packed_output, (hidden, _) = self.lstm(packed)
        sequence, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=steps)
        hidden = hidden.view(self.num_layers, self.num_directions, batch, self.hidden_size)[-1]
        video = (torch.cat((hidden[0], hidden[1]), dim=-1) if self.bidirectional else hidden[0])
        return sequence, video
