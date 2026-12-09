
import torch
import torch.nn as nn


class TemporalLSTM(nn.Module):
    """
    LSTM-based temporal feature extractor.

    Input:
        (B, T, input_size)

    Outputs:
        sequence_output: (B, T, hidden_size * directions)
        video_features:  (B, hidden_size * directions)
    """

    def __init__(
        self,
        input_size=640,
        hidden_size=256,
        num_layers=2,
        bidirectional=True,
        dropout=0.2
    ):
        super().__init__()

        if input_size <= 0:
            raise ValueError("input_size must be positive")

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")

        if num_layers <= 0:
            raise ValueError("num_layers must be positive")

        if not 0 <= dropout < 1:
            raise ValueError("dropout must be between 0 and 1")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0
        )

    def forward(self, features):
        """
        Args:
            features: Tensor of shape (B, T, input_size)

        Returns:
            sequence_output:
                LSTM output for every frame.

            video_features:
                Final video-level temporal representation.
        """

        if not isinstance(features, torch.Tensor):
            raise TypeError("features must be a PyTorch tensor")

        if features.ndim != 3:
            raise ValueError(
                "Expected input shape (B, T, input_size), "
                f"received {tuple(features.shape)}"
            )

        if not features.is_floating_point():
            raise TypeError("features must contain floating-point values")

        if features.shape[1] == 0:
            raise ValueError("The frame sequence cannot be empty")

        if features.shape[2] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} features per frame, "
                f"received {features.shape[2]}"
            )

        # Process the sequence through the LSTM.
        sequence_output, (hidden_state, cell_state) = self.lstm(
            features
        )

        # Get the final layer's hidden states.
        if self.bidirectional:
            forward_hidden = hidden_state[-2]
            backward_hidden = hidden_state[-1]

            video_features = torch.cat(
                (forward_hidden, backward_hidden),
                dim=1
            )
        else:
            video_features = hidden_state[-1]

        return sequence_output, video_features
