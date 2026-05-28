"""
models/lstm_autoencoder.py
==========================
LSTM-based Sequence-to-Sequence Autoencoder for unsupervised anomaly detection.

Architecture:
  Encoder : LSTM  — compresses the input window into a latent vector.
  Decoder : LSTM  — reconstructs the full window from the latent vector.

Input  shape: (batch, window_size, num_features)
Output shape: (batch, window_size, num_features)
"""

import torch
import torch.nn as nn


class LSTMEncoder(nn.Module):
    """
    LSTM Encoder: maps an input sequence to a fixed-size latent representation.
    """

    def __init__(self,
                 input_size: int,
                 hidden_size: int,
                 num_layers: int,
                 dropout: float = 0.0):
        """
        Args:
            input_size : Number of input features per timestep.
            hidden_size: Number of hidden units in each LSTM layer.
            num_layers : Number of stacked LSTM layers.
            dropout    : Dropout between LSTM layers (applied if num_layers > 1).
        """
        super(LSTMEncoder, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,           # input shape: (batch, seq, features)
            dropout=dropout if num_layers > 1 else 0.0
        )

    def forward(self, x):
        """
        Args:
            x: Tensor (batch, window_size, input_size)

        Returns:
            hidden : Tuple of (h_n, c_n), each (num_layers, batch, hidden_size).
                     We pass this to the decoder as its initial state.
        """
        _, hidden = self.lstm(x)        # we only need the final hidden state
        return hidden


class LSTMDecoder(nn.Module):
    """
    LSTM Decoder: reconstructs the sequence from the encoder's hidden state.

    The decoder is fed a repeated copy of the last encoder hidden state at
    every timestep so it can learn to reconstruct the full window length.
    """

    def __init__(self,
                 hidden_size: int,
                 output_size: int,
                 num_layers: int,
                 window_size: int,
                 dropout: float = 0.0):
        """
        Args:
            hidden_size : Must match encoder's hidden_size.
            output_size : Number of output features (= input_size of encoder).
            num_layers  : Must match encoder's num_layers.
            window_size : Length of the sequence to reconstruct.
            dropout     : Dropout between LSTM layers.
        """
        super(LSTMDecoder, self).__init__()
        self.window_size = window_size

        self.lstm = nn.LSTM(
            input_size=hidden_size,     # input at each step is the latent vector
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        # Project LSTM outputs to feature space
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, hidden):
        """
        Args:
            hidden: Tuple (h_n, c_n) from encoder, each (num_layers, batch, hidden_size).

        Returns:
            reconstruction: Tensor (batch, window_size, output_size)
        """
        h_n, _ = hidden
        batch_size = h_n.shape[1]

        # Use the top-layer hidden state as the repeated input at every timestep
        # h_n[-1] shape: (batch, hidden_size)
        decoder_input = h_n[-1].unsqueeze(1).repeat(1, self.window_size, 1)
        # shape: (batch, window_size, hidden_size)

        outputs, _ = self.lstm(decoder_input, hidden)
        # outputs shape: (batch, window_size, hidden_size)

        reconstruction = self.output_layer(outputs)
        # shape: (batch, window_size, output_size)

        return reconstruction


class LSTMAutoencoder(nn.Module):
    """
    Full LSTM Sequence-to-Sequence Autoencoder.
    """

    def __init__(self,
                 input_size: int,
                 hidden_size: int,
                 num_layers: int,
                 window_size: int,
                 dropout: float = 0.0):
        """
        Args:
            input_size : Number of input/output features (38 for SMD).
            hidden_size: Latent dimension of LSTM hidden state.
            num_layers : Number of stacked LSTM layers.
            window_size: Length of the time window.
            dropout    : Dropout probability (effective if num_layers > 1).
        """
        super(LSTMAutoencoder, self).__init__()

        self.encoder = LSTMEncoder(input_size, hidden_size, num_layers, dropout)
        self.decoder = LSTMDecoder(hidden_size, input_size, num_layers,
                                   window_size, dropout)

    def forward(self, x):
        """
        Args:
            x: Tensor (batch, window_size, input_size)

        Returns:
            x_hat: Tensor (batch, window_size, input_size) — reconstructed window.
        """
        hidden = self.encoder(x)
        x_hat  = self.decoder(hidden)
        return x_hat
