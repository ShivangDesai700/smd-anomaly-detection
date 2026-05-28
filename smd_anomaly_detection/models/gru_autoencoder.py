"""
models/gru_autoencoder.py
=========================
GRU-based Sequence-to-Sequence Autoencoder for unsupervised anomaly detection.

Architecture mirrors the LSTM version but uses GRU cells (no cell state c_t),
making it slightly lighter-weight with comparable capacity.

Input  shape: (batch, window_size, num_features)
Output shape: (batch, window_size, num_features)
"""

import torch
import torch.nn as nn


class GRUEncoder(nn.Module):
    """
    GRU Encoder: compresses an input sequence into a latent hidden state.
    """

    def __init__(self,
                 input_size: int,
                 hidden_size: int,
                 num_layers: int,
                 dropout: float = 0.0):
        """
        Args:
            input_size : Number of input features per timestep.
            hidden_size: Number of hidden units in each GRU layer.
            num_layers : Number of stacked GRU layers.
            dropout    : Dropout between layers (applied if num_layers > 1).
        """
        super(GRUEncoder, self).__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

    def forward(self, x):
        """
        Args:
            x: Tensor (batch, window_size, input_size)

        Returns:
            h_n: Tensor (num_layers, batch, hidden_size) — final hidden state.
        """
        _, h_n = self.gru(x)
        return h_n


class GRUDecoder(nn.Module):
    """
    GRU Decoder: reconstructs the full sequence from the encoder's hidden state.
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
            window_size : Sequence length to reconstruct.
            dropout     : Dropout between GRU layers.
        """
        super(GRUDecoder, self).__init__()
        self.window_size = window_size

        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, h_n):
        """
        Args:
            h_n: Tensor (num_layers, batch, hidden_size) from the encoder.

        Returns:
            reconstruction: Tensor (batch, window_size, output_size)
        """
        batch_size = h_n.shape[1]

        # Use top-layer hidden state as repeated decoder input
        decoder_input = h_n[-1].unsqueeze(1).repeat(1, self.window_size, 1)
        # shape: (batch, window_size, hidden_size)

        outputs, _ = self.gru(decoder_input, h_n)
        # outputs shape: (batch, window_size, hidden_size)

        reconstruction = self.output_layer(outputs)
        # shape: (batch, window_size, output_size)

        return reconstruction


class GRUAutoencoder(nn.Module):
    """
    Full GRU Sequence-to-Sequence Autoencoder.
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
            hidden_size: Latent dimension.
            num_layers : Number of stacked GRU layers.
            window_size: Length of the time window.
            dropout    : Dropout probability (effective if num_layers > 1).
        """
        super(GRUAutoencoder, self).__init__()

        self.encoder = GRUEncoder(input_size, hidden_size, num_layers, dropout)
        self.decoder = GRUDecoder(hidden_size, input_size, num_layers,
                                  window_size, dropout)

    def forward(self, x):
        """
        Args:
            x: Tensor (batch, window_size, input_size)

        Returns:
            x_hat: Tensor (batch, window_size, input_size)
        """
        h_n  = self.encoder(x)
        x_hat = self.decoder(h_n)
        return x_hat
