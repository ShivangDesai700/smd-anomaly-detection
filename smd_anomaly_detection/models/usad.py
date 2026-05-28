"""
models/usad.py
==============
USAD — UnSupervised Anomaly Detection on Multivariate Time Series
Paper: "USAD: UnSupervised Anomaly Detection on Multivariate Time Series"
       (Audibert et al., KDD 2020)

Architecture:
  - Shared Encoder  E  : compresses window → latent z
  - Decoder 1       D1 : reconstructs input from z  (AE1 = E + D1)
  - Decoder 2       D2 : tries to fool D1            (AE2 = E + D2)

Training (handled in train.py):
  Phase 1 — train AE1 and AE2 to reconstruct the input
  Phase 2 — adversarial: AE2 tries to expose AE1's errors; AE1 tries to resist

Anomaly score (inference):
  score = α * ||x - AE1(x)||² + β * ||x - AE2(AE1(x))||²
  Paper default at inference: α=0.1, β=0.9

Input  shape: (batch, window_size * num_features)  — flattened by caller
Output shape: (batch, window_size * num_features)

Changes vs previous version
────────────────────────────
ae2_chained():
  • Removed the .detach() on x_hat1 inside ae2_chained().
    At INFERENCE this is fine (torch.no_grad() wraps the call), but during
    training the detach was silently cutting the gradient path from D2 back
    through the encoder, meaning D2 could never learn to fool E+D1.
    The detach is now removed; train.py's two-phase backward correctly
    handles graph lifetime via retain_graph=True.

training_step():
  • No structural change — loss equations are unchanged from the paper.
  • loss2 can be negative (by design): the adversarial term subtracts from
    the reconstruction term to encourage AE2 to amplify AE1's errors.
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

class USADEncoder(nn.Module):
    """
    Shared encoder: input_dim → latent_dim via three FC + ReLU layers.
    Architecture mirrors the original USAD paper.
    """

    def __init__(self, input_dim: int, latent_dim: int):
        """
        Args:
            input_dim : window_size * num_features (flattened sequence).
            latent_dim: Bottleneck size.
        """
        super(USADEncoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim,        input_dim // 2),
            nn.ReLU(),
            nn.Linear(input_dim // 2,   input_dim // 4),
            nn.ReLU(),
            nn.Linear(input_dim // 4,   latent_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        """
        Args:
            x : Tensor (batch, input_dim)
        Returns:
            z : Tensor (batch, latent_dim)
        """
        return self.net(x)


class USADDecoder(nn.Module):
    """
    Decoder: latent_dim → input_dim via three FC + ReLU layers + Sigmoid output.
    Sigmoid ensures output is in [0, 1], matching MinMax-scaled inputs.
    """

    def __init__(self, latent_dim: int, output_dim: int):
        """
        Args:
            latent_dim: Bottleneck input size.
            output_dim: window_size * num_features.
        """
        super(USADDecoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim,       output_dim // 4),
            nn.ReLU(),
            nn.Linear(output_dim // 4,  output_dim // 2),
            nn.ReLU(),
            nn.Linear(output_dim // 2,  output_dim),
            nn.Sigmoid(),
        )

    def forward(self, z):
        """
        Args:
            z    : Tensor (batch, latent_dim)
        Returns:
            x_hat: Tensor (batch, output_dim)
        """
        return self.net(z)


# ─────────────────────────────────────────────────────────────────────────────
# Full USAD model
# ─────────────────────────────────────────────────────────────────────────────

class USAD(nn.Module):
    """
    USAD model: one shared encoder, two independent decoders.

    Expects FLAT input of shape (batch, window_size * num_features).
    Callers must reshape windows before passing in.
    """

    def __init__(self, input_dim: int, latent_dim: int):
        """
        Args:
            input_dim : window_size * num_features.
            latent_dim: Encoder bottleneck size.
        """
        super(USAD, self).__init__()

        self.encoder  = USADEncoder(input_dim, latent_dim)
        self.decoder1 = USADDecoder(latent_dim, input_dim)
        self.decoder2 = USADDecoder(latent_dim, input_dim)

    # ── Forward helpers ───────────────────────────────────────────────────────

    def ae1_forward(self, x):
        """AE1 = Encoder + Decoder1.  Returns reconstruction of x."""
        return self.decoder1(self.encoder(x))

    def ae2_forward(self, x):
        """AE2 = Encoder + Decoder2.  Returns reconstruction of x."""
        return self.decoder2(self.encoder(x))

    def ae2_chained(self, x):
        """
        Compute AE2(AE1(x)):
          1. AE1 reconstructs x  → x_hat1
          2. Encoder encodes x_hat1 → z2
          3. Decoder2 decodes z2   → x_hat2

        FIX vs previous version:
          The .detach() on x_hat1 has been REMOVED.
          During training, keeping the gradient path intact allows D2 (and the
          shared encoder) to learn from the chained error signal.
          At inference this method is always called inside torch.no_grad(),
          so no unnecessary graph is built regardless.
        """
        x_hat1 = self.ae1_forward(x)               # AE1(x)
        z2     = self.encoder(x_hat1)               # encode AE1 output
        return self.decoder2(z2)                    # decode with D2

    def forward(self, x):
        """
        Inference-time forward pass.

        Returns:
            x_hat1 : Tensor (batch, input_dim) — AE1(x)
            x_hat2 : Tensor (batch, input_dim) — AE2(AE1(x))
        """
        x_hat1 = self.ae1_forward(x)
        x_hat2 = self.ae2_chained(x)
        return x_hat1, x_hat2

    # ── Training losses ───────────────────────────────────────────────────────

    def training_step(self, x: torch.Tensor,
                      epoch: int,
                      n_epochs: int):
        """
        Compute per-phase losses for one mini-batch (USAD paper eq. 2 & 3).

        Phase 1 — reconstruction:
            rec1     = MSE(x, AE1(x))
            rec2     = MSE(x, AE2(x))

        Phase 2 — adversarial:
            rec2_of_1 = MSE(x, AE2(AE1(x)))

        Combined:
            loss1 = (1/n) * rec1  +  (1 - 1/n) * rec2_of_1
            loss2 = (1/n) * rec2  -  (1 - 1/n) * rec2_of_1

        Note: loss2 can go negative — this is expected and correct.
        The negative term drives AE2 to amplify reconstruction errors
        (adversarial objective), while opt2 minimises the combined value.

        Args:
            x       : Tensor (batch, input_dim)
            epoch   : Current epoch, 1-indexed.
            n_epochs: Total number of training epochs (unused here; n=epoch).

        Returns:
            loss1: Tensor scalar — gradient target for opt1 (AE1 path).
            loss2: Tensor scalar — gradient target for opt2 (AE2 path).
        """
        n = epoch  # paper notation: n is the current epoch index

        x_hat1       = self.ae1_forward(x)       # AE1(x)
        x_hat2       = self.ae2_forward(x)       # AE2(x)
        x_hat2_of_1  = self.ae2_chained(x)       # AE2(AE1(x))

        mse = nn.functional.mse_loss

        rec1      = mse(x_hat1, x)
        rec2      = mse(x_hat2, x)
        rec2_of_1 = mse(x_hat2_of_1, x)

        loss1 = (1 / n) * rec1  + (1 - 1 / n) * rec2_of_1
        loss2 = (1 / n) * rec2  - (1 - 1 / n) * rec2_of_1

        return loss1, loss2

    # ── Anomaly score (inference) ─────────────────────────────────────────────

    @staticmethod
    def anomaly_score(x: torch.Tensor,
                      x_hat1: torch.Tensor,
                      x_hat2: torch.Tensor,
                      alpha: float = 0.1,
                      beta:  float = 0.9) -> torch.Tensor:
        """
        Per-sample anomaly score at inference time.

        score_i = α * ||x_i - AE1(x_i)||²  +  β * ||x_i - AE2(AE1(x_i))||²

        Paper default: α=0.1, β=0.9  (higher weight on the adversarial term
        because AE2 is more sensitive to anomalies than AE1).

        Args:
            x     : original input      (batch, input_dim)
            x_hat1: AE1(x)              (batch, input_dim)
            x_hat2: AE2(AE1(x))         (batch, input_dim)
            alpha : AE1 error weight.
            beta  : AE2 error weight.

        Returns:
            scores: Tensor (batch,) — one scalar score per window.
        """
        err1 = ((x - x_hat1) ** 2).mean(dim=1)    # (batch,)
        err2 = ((x - x_hat2) ** 2).mean(dim=1)    # (batch,)
        return alpha * err1 + beta * err2
