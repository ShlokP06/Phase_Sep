"""Three-branch physics-informed Csat predictor.

Architecture:
  PhysicsEncoder  (12 scalars → 64-dim)
  ESMEncoder      (1280 → 64-dim)
  AF3 branch      (af3_dim → 64-dim)
  Fusion MLP: 192 → 128 → 64 → 1

Loss = MSE + λ_mono × monotonicity_penalty
  monotonicity_penalty = relu(pearson_r(pred, N))
  enforces: longer chain → lower Csat within each batch.

Uncertainty: MC Dropout — call predict_with_uncertainty(physics, esm, af3, k=20)
to obtain (mean, std) over k stochastic forward passes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.features.physics_features import PHYSICS_DIM   # 12


class PhysicsEncoder(nn.Module):
    """Project physics feature vector → 64-dim.

    Physics feature index 0 is chain length N (see FEATURE_NAMES in physics_features.py).
    BatchNorm1d normalises features that span different numerical scales.
    """

    def __init__(self, physics_dim: int = PHYSICS_DIM, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(physics_dim),
            nn.Linear(physics_dim, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)   # (B, out_dim)


class ESMEncoder(nn.Module):
    """Project mean-pooled ESM-2 embedding → 64-dim."""

    def __init__(self, esm_dim: int = 1280, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(esm_dim),
            nn.Linear(esm_dim, out_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)   # (B, out_dim)


class CsatPredictor(nn.Module):
    """Three-branch predictor: physics + ESM-2 + AF3 trunk → log10(Csat µM).

    Args:
        physics_dim:  number of physics features (default PHYSICS_DIM = 12)
        esm_dim:      ESM-2 embedding dim (default 1280)
        af3_dim:      output dim from AF3EmbeddingEncoder (default 64)
        hidden_dim:   fusion MLP hidden width (default 128)
        dropout:      Dropout rate — active in training and MC Dropout inference
        lambda_mono:  weight of monotonicity penalty in loss (default 0.1)
    """

    def __init__(
        self,
        physics_dim: int = PHYSICS_DIM,
        esm_dim:     int = 1280,
        af3_dim:     int = 64,
        hidden_dim:  int = 128,
        dropout:     float = 0.2,
        lambda_mono: float = 0.1,
    ) -> None:
        super().__init__()
        self.lambda_mono = lambda_mono

        self.physics_encoder = PhysicsEncoder(physics_dim, out_dim=64)
        self.esm_encoder     = ESMEncoder(esm_dim, out_dim=64)
        self.af3_proj = nn.Sequential(
            nn.LayerNorm(af3_dim),
            nn.Linear(af3_dim, 64),
            nn.ReLU(),
        )

        fused = 64 * 3   # 192
        self.fusion = nn.Sequential(
            nn.Linear(fused, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        physics:       torch.Tensor,            # (B, 12)
        esm_embedding: torch.Tensor | None,     # (B, 1280) or None
        af3_vec:       torch.Tensor | None,     # (B, af3_dim) or None
    ) -> torch.Tensor:
        """Returns (B, 1) predicted log10(Csat µM)."""
        B = physics.shape[0]
        device = physics.device

        p = self.physics_encoder(physics)

        e = self.esm_encoder(esm_embedding) if esm_embedding is not None \
            else torch.zeros(B, 64, device=device)

        a = self.af3_proj(af3_vec) if af3_vec is not None \
            else torch.zeros(B, 64, device=device)

        return self.fusion(torch.cat([p, e, a], dim=-1))   # (B, 1)

    def loss(
        self,
        pred:    torch.Tensor,   # (B, 1)
        target:  torch.Tensor,   # (B,)
        physics: torch.Tensor,   # (B, 12) — index 0 is N
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """MSE + batch-level monotonicity penalty on chain length.

        Penalises positive Pearson r between predictions and N within a batch,
        which directly enforces "longer chain → lower predicted Csat".
        """
        mse          = F.mse_loss(pred.squeeze(1), target)
        N_batch      = physics[:, 0].detach()
        mono_penalty = _batch_pearsonr_penalty(pred.squeeze(1), N_batch)
        total        = mse + self.lambda_mono * mono_penalty
        return total, {
            "mse":          mse.item(),
            "mono_penalty": mono_penalty.item(),
            "loss":         total.item(),
        }

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        physics:       torch.Tensor,
        esm_embedding: torch.Tensor | None,
        af3_vec:       torch.Tensor | None,
        k:             int = 20,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """MC Dropout uncertainty estimation.

        Runs k stochastic forward passes with dropout active.
        Returns (mean (B,1), std (B,1)).
        """
        self.train()   # activate dropout layers
        samples = torch.stack(
            [self.forward(physics, esm_embedding, af3_vec) for _ in range(k)], dim=0
        )  # (k, B, 1)
        self.eval()
        return samples.mean(0), samples.std(0)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _batch_pearsonr_penalty(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """relu(pearsonr(x, y)) — zero when correlation is already negative."""
    if x.numel() < 2:
        return x.new_zeros(())
    xc = x - x.mean()
    yc = y - y.mean()
    num = (xc * yc).sum()
    den = (xc.norm() * yc.norm()).clamp(min=1e-8)
    return F.relu(num / den)
