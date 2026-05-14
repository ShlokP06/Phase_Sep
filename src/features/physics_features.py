"""Physics-inspired sequence features for LLPS / Csat prediction.

Combines the CASPULE sticker-spacer framework (Chattaraj et al. 2025) with
CALVADOS-derived descriptors (Tesei et al. 2021, 2023; Bülow et al. 2024).

Feature set (12 scalars):
  N           — chain length
  faro        — aromatic fraction (F, Y, W)      [CASPULE: Es proxy]
  fcr         — fraction charged residues         [CASPULE + CALVADOS]
  ncpr        — net charge per residue            [Das & Pappu 2013]
  kappa       — charge blockiness (0=alternating, 1=blocky) [Das & Pappu 2013]
  scd         — sequence charge decoration        [Müller-Späth et al. 2010]
  shd         — sequence hydropathy deviation     [Tesei et al. 2021]
  mean_lambda — mean CALVADOS hydrophobicity      [Zheng et al. 2020]
  ah_ij       — mean pairwise hydrophobic contact energy [Tesei et al. 2021]
  sticker_frac— fraction sticker residues (aromatic + charged)
  mean_gap    — mean normalised sticker gap       [CASPULE]
  std_gap     — std of normalised sticker gap     [CASPULE]

References:
  Tesei et al. 2021 PNAS (CALVADOS λ scale)
  Müller-Späth et al. 2010 PNAS (SCD)
  Das & Pappu 2013 PNAS (kappa)
  Zheng et al. 2020 (CALVADOS hydrophobicity)
  Bülow et al. 2024 (PSpred feature set)
  Chattaraj et al. 2025 (CASPULE sticker-spacer)
"""

import numpy as np
import torch
from typing import Union

# ── Hydrophobicity scale ─────────────────────────────────────────────────────
# Normalised CALVADOS λ scale (Tesei et al. 2021 PNAS, Table S2).
# Values in [0, 1]: 1 = most hydrophobic (W), 0 = most hydrophilic (R, P).
# Note: replace with Table S3 of Tesei et al. 2023 for CALVADOS2 accuracy.
LAMBDA = {
    'A': 0.730, 'R': 0.000, 'N': 0.432, 'D': 0.378, 'C': 0.595,
    'Q': 0.514, 'E': 0.459, 'G': 0.649, 'H': 0.514, 'I': 0.892,
    'L': 0.914, 'K': 0.514, 'M': 0.838, 'F': 0.970, 'P': 0.000,
    'S': 0.595, 'T': 0.676, 'W': 1.000, 'Y': 0.865, 'V': 0.892,
}
_LAMBDA_DEFAULT = 0.514  # mean value — used for non-standard residues

AROMATIC   = frozenset("FYW")
CHARGED_POS = frozenset("KR")
CHARGED_NEG = frozenset("DE")
STICKERS   = AROMATIC | CHARGED_POS | CHARGED_NEG

# ── Individual feature formulas ───────────────────────────────────────────────

def _lambda_seq(sequence: str) -> np.ndarray:
    """Per-residue CALVADOS λ values."""
    return np.array([LAMBDA.get(aa, _LAMBDA_DEFAULT) for aa in sequence],
                    dtype=np.float64)


def _charge_seq(sequence: str) -> np.ndarray:
    """Per-residue charges: +1 (K,R), -1 (D,E), 0 otherwise."""
    return np.array([
        1.0 if aa in CHARGED_POS else (-1.0 if aa in CHARGED_NEG else 0.0)
        for aa in sequence
    ], dtype=np.float64)


def _scd(charges: np.ndarray) -> float:
    """Sequence charge decoration (Müller-Späth et al. 2010 PNAS).

    SCD = (1/N) * Σᵢ<ⱼ qᵢ qⱼ √|i−j|

    Negative SCD: like-charge clusters (blocky segregation).
    Positive SCD: alternating charges.
    """
    N = len(charges)
    if N < 2:
        return 0.0
    i_idx, j_idx = np.triu_indices(N, k=1)
    sep = np.sqrt(j_idx - i_idx)
    return float(np.sum(charges[i_idx] * charges[j_idx] * sep) / N)


def _kappa(sequence: str, blob: int = 5) -> float:
    """Charge blockiness κ (Das & Pappu 2013 PNAS).

    κ = 0: perfectly alternating charges.
    κ = 1: fully charge-segregated (blocky).
    Implemented as in sticker_spacer.py — reused here for self-containment.
    """
    charges = _charge_seq(sequence)
    N = len(charges)
    f_plus  = (charges > 0).mean()
    f_minus = (charges < 0).mean()
    f_charged = f_plus + f_minus
    if f_charged == 0 or N < blob + 1:
        return 0.0
    n_blobs = N // blob
    if n_blobs < 2:
        return 0.0
    delta_blob = 0.0
    for i in range(n_blobs):
        seg = charges[i * blob:(i + 1) * blob]
        delta_blob += ((seg > 0).mean() - f_plus) ** 2
        delta_blob += ((seg < 0).mean() - f_minus) ** 2
    delta_blob /= n_blobs
    delta_total = (f_plus - f_minus) ** 2
    return float(np.clip(delta_blob / (delta_total + 1e-8), 0.0, 1.0))


def _shd(lam: np.ndarray) -> float:
    """Sequence hydropathy deviation (Tesei et al. 2021).

    SHD = √[(1/N) Σᵢ (λᵢ − <λ>)²]  (population standard deviation of λ)

    Captures heterogeneity in hydrophobicity distribution along the chain.
    High SHD → alternating hydrophobic/hydrophilic patches (common in sticker-spacer IDRs).
    """
    return float(np.std(lam))


def _ah_ij(lam: np.ndarray) -> float:
    """Mean pairwise Ashbaugh-Hatch contact energy (Tesei et al. 2021).

    ah_ij = (1 / (N(N-1)/2)) * Σᵢ<ⱼ ε × (λᵢ + λⱼ) / 2

    With ε=1 (relative scale), this reduces to the mean pairwise hydrophobicity.
    Measures overall hydrophobic cohesion driving condensate formation.
    """
    N = len(lam)
    if N < 2:
        return float(lam.mean()) if len(lam) > 0 else 0.0
    # Equivalent to mean(λ) for the mean-of-pair formulation
    return float(lam.mean())  # mean(λᵢ+λⱼ)/2 = mean(λ)


def _sticker_stats(sequence: str, N: int) -> tuple[float, float, float]:
    """Sticker fraction + normalised mean/std gap between stickers (CASPULE)."""
    positions = np.array([i for i, aa in enumerate(sequence) if aa in STICKERS])
    sticker_frac = len(positions) / N
    if len(positions) > 1:
        gaps = np.diff(positions)
        mean_gap = float(gaps.mean()) / N
        std_gap  = float(gaps.std())  / N
    else:
        mean_gap = 1.0
        std_gap  = 0.0
    return sticker_frac, mean_gap, std_gap


# ── Public API ────────────────────────────────────────────────────────────────

FEATURE_NAMES = [
    "N", "faro", "fcr", "ncpr", "kappa", "scd",
    "shd", "mean_lambda", "ah_ij",
    "sticker_frac", "mean_gap", "std_gap",
]
PHYSICS_DIM = len(FEATURE_NAMES)   # 12


def compute_physics_features(sequence: str) -> dict[str, float]:
    """Compute all 12 physics features for a protein sequence.

    Args:
        sequence: Single-letter amino acid string.

    Returns:
        Dict mapping feature names → float values.
    """
    sequence = sequence.upper().replace(" ", "").replace("\n", "")
    N = len(sequence)
    if N == 0:
        return {k: 0.0 for k in FEATURE_NAMES}

    lam     = _lambda_seq(sequence)
    charges = _charge_seq(sequence)

    faro  = sum(aa in AROMATIC    for aa in sequence) / N
    fcr   = sum(aa in (CHARGED_POS | CHARGED_NEG) for aa in sequence) / N
    ncpr  = float(charges.sum()) / N

    kap   = _kappa(sequence)
    scd   = _scd(charges)
    shd   = _shd(lam)
    ml    = float(lam.mean())
    ah    = _ah_ij(lam)

    sticker_frac, mean_gap, std_gap = _sticker_stats(sequence, N)

    return {
        "N":            float(N),
        "faro":         faro,
        "fcr":          fcr,
        "ncpr":         ncpr,
        "kappa":        kap,
        "scd":          scd,
        "shd":          shd,
        "mean_lambda":  ml,
        "ah_ij":        ah,
        "sticker_frac": sticker_frac,
        "mean_gap":     mean_gap,
        "std_gap":      std_gap,
    }


def physics_features_tensor(sequence: str) -> torch.Tensor:
    """Return a 1D float32 tensor of all 12 physics features.

    Feature order follows FEATURE_NAMES (index 0 = N).
    """
    feats = compute_physics_features(sequence)
    return torch.tensor([feats[k] for k in FEATURE_NAMES], dtype=torch.float32)
