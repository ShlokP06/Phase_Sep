"""
Sticker-spacer features derived from the CASPULE model (Chattaraj et al. 2025).
Stickers (F,Y,W = aromatic; K,R,D,E = charged) drive phase separation via
specific Es-type bonds. Spacers tune solubility via non-specific Ens cohesion.
These features approximate the Es/Ens parameters that control Csat.
"""
import numpy as np
import torch

AROMATIC = set("FYW")       # π-π stacking stickers (high Es contributors)
CHARGED_POS = set("KR")     # positive stickers
CHARGED_NEG = set("DE")     # negative stickers
HYDROPHOBIC = set("VILMFA") # non-specific Ens contributors


def sticker_mask(sequence: str) -> np.ndarray:
    """Binary mask: 1 where residue is a sticker (aromatic or charged)."""
    return np.array([1 if aa in (AROMATIC | CHARGED_POS | CHARGED_NEG) else 0
                     for aa in sequence], dtype=np.float32)


def compute_sticker_features(sequence: str) -> dict:
    """
    Compute scalar features approximating Es and Ens from the sticker-spacer model.
    Returns a dict of floats / short arrays.
    """
    n = len(sequence)
    mask = sticker_mask(sequence)
    positions = np.where(mask)[0]

    aromatic_frac = sum(aa in AROMATIC for aa in sequence) / n
    charged_pos_frac = sum(aa in CHARGED_POS for aa in sequence) / n
    charged_neg_frac = sum(aa in CHARGED_NEG for aa in sequence) / n
    net_charge = charged_pos_frac - charged_neg_frac
    hydrophobic_frac = sum(aa in HYDROPHOBIC for aa in sequence) / n
    sticker_frac = mask.mean()

    # Sticker spacing: mean and std of gaps between stickers (proxy for valency pattern)
    if len(positions) > 1:
        gaps = np.diff(positions)
        mean_gap = gaps.mean() / n   # normalized by length
        std_gap = gaps.std() / n
    else:
        mean_gap = 1.0
        std_gap = 0.0

    # Charge patterning: kappa (Das & Pappu 2013) — measures blockiness of charges
    kappa = _charge_kappa(sequence)

    return {
        "aromatic_frac": aromatic_frac,       # proxy for Es (specific sticker energy)
        "charged_pos_frac": charged_pos_frac,
        "charged_neg_frac": charged_neg_frac,
        "net_charge": net_charge,
        "hydrophobic_frac": hydrophobic_frac,  # proxy for Ens (non-specific cohesion)
        "sticker_frac": sticker_frac,
        "mean_sticker_gap": mean_gap,
        "std_sticker_gap": std_gap,
        "charge_kappa": kappa,
        "length": n,
    }


def sticker_features_to_tensor(sequence: str) -> torch.Tensor:
    """Returns a 1D tensor of all scalar sticker-spacer features."""
    feats = compute_sticker_features(sequence)
    return torch.tensor(list(feats.values()), dtype=torch.float32)


def _charge_kappa(sequence: str) -> float:
    """
    Patterning parameter kappa for charge distribution (Das & Pappu, PNAS 2013).
    kappa=0: perfectly alternating charges; kappa=1: fully blocky charges.
    """
    charges = np.array([1 if aa in CHARGED_POS else (-1 if aa in CHARGED_NEG else 0)
                        for aa in sequence], dtype=float)
    if charges.sum() == 0 or len(sequence) < 6:
        return 0.0

    n = len(charges)
    # delta for the full chain
    f_plus = (charges > 0).mean()
    f_minus = (charges < 0).mean()
    f_charged = f_plus + f_minus
    if f_charged == 0:
        return 0.0

    # blob size 5 (standard)
    blob = 5
    n_blobs = n // blob
    if n_blobs < 2:
        return 0.0

    delta_blob = 0.0
    for i in range(n_blobs):
        seg = charges[i * blob:(i + 1) * blob]
        fp = (seg > 0).mean()
        fm = (seg < 0).mean()
        delta_blob += ((fp - f_plus) ** 2 + (fm - f_minus) ** 2)
    delta_blob /= n_blobs

    delta_total = (f_plus - f_minus) ** 2
    kappa = delta_blob / (delta_total + 1e-8)
    return float(np.clip(kappa, 0, 1))
