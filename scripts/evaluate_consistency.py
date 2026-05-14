"""Physical consistency evaluation for the Csat predictor.

Generates monotonicity curves to verify that model predictions respect
known biophysical relationships:

  1. Chain length  N  → longer chain → lower Csat (Flory-Huggins)
  2. Aromatic fraction → more F/Y/W → lower Csat (π-π sticker energy)
  3. Charge blockiness κ → more blocky → lower Csat (electrostatic cohesion)

Usage:
    python scripts/evaluate_consistency.py \\
        --checkpoint checkpoints/stage2_finetune_best.pt \\
        --out_dir plots/consistency/
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.physics_features import physics_features_tensor, FEATURE_NAMES
from src.models.af3_encoder import AF3EmbeddingEncoder
from src.models.csat_model import CsatPredictor


# ── Load checkpoint ───────────────────────────────────────────────────────────

def load_model(
    ckpt_path: str,
    device: torch.device,
) -> tuple[CsatPredictor, AF3EmbeddingEncoder, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg  = ckpt["cfg"]

    encoder = AF3EmbeddingEncoder(
        single_dim=cfg["model"].get("af3_single_dim", 384),
        pair_stat_dim=cfg["model"].get("af3_pair_stat_dim", 256),
        af3_dim=cfg["model"]["af3_dim"],
    ).to(device)

    model = CsatPredictor(
        physics_dim=cfg["model"].get("physics_dim", 12),
        esm_dim=cfg["model"]["esm_dim"],
        af3_dim=cfg["model"]["af3_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    model.load_state_dict(ckpt["model"])
    encoder.load_state_dict(ckpt["encoder"])
    model.eval()
    encoder.eval()
    return model, encoder, cfg


@torch.no_grad()
def predict_csat(
    model: CsatPredictor,
    sequences: list[str],
    device: torch.device,
) -> np.ndarray:
    """Predict log10(Csat µM) for a list of sequences (physics features only)."""
    tensors = torch.stack([physics_features_tensor(s) for s in sequences]).to(device)
    out = model(tensors, esm_embedding=None, af3_vec=None)
    return out.squeeze(1).cpu().numpy()


# ── Reference sequence ────────────────────────────────────────────────────────

# FUS LCD (first 163 residues) — well-studied LLPS protein
_REF_SEQ = (
    "MASNDYTQQATQSYGAAPTQTFGNNQNGANSSGSGSGSTSGSTSGSSQSSYGQQSSYPSGQGSGNNQNQGNMQREPNQAFG"
    "SGNNSYSGSNSGAAIGWGSASNAGSGSGFNGGFGSSMDSRGEHRQDRRERPY"
)


def _make_uniform_seq(aa: str, length: int) -> str:
    return aa * length


def _substitute_fraction(
    base_seq: str,
    target_aa: str,
    fraction: float,
    rng: np.random.Generator,
) -> str:
    """Replace `fraction` of residues in base_seq with target_aa (random positions)."""
    seq = list(base_seq)
    n_replace = int(len(seq) * fraction)
    positions = rng.choice(len(seq), size=n_replace, replace=False)
    for i in positions:
        seq[i] = target_aa
    return "".join(seq)


def _set_kappa_approx(base_seq: str, target_kappa: float) -> str:
    """Approximate target kappa by grouping charged residues.

    Low kappa  → alternate: K D K D K D ...
    High kappa → block:     KK...K DD...D
    """
    seq = list(base_seq)
    pos_charged = [i for i, aa in enumerate(seq) if aa in "KR"]
    neg_charged = [i for i, aa in enumerate(seq) if aa in "DE"]
    n_pos, n_neg = len(pos_charged), len(neg_charged)

    if n_pos == 0 or n_neg == 0:
        return base_seq

    # Decide placement based on target_kappa interpolation
    if target_kappa < 0.5:
        # Alternating: interleave positive and negative
        all_charged_pos = sorted(pos_charged + neg_charged)
        n = len(all_charged_pos)
        half = n // 2
        for idx, p in enumerate(all_charged_pos[:half]):
            seq[p] = "K"
        for p in all_charged_pos[half:]:
            seq[p] = "D"
    else:
        # Blocky: put all positives first, then all negatives
        n = len(base_seq)
        boundary = int(n * n_pos / (n_pos + n_neg))
        for p in pos_charged:
            seq[p] = "K" if p < boundary else "D"
        for p in neg_charged:
            seq[p] = "D" if p >= boundary else "K"

    return "".join(seq)


# ── Test 1: Chain length monotonicity ─────────────────────────────────────────

def test_chain_length(
    model: CsatPredictor,
    device: torch.device,
    lengths: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict Csat for repeating-unit chains of varying length.

    Uses GGSGGSGGS spacer-like repeat (low hydrophobicity) so that length
    is the primary variable. Returns (lengths, log10_csat).
    """
    if lengths is None:
        lengths = list(range(50, 510, 10))

    # Repeat a disordered-like motif to avoid composition artifacts
    unit = "GGSGGS"
    sequences = []
    actual_lengths = []
    for L in lengths:
        seq = (unit * (L // len(unit) + 1))[:L]
        sequences.append(seq)
        actual_lengths.append(len(seq))

    preds = predict_csat(model, sequences, device)
    return np.array(actual_lengths), preds


# ── Test 2: Aromatic fraction ─────────────────────────────────────────────────

def test_aromatic_fraction(
    model: CsatPredictor,
    device: torch.device,
    base_seq: str | None = None,
    fractions: list[float] | None = None,
    n_trials: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict Csat as aromatic (Y) fraction increases.

    Returns (fractions, mean_csat, std_csat) — std from random placement trials.
    """
    if base_seq is None:
        base_seq = _REF_SEQ
    if fractions is None:
        fractions = np.linspace(0.0, 0.30, 16).tolist()

    rng = np.random.default_rng(42)
    means, stds = [], []

    for frac in fractions:
        trial_preds = []
        for _ in range(n_trials):
            seq = _substitute_fraction(base_seq, "Y", frac, rng)
            p = predict_csat(model, [seq], device)
            trial_preds.append(p[0])
        means.append(np.mean(trial_preds))
        stds.append(np.std(trial_preds))

    return np.array(fractions), np.array(means), np.array(stds)


# ── Test 3: Charge blockiness ─────────────────────────────────────────────────

def test_charge_blockiness(
    model: CsatPredictor,
    device: torch.device,
    base_seq: str | None = None,
    kappas: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict Csat as charge blockiness κ increases (approx)."""
    if base_seq is None:
        base_seq = _REF_SEQ
    if kappas is None:
        kappas = np.linspace(0.0, 1.0, 11).tolist()

    seqs  = [_set_kappa_approx(base_seq, k) for k in kappas]
    preds = predict_csat(model, seqs, device)
    return np.array(kappas), preds


# ── Plotting ──────────────────────────────────────────────────────────────────

def _monotone_fraction(y: np.ndarray) -> float:
    """Fraction of consecutive pairs that are non-increasing."""
    diffs = np.diff(y)
    return float((diffs <= 0).sum() / len(diffs)) if len(diffs) > 0 else 1.0


def plot_consistency(
    lengths:    tuple[np.ndarray, np.ndarray],
    aromatic:   tuple[np.ndarray, np.ndarray, np.ndarray],
    kappa:      tuple[np.ndarray, np.ndarray],
    out_dir:    Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Plot 1: chain length ──
    fig, ax = plt.subplots(figsize=(6, 4))
    L, csat_L = lengths
    ax.plot(L, csat_L, "o-", color="steelblue", ms=4)
    mono_L = _monotone_fraction(csat_L)
    ax.set_xlabel("Chain length N (residues)")
    ax.set_ylabel("Predicted log₁₀(Csat / µM)")
    ax.set_title(f"Chain length monotonicity  (↓ fraction = {mono_L:.1%})")
    fig.tight_layout()
    fig.savefig(out_dir / "monotonicity_chain_length.png", dpi=150)
    plt.close(fig)
    print(f"[chain_length] monotone fraction: {mono_L:.1%}")

    # ── Plot 2: aromatic fraction ──
    fig, ax = plt.subplots(figsize=(6, 4))
    fracs, mu, sd = aromatic
    ax.plot(fracs, mu, "o-", color="darkorange", ms=4, label="mean (n_trials=5)")
    ax.fill_between(fracs, mu - sd, mu + sd, alpha=0.25, color="darkorange")
    mono_a = _monotone_fraction(mu)
    ax.set_xlabel("Aromatic fraction (Y substitutions)")
    ax.set_ylabel("Predicted log₁₀(Csat / µM)")
    ax.set_title(f"Aromatic fraction monotonicity  (↓ fraction = {mono_a:.1%})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "monotonicity_aromatic.png", dpi=150)
    plt.close(fig)
    print(f"[aromatic]     monotone fraction: {mono_a:.1%}")

    # ── Plot 3: charge blockiness ──
    fig, ax = plt.subplots(figsize=(6, 4))
    kap, csat_k = kappa
    ax.plot(kap, csat_k, "o-", color="mediumseagreen", ms=4)
    mono_k = _monotone_fraction(csat_k)
    ax.set_xlabel("Charge blockiness κ (0=alternating, 1=blocky)")
    ax.set_ylabel("Predicted log₁₀(Csat / µM)")
    ax.set_title(f"Charge blockiness monotonicity  (↓ fraction = {mono_k:.1%})")
    fig.tight_layout()
    fig.savefig(out_dir / "monotonicity_kappa.png", dpi=150)
    plt.close(fig)
    print(f"[kappa]        monotone fraction: {mono_k:.1%}")

    print(f"\nPlots saved to {out_dir}/")
    return {
        "chain_length_mono": mono_L,
        "aromatic_mono":     mono_a,
        "kappa_mono":        mono_k,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Physical consistency evaluation")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to model checkpoint .pt file")
    parser.add_argument("--out_dir", default="plots/consistency",
                        help="Directory to save plots")
    parser.add_argument("--monotonicity_check", action="store_true",
                        help="Exit with non-zero code if any curve is <80%% monotone")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, encoder, cfg = load_model(args.checkpoint, device)
    print(f"Loaded checkpoint: {args.checkpoint}")

    print("\n--- Test 1: Chain length ---")
    lengths_result = test_chain_length(model, device)

    print("--- Test 2: Aromatic fraction ---")
    aromatic_result = test_aromatic_fraction(model, device)

    print("--- Test 3: Charge blockiness ---")
    kappa_result = test_charge_blockiness(model, device)

    metrics = plot_consistency(
        lengths_result, aromatic_result, kappa_result, Path(args.out_dir)
    )

    if args.monotonicity_check:
        threshold = 0.80
        failed = [k for k, v in metrics.items() if v < threshold]
        if failed:
            print(f"\nFAIL: monotonicity below {threshold:.0%} for: {failed}")
            sys.exit(1)
        print(f"\nPASS: all consistency checks >= {threshold:.0%}")


if __name__ == "__main__":
    main()
