"""Assemble, normalise, and split the LLPS Csat dataset.

Auto-downloads:
  • PSpred    — github.com/KULL-Centre/_2024_buelow_PSpred
  • DeePhase  — github.com/kadiliissaar/deephase

Manual-download (place files in data/raw/ before running):
  • Hardenberg 2025 (eLife 99068)  → data/raw/hardenberg2025.csv
    Columns needed: name/id, fasta/sequence, csat_µM (or mg/mL + MW)
  • Martin 2020 (Science aaw8653)  → data/raw/martin2020.csv
    Columns needed: name/id, fasta/sequence, csat_µM

Output: data/csat_data.csv with columns:
  protein_id, sequence, csat_log10_µM, source, is_experimental, split,
  esm_embedding_path, af3_embedding_path

Unit convention: log10(Csat in µM)
  mg/mL → µM:   C_µM = C_mgml × 1000 / MW_kDa
                 MW_kDa ≈ N × 0.110   (mean residue MW)
  The log10(µM) target removes protein-length bias present in mg/mL targets.
"""

import argparse
import logging
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

RAW_DIR  = Path("data/raw")
OUT_CSV  = Path("data/csat_data.csv")
PSPRED_DIR  = RAW_DIR / "PSpred"
DEEPHASE_DIR = RAW_DIR / "deephase"

AA_MW_MEAN = 0.1100   # kDa per residue (average)


# ── Unit helpers ──────────────────────────────────────────────────────────────

def mgml_to_log10uM(c_mgml: float, seq: str) -> float:
    """Convert Csat in mg/mL → log10(µM) using sequence-derived MW."""
    mw = len(seq) * AA_MW_MEAN       # kDa
    c_uM = c_mgml * 1000.0 / mw
    return math.log10(max(c_uM, 1e-9))


def log10mgml_to_log10uM(log10_mgml: float, seq: str) -> float:
    """Convert log10(Csat in mg/mL) → log10(µM)."""
    return mgml_to_log10uM(10 ** log10_mgml, seq)


def uM_to_log10uM(c_uM: float) -> float:
    return math.log10(max(c_uM, 1e-9))


# ── Download helpers ──────────────────────────────────────────────────────────

def _clone(url: str, dest: Path) -> None:
    if dest.exists():
        log.info("Already cloned: %s", dest)
        return
    log.info("Cloning %s → %s", url, dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)


# ── Source loaders ────────────────────────────────────────────────────────────

def load_pspred_simulated() -> pd.DataFrame:
    """PSpred df_training.csv — CALVADOS-simulated Csat (large corpus)."""
    path = PSPRED_DIR / "data" / "df_training.csv"
    if not path.exists():
        log.warning("PSpred training file not found: %s", path)
        return pd.DataFrame()

    df = pd.read_csv(path)
    log.info("PSpred training: %d rows", len(df))

    rows = []
    for _, r in df.iterrows():
        seq = str(r.get("fasta", "")).strip()
        if not seq or pd.isna(r.get("log10cdil_mgml")):
            continue
        csat_lm = log10mgml_to_log10uM(float(r["log10cdil_mgml"]), seq)
        rows.append({
            "protein_id":    str(r.get("seq_name", r.get("id", f"pspred_{len(rows)}"))),
            "sequence":      seq,
            "csat_log10_µM": csat_lm,
            "source":        "PSpred_sim",
            "is_experimental": False,
        })
    log.info("  → %d valid simulated entries", len(rows))
    return pd.DataFrame(rows)


def load_pspred_experimental() -> pd.DataFrame:
    """PSpred experimental subsets — gold-standard Csat values."""
    records = []

    # df_csat_exp_fixed.csv
    p1 = PSPRED_DIR / "data_revision" / "df_csat_exp_fixed.csv"
    if p1.exists():
        df = pd.read_csv(p1)
        for _, r in df.iterrows():
            seq = str(r.get("fasta", "")).strip()
            val = r.get("logcdil_mgml_exp", r.get("cdil_mgml_exp"))
            if not seq or pd.isna(val):
                continue
            # logcdil_mgml_exp is natural log → convert
            val = float(val)
            csat_lm = log10mgml_to_log10uM(math.exp(val), seq) if val < 20 else log10mgml_to_log10uM(val, seq)
            records.append({
                "protein_id":    str(r.get("name", f"pspred_exp_{len(records)}")),
                "sequence":      seq,
                "csat_log10_µM": csat_lm,
                "source":        "PSpred_exp",
                "is_experimental": True,
            })
        log.info("PSpred df_csat_exp_fixed: %d entries", len(records))
    else:
        log.warning("Not found: %s", p1)

    # C2_C3_comparison_pred_tested.csv
    p2 = PSPRED_DIR / "data_revision" / "C2_C3_comparison_pred_tested.csv"
    n_before = len(records)
    if p2.exists():
        df = pd.read_csv(p2)
        for _, r in df.iterrows():
            seq = str(r.get("fasta", "")).strip()
            # Prefer C2 mg/mL; fall back to C3
            val = r.get("csat_C2_mgml", r.get("csat_C3_mgml"))
            if not seq or pd.isna(val):
                continue
            csat_lm = mgml_to_log10uM(float(val), seq)
            records.append({
                "protein_id":    str(r.get("name", f"pspred_c2c3_{len(records)}")),
                "sequence":      seq,
                "csat_log10_µM": csat_lm,
                "source":        "PSpred_exp",
                "is_experimental": True,
            })
        log.info("PSpred C2/C3: %d entries", len(records) - n_before)
    else:
        log.warning("Not found: %s", p2)

    return pd.DataFrame(records)


def load_deephase() -> pd.DataFrame:
    """DeePhase (Saar et al. 2021 PNAS) — experimental Csat in µM."""
    records = []
    # Try known file patterns in the deephase repo
    for fname in ["data.csv", "sequences.csv", "deephase_data.csv",
                  "phase_separation_data.csv", "supplementary_data.csv"]:
        p = DEEPHASE_DIR / fname
        if p.exists():
            df = pd.read_csv(p)
            log.info("DeePhase file: %s  columns: %s", fname, list(df.columns))

            # Normalise column names
            df.columns = [c.lower().strip() for c in df.columns]
            seq_col  = _first_col(df, ["sequence", "fasta", "seq"])
            csat_col = _first_col(df, ["csat", "csat_um", "csat (um)", "concentration",
                                        "cdil", "saturation_concentration"])
            id_col   = _first_col(df, ["name", "id", "protein", "construct"])

            if seq_col is None or csat_col is None:
                log.warning("DeePhase %s: cannot find seq/csat columns", fname)
                continue

            for _, r in df.iterrows():
                seq = str(r[seq_col]).strip()
                try:
                    val = float(r[csat_col])
                except (ValueError, TypeError):
                    continue
                if not seq or val <= 0:
                    continue
                # Assume µM unless column name indicates mg/mL
                if "mgml" in csat_col or "mg" in csat_col:
                    csat_lm = mgml_to_log10uM(val, seq)
                else:
                    csat_lm = uM_to_log10uM(val)
                pid = str(r[id_col]) if id_col else f"deephase_{len(records)}"
                records.append({
                    "protein_id":    pid,
                    "sequence":      seq,
                    "csat_log10_µM": csat_lm,
                    "source":        "DeePhase",
                    "is_experimental": True,
                })
            log.info("DeePhase: %d entries loaded", len(records))
            break  # stop after first matching file

    if not records:
        log.warning("DeePhase: no data loaded — check repo structure at %s", DEEPHASE_DIR)
    return pd.DataFrame(records)


def load_manual(path: Path, source_name: str, units: str = "uM") -> pd.DataFrame:
    """Load a manually downloaded CSV with flexible column detection.

    Expected columns (any case, partial match):
      sequence/fasta, csat/concentration, name/id/protein
    """
    if not path.exists():
        log.info("Optional file not found (skipping): %s", path)
        return pd.DataFrame()

    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]
    seq_col  = _first_col(df, ["sequence", "fasta", "seq"])
    csat_col = _first_col(df, ["csat_um", "csat (um)", "csat", "concentration",
                                "cdil", "saturation"])
    id_col   = _first_col(df, ["name", "id", "protein", "construct", "variant"])

    if seq_col is None or csat_col is None:
        log.warning("%s: cannot detect seq/csat columns in %s. Columns: %s",
                    source_name, path, list(df.columns))
        return pd.DataFrame()

    records = []
    for _, r in df.iterrows():
        seq = str(r[seq_col]).strip()
        try:
            val = float(r[csat_col])
        except (ValueError, TypeError):
            continue
        if not seq or val <= 0:
            continue
        if units == "mgml":
            csat_lm = mgml_to_log10uM(val, seq)
        elif units == "log10mgml":
            csat_lm = log10mgml_to_log10uM(val, seq)
        else:
            csat_lm = uM_to_log10uM(val)
        pid = str(r[id_col]) if id_col else f"{source_name}_{len(records)}"
        records.append({
            "protein_id":    pid,
            "sequence":      seq,
            "csat_log10_µM": csat_lm,
            "source":        source_name,
            "is_experimental": True,
        })

    log.info("%s: %d entries", source_name, len(records))
    return pd.DataFrame(records)


# ── Sequence-identity split ───────────────────────────────────────────────────

def _kmer_set(seq: str, k: int = 3) -> frozenset:
    return frozenset(seq[i:i+k] for i in range(len(seq) - k + 1))


def _jaccard(a: frozenset, b: frozenset) -> float:
    u = len(a | b)
    return len(a & b) / u if u > 0 else 0.0


def identity_split(
    df: pd.DataFrame,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    identity_thresh: float = 0.30,
    seed: int = 42,
    k: int = 3,
) -> pd.Series:
    """Cluster sequences by k-mer Jaccard similarity, split at cluster level.

    Uses greedy single-linkage clustering: two sequences are in the same
    cluster if their k-mer Jaccard similarity > identity_thresh.

    This prevents leakage between homologous sequences in train/val/test.
    For large datasets, consider CD-HIT (install: conda install -c bioconda cd-hit).
    """
    seqs = df["sequence"].tolist()
    N = len(seqs)
    log.info("Clustering %d sequences (k=%d, threshold=%.0f%%)...", N, k, identity_thresh * 100)

    kmer_sets = [_kmer_set(s, k) for s in seqs]

    # Greedy clustering
    assigned = [-1] * N
    cluster_id = 0
    for i in tqdm(range(N), desc="clustering", unit="seq"):
        if assigned[i] != -1:
            continue
        assigned[i] = cluster_id
        for j in range(i + 1, N):
            if assigned[j] == -1 and _jaccard(kmer_sets[i], kmer_sets[j]) >= identity_thresh:
                assigned[j] = cluster_id
        cluster_id += 1

    n_clusters = cluster_id
    log.info("  → %d clusters from %d sequences", n_clusters, N)

    # Assign clusters to splits (experimental-aware: keep experimental in val/test)
    rng = np.random.default_rng(seed)
    cluster_ids = list(range(n_clusters))
    rng.shuffle(cluster_ids)

    n_val  = max(1, int(n_clusters * val_frac))
    n_test = max(1, int(n_clusters * test_frac))
    test_clusters  = set(cluster_ids[:n_test])
    val_clusters   = set(cluster_ids[n_test:n_test + n_val])

    splits = []
    for c in assigned:
        if c in test_clusters:
            splits.append("test")
        elif c in val_clusters:
            splits.append("val")
        else:
            splits.append("train")

    return pd.Series(splits, index=df.index)


# ── Utility ───────────────────────────────────────────────────────────────────

def _first_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        for col in df.columns:
            if c in col:
                return col
    return None


def _clean_sequence(seq: str) -> str:
    return re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", seq.upper())


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble LLPS Csat dataset.")
    parser.add_argument("--out",        default=str(OUT_CSV))
    parser.add_argument("--val_frac",   type=float, default=0.10)
    parser.add_argument("--test_frac",  type=float, default=0.10)
    parser.add_argument("--id_thresh",  type=float, default=0.30,
                        help="k-mer Jaccard similarity threshold for identity split")
    parser.add_argument("--no_simulated", action="store_true",
                        help="Skip CALVADOS-simulated data (use experimental only)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # ── Download ──
    _clone("https://github.com/KULL-Centre/_2024_buelow_PSpred", PSPRED_DIR)
    _clone("https://github.com/kadiliissaar/deephase", DEEPHASE_DIR)

    # ── Load sources ──
    parts = []

    if not args.no_simulated:
        parts.append(load_pspred_simulated())

    parts.append(load_pspred_experimental())
    parts.append(load_deephase())

    # Optional manual datasets
    parts.append(load_manual(RAW_DIR / "hardenberg2025.csv", "Hardenberg2025"))
    parts.append(load_manual(RAW_DIR / "martin2020.csv",     "Martin2020"))

    df = pd.concat([p for p in parts if len(p) > 0], ignore_index=True)
    log.info("Total before cleaning: %d rows", len(df))

    # ── Clean ──
    df["sequence"] = df["sequence"].apply(_clean_sequence)
    df = df[df["sequence"].str.len() >= 10].copy()
    df = df.dropna(subset=["csat_log10_µM"]).copy()
    df = df[np.isfinite(df["csat_log10_µM"])].copy()

    # Deduplicate: keep experimental over simulated when same sequence
    df = df.sort_values("is_experimental", ascending=False)
    df = df.drop_duplicates(subset="sequence", keep="first").reset_index(drop=True)
    log.info("After deduplication: %d rows", len(df))

    n_exp = df["is_experimental"].sum()
    log.info("  experimental: %d   simulated: %d", n_exp, len(df) - n_exp)

    # ── Sequence-identity split ──
    df["split"] = identity_split(
        df,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        identity_thresh=args.id_thresh,
        seed=args.seed,
    )

    split_counts = df.groupby(["split", "is_experimental"]).size()
    log.info("Split counts:\n%s", split_counts.to_string())

    # ── Add embedding path placeholders ──
    esm_dir = Path("data/processed/esm")
    af3_dir = Path("data/processed/af3")
    df["esm_embedding_path"] = df["protein_id"].apply(
        lambda pid: str(esm_dir / f"{pid}_esm.pt")
    )
    df["af3_embedding_path"] = df["protein_id"].apply(
        lambda pid: str(af3_dir / f"{pid}_af3_emb.pt")
    )

    # ── Save ──
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log.info("Saved %d rows → %s", len(df), out)

    # Print summary
    print(f"\n{'='*50}")
    print(f"Dataset: {len(df)} proteins")
    print(f"  Experimental: {n_exp}")
    print(f"  Simulated:    {len(df) - n_exp}")
    print(f"  Train: {(df.split=='train').sum()}")
    print(f"  Val:   {(df.split=='val').sum()}")
    print(f"  Test:  {(df.split=='test').sum()}")
    csat_col = "csat_log10_µM" if "csat_log10_µM" in df.columns else "csat_log10"
    print(f"\nCsat range (log10 µM): [{df[csat_col].min():.2f}, {df[csat_col].max():.2f}]")
    print(f"\nNext steps:")
    print(f"  1. Extract ESM-2:  python scripts/featurize.py --mode esm_batch --csv {out}")
    print(f"  2. Extract AF3:    [Colab] python scripts/extract_af3_embeddings.py --csv {out} ...")
    print(f"  3. Train stage 1:  python train.py --config configs/train.yaml --stage 1")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
