"""Featurize proteins for the LLPS Csat predictor.

Two modes:
  cif         (default) — parse pre-generated AF3 CIF+JSON outputs into .pt feature files.
  af3_trunk   — run the AF3 trunk Pairformer on pre-computed ESM-2 embeddings
                + contact maps to produce richer pooled features.

Usage examples:
  # CIF mode (original)
  python scripts/featurize.py --mode cif --af3_dir data/raw/af3_outputs/ --out_dir data/processed/af3_features/

  # AF3 trunk mode (new)
  python scripts/featurize.py --mode af3_trunk \\
      --csv data/csat_data.csv \\
      --af3_model af3/af3.bin \\
      --out_dir data/processed/af3_trunk_embeddings/ \\
      --num_layers 4
"""
import argparse
import logging
from pathlib import Path

import torch

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ─── CIF mode helpers ────────────────────────────────────────────────────────

def find_cif_pairs(af3_dir: Path):
    for cif in sorted(af3_dir.rglob("*.cif")):
        stem = cif.stem
        for json_name in [f"{stem}_confidences.json", f"{stem}_confidence_scores.json"]:
            json_path = cif.parent / json_name
            if json_path.exists():
                yield cif, json_path
                break


def run_cif_mode(af3_dir: Path, out_dir: Path, overwrite: bool) -> None:
    from src.features.af3_parser import extract_af3_features

    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = list(find_cif_pairs(af3_dir))
    log.info(f"Found {len(pairs)} CIF/JSON pairs in {af3_dir}")

    for cif_path, json_path in pairs:
        out_path = out_dir / f"{cif_path.stem}_af3_features.pt"
        if out_path.exists() and not overwrite:
            log.info(f"  skip {cif_path.name} (already exists)")
            continue
        try:
            extract_af3_features(cif_path, json_path, save_path=out_path)
            log.info(f"  saved {out_path.name}")
        except Exception as exc:
            log.error(f"  ERROR {cif_path.name}: {exc}")


# ─── AF3 trunk mode ───────────────────────────────────────────────────────────

def run_af3_trunk_mode(
    csv_path: Path,
    af3_model: Path,
    out_dir: Path,
    num_layers: int,
    overwrite: bool,
) -> None:
    import pandas as pd
    from src.features.af3_embedder import AF3Embedder
    from src.features.af3_parser import compute_distance_matrix, compute_contact_map

    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)

    required_cols = {"protein_id", "esm_embedding_path", "af3_features_path"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV missing columns: {missing}. "
            "Need protein_id, esm_embedding_path (per-residue .pt), af3_features_path"
        )

    log.info(f"Loading AF3 trunk encoder from {af3_model} ({num_layers} layers)...")
    embedder = AF3Embedder(af3_bin=af3_model, num_layers=num_layers)
    log.info("Encoder ready.")

    for _, row in df.iterrows():
        pid = row["protein_id"]
        out_path = out_dir / f"{pid}_af3_trunk.pt"
        if out_path.exists() and not overwrite:
            log.info(f"  skip {pid} (already exists)")
            continue

        esm_path = Path(row["esm_embedding_path"])
        af3_path = Path(row["af3_features_path"])

        if not esm_path.exists():
            log.warning(f"  skip {pid}: ESM embedding not found at {esm_path}")
            continue
        if not af3_path.exists():
            log.warning(f"  skip {pid}: AF3 features not found at {af3_path}")
            continue

        try:
            # Load per-residue ESM-2 embeddings (N, esm_dim)
            esm_emb = torch.load(esm_path, weights_only=True)
            if esm_emb.dim() == 1:
                # Pooled embedding — can't use per-residue mode
                log.warning(f"  skip {pid}: ESM embedding is already pooled (need per-residue)")
                continue

            # Load contact map from pre-computed AF3 structural features
            af3_feats = torch.load(af3_path, weights_only=True)
            if "contact_map" in af3_feats:
                contact_map = af3_feats["contact_map"].float()
            elif "ca_coords" in af3_feats:
                from src.features.af3_parser import compute_distance_matrix, compute_contact_map
                import numpy as np
                ca = af3_feats["ca_coords"].numpy()
                dist = compute_distance_matrix(ca)
                contact_map = torch.tensor(compute_contact_map(dist), dtype=torch.float32)
            else:
                log.warning(f"  skip {pid}: no contact_map or ca_coords in af3 features")
                continue

            # Align sequence length (ESM vs contact map may differ by ±1 due to EOS/BOS)
            N_esm = esm_emb.shape[0]
            N_cm  = contact_map.shape[0]
            N = min(N_esm, N_cm)
            esm_emb    = esm_emb[:N]
            contact_map = contact_map[:N, :N]

            embedder.embed_and_save(esm_emb, contact_map, out_path)
            log.info(f"  saved {out_path.name}  (N={N})")

        except Exception as exc:
            log.error(f"  ERROR {pid}: {exc}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Featurize proteins for LLPS Csat prediction")
    parser.add_argument("--mode", choices=["cif", "af3_trunk"], default="cif")
    parser.add_argument("--out_dir", required=True, help="Output directory for .pt files")
    parser.add_argument("--overwrite", action="store_true")

    # CIF mode args
    parser.add_argument("--af3_dir", help="[cif] Directory with AF3 CIF/JSON outputs")

    # AF3 trunk mode args
    parser.add_argument("--csv",       help="[af3_trunk] CSV with protein_id / esm_embedding_path / af3_features_path")
    parser.add_argument("--af3_model", default="af3/af3.bin", help="[af3_trunk] Path to af3.bin weights")
    parser.add_argument("--num_layers", type=int, default=4, help="[af3_trunk] Pairformer layers (1-48)")

    args = parser.parse_args()
    out_dir = Path(args.out_dir)

    if args.mode == "cif":
        if not args.af3_dir:
            parser.error("--af3_dir is required for --mode cif")
        run_cif_mode(Path(args.af3_dir), out_dir, args.overwrite)
    else:
        if not args.csv:
            parser.error("--csv is required for --mode af3_trunk")
        run_af3_trunk_mode(
            csv_path=Path(args.csv),
            af3_model=Path(args.af3_model),
            out_dir=out_dir,
            num_layers=args.num_layers,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
