"""Batch ESM-2 embedding extraction.

Reads sequences from a CSV, runs ESM-2 (esm2_t33_650M_UR50D by default),
mean-pools per-residue tokens (excluding BOS/EOS), and saves one .pt file
per protein.  Skips proteins whose output file already exists.

The CSV is updated in-place: column 'esm_embedding_path' is written for
every successfully processed row.

Usage (local CPU or GPU):
    python scripts/extract_esm_embeddings.py \\
        --csv data/csat_data.csv \\
        --out_dir data/processed/esm_embeddings/

Usage (Colab / faster GPU):
    python scripts/extract_esm_embeddings.py \\
        --csv data/csat_data.csv \\
        --out_dir data/processed/esm_embeddings/ \\
        --batch_size 8
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _load_esm(model_name: str, device: torch.device):
    import esm as esm_lib
    log.info(f"Loading {model_name} ...")
    model, alphabet = esm_lib.pretrained.__dict__[model_name]()
    model = model.eval().to(device)
    repr_layer = int(model_name.split("_t")[1].split("_")[0])
    return model, alphabet, repr_layer


@torch.no_grad()
def embed_batch(
    model,
    alphabet,
    repr_layer: int,
    sequences: list[str],
    device: torch.device,
) -> list[torch.Tensor]:
    """Returns list of (D,) mean-pooled tensors, one per sequence."""
    batch_converter = alphabet.get_batch_converter()
    data = [("", seq) for seq in sequences]
    _, _, tokens = batch_converter(data)
    tokens = tokens.to(device)
    out = model(tokens, repr_layers=[repr_layer], return_contacts=False)
    reps = out["representations"][repr_layer]  # (B, L+2, D)
    result = []
    for i, seq in enumerate(sequences):
        pooled = reps[i, 1: len(seq) + 1].mean(0).cpu()   # (D,)
        result.append(pooled)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",        required=True,
                        help="CSV produced by prepare_dataset.py")
    parser.add_argument("--out_dir",    required=True,
                        help="Directory to write per-protein .pt files")
    parser.add_argument("--model_name", default="esm2_t33_650M_UR50D",
                        help="ESM-2 model name (fair-esm API)")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Sequences per forward pass (reduce if OOM)")
    parser.add_argument("--overwrite",  action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    if "protein_id" not in df.columns:
        raise ValueError("CSV must have a 'protein_id' column")
    if "sequence" not in df.columns:
        raise ValueError("CSV must have a 'sequence' column")

    if "esm_embedding_path" not in df.columns:
        df["esm_embedding_path"] = ""

    model, alphabet, repr_layer = _load_esm(args.model_name, device)
    log.info(f"Model loaded.  repr_layer={repr_layer}")

    rows_to_process = []
    for idx, row in df.iterrows():
        pid = str(row["protein_id"])
        out_path = out_dir / f"{pid}_esm.pt"
        if out_path.exists() and not args.overwrite:
            df.at[idx, "esm_embedding_path"] = str(out_path)
            continue
        rows_to_process.append((idx, pid, str(row["sequence"]), out_path))

    log.info(f"Proteins to embed: {len(rows_to_process)}  "
             f"(skipping {len(df) - len(rows_to_process)} already done)")

    # Process in batches
    for batch_start in tqdm(range(0, len(rows_to_process), args.batch_size),
                            desc="ESM-2 embedding"):
        batch = rows_to_process[batch_start: batch_start + args.batch_size]
        indices, pids, seqs, out_paths = zip(*batch)

        try:
            embeddings = embed_batch(model, alphabet, repr_layer, list(seqs), device)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                log.error(f"OOM on batch starting at {pids[0]} — reduce --batch_size")
                raise
            raise

        for idx, pid, out_path, emb in zip(indices, pids, out_paths, embeddings):
            torch.save(emb, out_path)
            df.at[idx, "esm_embedding_path"] = str(out_path)

    # Write updated CSV with esm_embedding_path column filled in
    df.to_csv(args.csv, index=False)
    log.info(f"Done.  CSV updated: {args.csv}")
    log.info(f"Embeddings saved to: {out_dir}/")


if __name__ == "__main__":
    main()
