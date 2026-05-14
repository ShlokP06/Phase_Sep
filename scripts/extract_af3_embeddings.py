"""Extract AF3 trunk embeddings (single + pair) from a CSV of protein sequences.

Designed to run on Colab (Linux, CUDA 12). Setup instructions:
──────────────────────────────────────────────────────────────────────────────
  # 1. Install exact JAX + Haiku versions required by AF3
  !pip install "jax[cuda12]==0.9.1" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
  !pip install "dm-haiku==0.0.16" "tokamax==0.0.11"

  # 2. Clone and install the official AlphaFold3 repo
  !git clone https://github.com/google-deepmind/alphafold3.git
  !pip install -e alphafold3/

  # 3. Install torch for saving .pt files (CPU-only wheels are fine)
  !pip install torch --index-url https://download.pytorch.org/whl/cpu

  # 4. Mount Drive (if af3.bin / CSV live there)
  from google.colab import drive
  drive.mount('/content/drive')

  # 5. Run this script
  !python extract_af3_embeddings.py \\
      --csv /content/drive/MyDrive/csat_data.csv \\
      --af3_dir /content/drive/MyDrive/af3/ \\
      --out_dir /content/drive/MyDrive/af3_embeddings/ \\
      --num_recycles 3
──────────────────────────────────────────────────────────────────────────────

Output: one .pt file per protein containing:
  {
    'af3_single':     torch.Tensor (384,)   — mean-pooled single representation
    'af3_pair_stats': torch.Tensor (256,)   — mean + std of pair representation
  }

These match the keys expected by AF3EmbeddingEncoder in src/models/af3_encoder.py.
"""

import argparse
import logging
import pathlib

import jax
import jax.numpy as jnp
import haiku as hk
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.data import featurisation
from alphafold3.model import model as af3_model
from alphafold3.model import params as af3_params
from alphafold3.model.components import utils as af3_utils

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ── helpers ────────────────────────────────────────────────────────────────────

def _single_seq_a3m(sequence: str) -> str:
    """Minimal A3M containing only the query sequence (no MSA search needed)."""
    return f">query\n{sequence}\n"


def make_fold_input(name: str, sequence: str, seed: int = 42) -> folding_input.Input:
    """Wrap a single protein sequence in a FoldInput, skipping MSA/template search."""
    query_a3m = _single_seq_a3m(sequence)
    chain = folding_input.ProteinChain(
        id="A",
        sequence=sequence,
        ptms=[],
        unpaired_msa=query_a3m,
        paired_msa=query_a3m,
        templates=[],  # empty list = no templates (None = search for templates)
    )
    return folding_input.Input(
        name=name,
        chains=[chain],
        rng_seeds=[seed],
    )


def build_runner(model_dir: pathlib.Path, num_recycles: int):
    """Return (haiku_params, jitted_forward_fn) for embedding extraction."""
    cfg = af3_model.Model.Config()
    cfg.return_embeddings = True
    cfg.num_recycles = num_recycles

    haiku_params = af3_params.get_model_haiku_params(model_dir=model_dir)

    @hk.transform
    def forward_fn(batch):
        return af3_model.Model(cfg)(batch)

    run = jax.jit(forward_fn.apply)
    return haiku_params, run


def extract(
    sequence: str,
    name: str,
    haiku_params,
    run_fn,
    ccd: chemical_components.Ccd,
    rng_key: jnp.ndarray,
) -> dict[str, torch.Tensor]:
    """Featurise a sequence and extract pooled single + pair embeddings."""
    fold_in = make_fold_input(name, sequence)

    # featurise_input validates that unpaired_msa / paired_msa / templates are set,
    # so it will NOT run jackhmmer / hmmsearch / template search.
    batches = featurisation.featurise_input(
        fold_input=fold_in,
        ccd=ccd,
        buckets=None,  # auto-select padding bucket
        verbose=False,
    )

    raw = batches[0]  # one batch per rng_seed
    raw = jax.device_put(
        jax.tree_util.tree_map(jnp.asarray, af3_utils.remove_invalidly_typed_feats(raw))
    )

    result = run_fn(haiku_params, rng_key, raw)
    # Move to float32 numpy (model runs in bfloat16)
    result = jax.tree.map(np.asarray, result)
    result = jax.tree.map(
        lambda x: x.astype(np.float32) if hasattr(x, "dtype") and x.dtype == jnp.bfloat16 else x,
        result,
    )

    N = len(sequence)
    single = result["single_embeddings"][:N]        # (N, 384)
    pair   = result["pair_embeddings"][:N, :N, :]   # (N, N, 128)

    single_pooled = single.mean(axis=0)              # (384,)
    pair_mean     = pair.mean(axis=(0, 1))           # (128,)
    pair_std      = pair.std(axis=(0, 1))            # (128,)
    pair_stats    = np.concatenate([pair_mean, pair_std])  # (256,)

    return {
        "af3_single":     torch.tensor(single_pooled, dtype=torch.float32),
        "af3_pair_stats": torch.tensor(pair_stats,    dtype=torch.float32),
    }


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract AF3 trunk embeddings from protein sequences.")
    parser.add_argument("--csv",         required=True, help="CSV with 'protein_id' and 'sequence' columns")
    parser.add_argument("--af3_dir",     required=True, help="Directory containing af3.bin")
    parser.add_argument("--out_dir",     required=True, help="Output directory for .pt files")
    parser.add_argument("--num_recycles", type=int, default=3, help="Trunk recycle steps (default 3)")
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--id_col",      default="protein_id", help="CSV column for protein IDs")
    parser.add_argument("--seq_col",     default="sequence",   help="CSV column for sequences")
    args = parser.parse_args()

    out_dir  = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = pathlib.Path(args.af3_dir)

    log.info("Loading CCD (bundled)...")
    ccd = chemical_components.Ccd()

    log.info("Loading AF3 parameters from %s...", model_dir)
    haiku_params, run_fn = build_runner(model_dir, num_recycles=args.num_recycles)

    rng_key = jax.random.PRNGKey(args.seed)

    df = pd.read_csv(args.csv)
    n_total = len(df)
    n_done, n_skip, n_err = 0, 0, 0

    for i, row in tqdm(df.iterrows(), total=n_total, desc="AF3 embed", unit="protein"):
        pid = str(row[args.id_col])
        seq = str(row[args.seq_col])
        out_path = out_dir / f"{pid}_af3_emb.pt"

        if out_path.exists():
            n_skip += 1
            continue

        tqdm.write(f"[{i+1}/{n_total}] {pid}  N={len(seq)}")
        try:
            embs = extract(seq, pid, haiku_params, run_fn, ccd, rng_key)
            torch.save(embs, out_path)
            n_done += 1
        except Exception as exc:
            tqdm.write(f"  [ERROR] {pid}: {exc}")
            n_err += 1

    tqdm.write(f"Done. processed={n_done}  skipped={n_skip}  errors={n_err}")


if __name__ == "__main__":
    main()
