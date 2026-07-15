# Phase_Sep

A feature-engineering and model pipeline for predicting protein saturation
concentration ($C_{sat}$) — the concentration threshold at which a protein
undergoes liquid-liquid phase separation (LLPS) into a dense and a dilute
phase — from sequence and structure alone.

> **Status:** the full pipeline (featurization, model, dataset splitting) is
> implemented and tested; training is pending assembly of a labeled
> $C_{sat}$ dataset. See `report/main.pdf` for the literature review and
> design rationale behind each modeling choice.

## Approach

Three feature sources are concatenated and passed through an MLP regression
head (`src/models/csat_model.py`):

- **Sequence embeddings** — per-residue ESM-2 representations
  (`src/features/esm_embedder.py`), mean-pooled to a sequence-level vector.
- **Structural features** — parsed from AlphaFold3 `.cif`/`.pdb` outputs
  (`src/features/af3_parser.py`, `af3_embedder.py`): per-residue pLDDT,
  inter-residue Cα distances, and contact maps at an 8 Å threshold.
- **Sticker-spacer physics features** (`src/features/sticker_spacer.py`) —
  engineered features grounded in the CASPULE sticker-spacer model
  (Chattaraj et al., 2025), which partitions residues into aromatic/charged
  "stickers" that drive phase separation via specific interactions, and
  "spacers" that tune non-specific cohesion. These give the model
  physics-interpretable signal alongside the learned ESM-2 representation.

Dataset splits are built by clustering sequences at a 30% identity threshold
via DIAMOND DeepClust (Buchfink et al., 2026) to prevent train/test leakage
from near-duplicate sequences — standard practice for sequence-based
regression that's easy to get wrong.

$C_{sat}$ is regressed in log10 space to handle its wide dynamic range
across proteins.

## Structure

```
src/
├── features/    # ESM-2 + AF3 + sticker-spacer feature extraction
└── models/      # AF3 encoder, Csat regression model
scripts/         # featurize, extract_esm_embeddings, extract_af3_embeddings,
                 # prepare_dataset, evaluate_consistency
configs/         # training config (train.yaml)
report/          # literature review + design rationale (main.pdf)
```

## Stack

`Python 3.10+` · `PyTorch` · `ESM-2` (`fair-esm` / `transformers`) ·
`biopython` / `biotite` · `wandb`

## Running it

```bash
pip install -r requirements.txt
python scripts/featurize.py
python train.py --config configs/train.yaml
```
