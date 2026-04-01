# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

Predict the saturation concentration (Csat) for protein chains — the concentration at which a protein undergoes liquid-liquid phase separation (LLPS) into a dense and a dilute phase. The model combines:
- **Sequence features**: from pretrained protein language models (e.g. ESM-2)
- **Structural geometry features**: from AlphaFold3 outputs (pLDDT scores, contact maps, inter-residue distances)
- **Regression target**: log-transformed Csat values (µM or mg/mL depending on the dataset)

## Stack

- Python 3.10+
- PyTorch (training, model definition)
- `fair-esm` or `transformers` (ESM-2 embeddings)
- `biotite` or `biopython` (sequence/structure parsing)
- `numpy`, `pandas`, `scipy`
- `wandb` or `tensorboard` for experiment tracking

## Intended Architecture

```
proteins_sep/
├── data/               # Raw and processed datasets (not committed if large)
│   ├── raw/            # Downloaded Csat datasets, AF3 outputs (.cif/.pdb)
│   └── processed/      # Featurized tensors (.pt files)
├── src/
│   ├── data/           # Dataset classes, featurization, data loaders
│   ├── models/         # Model definitions (encoder, regression head, full model)
│   ├── features/       # ESM embedding extraction, AF3 feature parsing
│   └── utils/          # Metrics, logging, misc helpers
├── scripts/            # One-off scripts: featurize, download, evaluate
├── configs/            # YAML configs for hyperparameters and experiments
├── notebooks/          # EDA and result visualization
└── train.py            # Main training entry point
```

## Common Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Featurize raw data
python scripts/featurize.py --config configs/featurize.yaml

# Train a model
python train.py --config configs/train.yaml

# Run a single experiment with overrides
python train.py --config configs/train.yaml model.hidden_dim=256 train.lr=1e-4

# Evaluate a checkpoint
python scripts/evaluate.py --checkpoint outputs/run_name/best.pt

# Run tests
pytest tests/
```

## Key Design Decisions

- **Target variable**: Csat is log10-transformed before regression to handle the wide dynamic range across proteins.
- **AF3 features**: Parse `.cif` or `.pdb` outputs from AlphaFold3; extract per-residue pLDDT, inter-residue Cα distances, and contact maps at a defined threshold (e.g. 8 Å).
- **ESM embeddings**: Extract per-residue representations from ESM-2 (e.g. `esm2_t33_650M_UR50D`); mean-pool or use CLS token for sequence-level features.
- **Sticker-spacer features** (`src/features/sticker_spacer.py`): Engineered features grounded in the CASPULE sticker-spacer model (Chattaraj et al. 2025). Stickers = aromatic (F,Y,W) + charged (K,R,D,E) residues driving phase separation via specific Es bonds; spacers tune non-specific Ens cohesion. Features approximate Es (aromatic fraction, charge patterning κ) and Ens (hydrophobic fraction). These complement ESM-2 with physics-interpretable inputs.
- **Model input**: Concatenate pooled ESM embedding + AF3 structural features + sticker-spacer scalar features; pass through MLP regression head.
- **Dataset splits**: Split by sequence identity clusters at 30% threshold using DIAMOND DeepClust (Buchfink et al. 2026, faster than MMseqs2) or MMseqs2 to avoid data leakage.
