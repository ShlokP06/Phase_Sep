"""Two-stage training for the physics-informed Csat predictor.

Stage 1 — Pre-train on all data (CALVADOS-simulated + experimental):
  python train.py --config configs/train.yaml --stage 1

Stage 2 — Fine-tune on experimental data only:
  python train.py --config configs/train.yaml --stage 2 \
      --init_from checkpoints/stage1_pretrain.pt

Ablation study (trains 5 model variants automatically):
  python train.py --config configs/train.yaml --stage 2 --ablation
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
import wandb
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from src.data.dataset import CsatDataset
from src.models.af3_encoder import AF3EmbeddingEncoder
from src.models.csat_model import CsatPredictor


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ── Collate ───────────────────────────────────────────────────────────────────

def collate_fn(batch: list[dict]) -> dict:
    physics = torch.stack([b["physics"] for b in batch])
    csat    = torch.stack([b["csat_log10"] for b in batch])

    esm = None
    if batch[0]["esm_embedding"] is not None:
        try:
            esm = torch.stack([b["esm_embedding"] for b in batch])
        except Exception:
            pass

    af3 = None
    if batch[0]["af3_features"] is not None:
        try:
            keys = [k for k, v in batch[0]["af3_features"].items()
                    if isinstance(v, torch.Tensor)]
            af3 = {k: torch.stack([b["af3_features"][k] for b in batch]) for k in keys}
        except Exception:
            pass

    return {
        "physics":       physics,
        "esm_embedding": esm,
        "af3_features":  af3,
        "csat_log10":    csat,
    }


# ── Evaluate ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model: CsatPredictor,
    encoder: AF3EmbeddingEncoder | None,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    if encoder is not None:
        encoder.eval()

    preds, targets, total_mse, total_mono = [], [], 0.0, 0.0
    for batch in tqdm(loader, desc="eval", leave=False):
        physics = batch["physics"].to(device)
        y       = batch["csat_log10"].to(device)
        esm     = batch["esm_embedding"].to(device) if batch["esm_embedding"] is not None else None
        af3_raw = {k: v.to(device) for k, v in batch["af3_features"].items()
                   if isinstance(v, torch.Tensor)} if batch["af3_features"] else None

        af3_vec = encoder(af3_raw) if (encoder is not None and af3_raw is not None) else None
        out     = model(physics, esm, af3_vec)

        _, info  = model.loss(out, y, physics)
        total_mse  += info["mse"]  * len(y)
        total_mono += info["mono_penalty"] * len(y)
        preds.extend(out.squeeze(1).cpu().numpy())
        targets.extend(y.cpu().numpy())

    n = len(loader.dataset)
    r_val,  _ = pearsonr(targets, preds)
    rho_val, _ = spearmanr(targets, preds)
    rmse = float(np.sqrt(total_mse / n))
    return {
        "loss":         (total_mse + total_mono) / n,
        "mse":          total_mse / n,
        "rmse":         rmse,
        "pearson_r":    r_val,
        "spearman_rho": rho_val,
    }


# ── Build loaders from dataset ────────────────────────────────────────────────

def _make_loaders(
    dataset: CsatDataset,
    cfg: dict,
    use_split_column: bool,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    bs = cfg["train"]["batch_size"]
    seed = cfg["train"]["seed"]

    if use_split_column and "split" in dataset.df.columns:
        train_ds = dataset.split("train")
        val_ds   = dataset.split("val")
        test_ds  = dataset.split("test")
    else:
        indices = list(range(len(dataset)))
        train_idx, test_idx = train_test_split(
            indices, test_size=cfg["data"]["test_size"], random_state=seed)
        train_idx, val_idx = train_test_split(
            train_idx,
            test_size=cfg["data"]["val_size"] / (1 - cfg["data"]["test_size"]),
            random_state=seed)
        train_ds = Subset(dataset, train_idx)
        val_ds   = Subset(dataset, val_idx)
        test_ds  = Subset(dataset, test_idx)

    kw = dict(collate_fn=collate_fn, num_workers=0, pin_memory=True)
    return (
        DataLoader(train_ds, batch_size=bs, shuffle=True,  **kw),
        DataLoader(val_ds,   batch_size=bs, shuffle=False, **kw),
        DataLoader(test_ds,  batch_size=bs, shuffle=False, **kw),
    )


# ── Single training run ───────────────────────────────────────────────────────

def train_one_stage(
    cfg: dict,
    stage_cfg: dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    init_from: str | None,
    freeze_physics: bool,
    run_name: str,
) -> tuple[CsatPredictor, AF3EmbeddingEncoder]:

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
        lambda_mono=cfg["train"].get("lambda_mono", 0.1),
    ).to(device)

    if init_from:
        ckpt = torch.load(init_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        encoder.load_state_dict(ckpt["encoder"])
        tqdm.write(f"Loaded checkpoint: {init_from}")

    if freeze_physics:
        for p in model.physics_encoder.parameters():
            p.requires_grad_(False)
        tqdm.write("Physics encoder frozen for warm-up epochs")

    params = list(model.parameters()) + list(encoder.parameters())
    optimizer = torch.optim.AdamW(
        params, lr=stage_cfg["lr"], weight_decay=cfg["train"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=stage_cfg["epochs"])

    best_val_r = -float("inf")
    ckpt_dir = Path(cfg.get("checkpoints_dir", "checkpoints"))
    ckpt_dir.mkdir(exist_ok=True)
    best_path = ckpt_dir / f"{run_name}_best.pt"

    unfreeze_epoch = stage_cfg.get("unfreeze_physics_epoch", 10)

    epoch_bar = tqdm(range(1, stage_cfg["epochs"] + 1), desc=run_name, unit="epoch")
    for epoch in epoch_bar:

        # Unfreeze physics encoder after warm-up
        if freeze_physics and epoch == unfreeze_epoch:
            for p in model.physics_encoder.parameters():
                p.requires_grad_(True)
            tqdm.write(f"Epoch {epoch}: physics encoder unfrozen")
            optimizer = torch.optim.AdamW(
                list(model.parameters()) + list(encoder.parameters()),
                lr=stage_cfg["lr"] / 5,
                weight_decay=cfg["train"]["weight_decay"])

        model.train()
        encoder.train()
        train_loss = 0.0

        for batch in tqdm(train_loader, desc=f"  train e{epoch}", leave=False):
            physics = batch["physics"].to(device)
            y       = batch["csat_log10"].to(device)
            esm     = batch["esm_embedding"].to(device) if batch["esm_embedding"] is not None else None
            af3_raw = {k: v.to(device) for k, v in batch["af3_features"].items()
                       if isinstance(v, torch.Tensor)} if batch["af3_features"] else None

            optimizer.zero_grad()
            af3_vec = encoder(af3_raw) if af3_raw else None
            out = model(physics, esm, af3_vec)
            loss, _ = model.loss(out, y, physics)
            loss.backward()
            nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(y)

        train_loss /= len(train_loader.dataset)
        val_metrics = evaluate(model, encoder, val_loader, device)
        scheduler.step()

        wandb.log({
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        })
        epoch_bar.set_postfix({
            "train": f"{train_loss:.4f}",
            "rmse":  f"{val_metrics['rmse']:.4f}",
            "r":     f"{val_metrics['pearson_r']:.4f}",
            "ρ":     f"{val_metrics['spearman_rho']:.4f}",
        })
        tqdm.write(f"[{run_name}] Epoch {epoch:03d} | train {train_loss:.4f} "
                   f"| val_rmse {val_metrics['rmse']:.4f} "
                   f"| val_r {val_metrics['pearson_r']:.4f} "
                   f"| val_ρ {val_metrics['spearman_rho']:.4f}")

        if val_metrics["pearson_r"] > best_val_r:
            best_val_r = val_metrics["pearson_r"]
            torch.save({"model": model.state_dict(),
                        "encoder": encoder.state_dict(),
                        "cfg": cfg,
                        "val_metrics": val_metrics}, best_path)

    tqdm.write(f"Best val Pearson R: {best_val_r:.4f}  →  {best_path}")
    return model, encoder


# ── Ablation study ────────────────────────────────────────────────────────────

ABLATION_VARIANTS = {
    "physics_only":    dict(use_esm=False, use_af3=False),
    "esm_only":        dict(use_esm=True,  use_af3=False, use_physics=False),
    "physics_esm":     dict(use_esm=True,  use_af3=False),
    "physics_af3":     dict(use_esm=False, use_af3=True),
    "physics_esm_af3": dict(use_esm=True,  use_af3=True),
}


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    required=True)
    parser.add_argument("--stage",     type=int, choices=[1, 2], default=2,
                        help="1=pre-train on all data, 2=fine-tune on experimental")
    parser.add_argument("--init_from", default=None,
                        help="Checkpoint to initialise from (for stage 2)")
    parser.add_argument("--ablation",  action="store_true",
                        help="Run all 5 ablation variants (stage 2 only)")
    parser.add_argument("--debug",     action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load dataset ──
    full_dataset = CsatDataset.from_csv(cfg["data"]["csv_path"])

    if args.stage == 1:
        # Pre-train: use ALL data (simulated + experimental)
        stage_dataset = full_dataset
        stage_cfg = cfg["train"]["stage1"]
        run_name = "stage1_pretrain"
        freeze_physics = False
    else:
        # Fine-tune: experimental only
        stage_dataset = full_dataset.experimental_only()
        stage_cfg = cfg["train"]["stage2"]
        run_name = "stage2_finetune"
        freeze_physics = True

    if args.max_samples:
        idx = list(range(min(args.max_samples, len(stage_dataset))))
        from torch.utils.data import Subset
        stage_dataset = Subset(stage_dataset, idx)

    wandb.init(project="csat-llps", name=run_name, config=cfg)

    train_loader, val_loader, test_loader = _make_loaders(
        stage_dataset if not hasattr(stage_dataset, "dataset") else stage_dataset.dataset,
        cfg,
        use_split_column=(args.stage == 2),
    )

    print(f"Stage {args.stage} | train={len(train_loader.dataset)} "
          f"val={len(val_loader.dataset)} test={len(test_loader.dataset)}")

    model, encoder = train_one_stage(
        cfg=cfg,
        stage_cfg=stage_cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        init_from=args.init_from,
        freeze_physics=freeze_physics,
        run_name=run_name,
    )

    # ── Test set evaluation ──
    best_ckpt = Path(cfg.get("checkpoints_dir", "checkpoints")) / f"{run_name}_best.pt"
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    encoder.load_state_dict(ckpt["encoder"])

    test_metrics = evaluate(model, encoder, test_loader, device)
    wandb.log({f"test_{k}": v for k, v in test_metrics.items()})
    print("\nTest results:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    wandb.finish()


if __name__ == "__main__":
    main()
