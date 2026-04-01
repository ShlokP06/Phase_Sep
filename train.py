import argparse
import random
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split
import wandb

from src.data.dataset import CsatDataset
from src.models.csat_model import CsatPredictor
from src.models.af3_encoder import AF3StructureEncoder


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    # only handle samples that have both embeddings ready
    csat = torch.stack([b["csat_log10"] for b in batch])
    esm = torch.stack([b["esm_embedding"] for b in batch])
    # af3_features is a dict of tensors; stack each key
    af3_keys = [k for k in batch[0]["af3_features"] if isinstance(batch[0]["af3_features"][k], torch.Tensor)]
    af3 = {k: torch.stack([b["af3_features"][k] for b in batch]) for k in af3_keys}
    return {"esm_embedding": esm, "af3_features": af3, "csat_log10": csat}


def evaluate(model, encoder, loader, criterion, device):
    model.eval()
    encoder.eval()
    total_loss, preds, targets = 0.0, [], []
    with torch.no_grad():
        for batch in loader:
            esm = batch["esm_embedding"].to(device)
            af3_raw = {k: v.to(device) for k, v in batch["af3_features"].items()
                       if isinstance(v, torch.Tensor)}
            y = batch["csat_log10"].to(device)

            af3_vec = encoder(af3_raw)
            out = model(esm, af3_vec).squeeze(1)
            total_loss += criterion(out, y).item() * len(y)
            preds.extend(out.cpu().numpy())
            targets.extend(y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    r, _ = pearsonr(targets, preds)
    return avg_loss, r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wandb.init(project="csat-llps", config=cfg)

    # --- data ---
    dataset = CsatDataset.from_csv(cfg["data"]["csv_path"])
    n = len(dataset)
    indices = list(range(n))

    test_size = cfg["data"]["test_size"]
    val_size = cfg["data"]["val_size"]

    train_idx, test_idx = train_test_split(indices, test_size=test_size,
                                           random_state=cfg["train"]["seed"])
    train_idx, val_idx = train_test_split(train_idx,
                                          test_size=val_size / (1 - test_size),
                                          random_state=cfg["train"]["seed"])

    train_loader = DataLoader(Subset(dataset, train_idx),
                              batch_size=cfg["train"]["batch_size"],
                              shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(Subset(dataset, val_idx),
                            batch_size=cfg["train"]["batch_size"],
                            shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(Subset(dataset, test_idx),
                             batch_size=cfg["train"]["batch_size"],
                             shuffle=False, collate_fn=collate_fn)

    # --- model ---
    encoder = AF3StructureEncoder(af3_dim=cfg["model"]["af3_dim"]).to(device)
    model = CsatPredictor(
        esm_dim=cfg["model"]["esm_dim"],
        af3_dim=cfg["model"]["af3_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    params = list(model.parameters()) + list(encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg["train"]["lr"],
                                  weight_decay=cfg["train"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["train"]["epochs"]
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        encoder.train()
        train_loss = 0.0
        for batch in train_loader:
            esm = batch["esm_embedding"].to(device)
            af3_raw = {k: v.to(device) for k, v in batch["af3_features"].items()
                       if isinstance(v, torch.Tensor)}
            y = batch["csat_log10"].to(device)

            optimizer.zero_grad()
            af3_vec = encoder(af3_raw)
            out = model(esm, af3_vec).squeeze(1)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)

        train_loss /= len(train_loader.dataset)
        val_loss, val_r = evaluate(model, encoder, val_loader, criterion, device)
        scheduler.step()

        wandb.log({"epoch": epoch, "train_loss": train_loss,
                   "val_loss": val_loss, "val_pearson_r": val_r})
        print(f"Epoch {epoch:03d} | train {train_loss:.4f} | val {val_loss:.4f} | r {val_r:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model": model.state_dict(),
                        "encoder": encoder.state_dict(),
                        "cfg": cfg}, "best_checkpoint.pt")

    test_loss, test_r = evaluate(model, encoder, test_loader, criterion, device)
    wandb.log({"test_loss": test_loss, "test_pearson_r": test_r})
    print(f"Test | loss {test_loss:.4f} | r {test_r:.4f}")
    wandb.finish()


if __name__ == "__main__":
    main()
