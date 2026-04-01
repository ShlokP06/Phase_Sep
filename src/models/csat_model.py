import torch
import torch.nn as nn


class CsatPredictor(nn.Module):
    def __init__(self, esm_dim=1280, af3_dim=64, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.esm_proj = nn.Linear(esm_dim, hidden_dim)
        self.af3_proj = nn.Linear(af3_dim, hidden_dim)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, esm_embedding, af3_features):
        # esm_embedding: (B, esm_dim), af3_features: (B, af3_dim)
        e = self.esm_proj(esm_embedding)       # (B, hidden_dim)
        a = self.af3_proj(af3_features)         # (B, hidden_dim)
        x = torch.cat([e, a], dim=-1)           # (B, hidden_dim*2)
        return self.mlp(x)                      # (B, 1)
