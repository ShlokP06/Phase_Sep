import torch
import torch.nn as nn


class AF3StructureEncoder(nn.Module):
    """Encodes raw AF3 feature dict to a fixed-size (B, af3_dim) vector."""

    def __init__(self, af3_dim=64, cnn_channels=32, cnn_kernel=5):
        super().__init__()
        # 1D CNN over pLDDT sequence (1 channel in)
        self.plddt_cnn = nn.Sequential(
            nn.Conv1d(1, cnn_channels, kernel_size=cnn_kernel, padding=cnn_kernel // 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # → (B, cnn_channels, 1)
        )

        # contact map statistics: mean, std, fraction → 3 scalars
        contact_stat_dim = 3

        self.head = nn.Sequential(
            nn.Linear(cnn_channels + contact_stat_dim, af3_dim),
            nn.ReLU(),
        )

    def forward(self, feature_dict):
        """
        feature_dict keys used: 'plddt' (B,N) or (N,), 'contact_map' (B,N,N) or (N,N)
        Returns (B, af3_dim).
        """
        plddt = feature_dict["plddt"]
        contact_map = feature_dict["contact_map"]

        # handle unbatched inputs
        if plddt.dim() == 1:
            plddt = plddt.unsqueeze(0)          # (1, N)
        if contact_map.dim() == 2:
            contact_map = contact_map.unsqueeze(0)  # (1, N, N)

        B = plddt.shape[0]

        # pLDDT branch: (B, 1, N) → CNN → (B, cnn_channels)
        plddt_in = plddt.unsqueeze(1)                           # (B, 1, N)
        plddt_feat = self.plddt_cnn(plddt_in).squeeze(-1)       # (B, cnn_channels)

        # contact map statistics
        flat = contact_map.view(B, -1).float()
        c_mean = flat.mean(dim=1, keepdim=True)
        c_std = flat.std(dim=1, keepdim=True)
        c_frac = c_mean  # fraction of contacts == mean of binary map
        contact_stats = torch.cat([c_mean, c_std, c_frac], dim=1)  # (B, 3)

        x = torch.cat([plddt_feat, contact_stats], dim=1)
        return self.head(x)  # (B, af3_dim)
