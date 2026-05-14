"""Load DeepMind AlphaFold3 parameters and run trunk Pairformer for feature extraction.

The af3.bin file uses a custom binary format:
  For each record:
    [n1: u32][n2: u32][dtype_len: u32][ndim: u32][total_bytes: u32]  (20 bytes)
    [key1: n1 bytes][key2: n2 bytes][dtype_name: dtype_len bytes]
    [shape_dims: ndim * u32]
    [tensor_data: total_bytes bytes, C-contiguous]

The trunk Pairformer has 48 layers: single_dim=384, pair_dim=128.
For single-sequence mode (no MSA/templates), we accept pre-computed ESM-2
per-residue embeddings (N, 1280) and contact maps (N, N) as input.
"""
import math
import struct
from pathlib import Path
from typing import Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_DTYPE_MAP = {
    "float32": (torch.float32, np.float32),
    "float16": (torch.float16, np.float16),
    "bfloat16": (torch.bfloat16, None),   # raw uint16 bytes, view as bfloat16
    "uint8":   (torch.uint8,   np.uint8),
    "int32":   (torch.int32,   np.int32),
    "int64":   (torch.int64,   np.int64),
}


def load_af3_params(path: Union[str, Path]) -> dict[str, torch.Tensor]:
    """Parse af3.bin into {key1/key2: float32 tensor}."""
    with open(path, "rb") as f:
        data = f.read()

    params: dict[str, torch.Tensor] = {}
    pos = 0
    while pos + 20 <= len(data):
        try:
            n1, n2, dl, nd, total_bytes = struct.unpack_from("<5I", data, pos)
            pos += 20
            key1 = data[pos : pos + n1].decode("utf-8");  pos += n1
            key2 = data[pos : pos + n2].decode("utf-8");  pos += n2
            dtype_str = data[pos : pos + dl].decode("utf-8"); pos += dl
            shape = struct.unpack_from(f"<{nd}I", data, pos); pos += 4 * nd
            raw = data[pos : pos + total_bytes];  pos += total_bytes

            if dtype_str == "bfloat16":
                arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
                tensor = torch.from_numpy(arr).view(torch.bfloat16).float()
            else:
                _, np_dtype = _DTYPE_MAP[dtype_str]
                arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape).copy()
                tensor = torch.from_numpy(arr).float()

            params[f"{key1}/{key2}"] = tensor
        except (struct.error, UnicodeDecodeError, KeyError):
            break

    return params


def _layer_norm(x: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Manual layer norm to avoid gamma/beta confusion with AF3 naming."""
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return scale * (x - mean) / (var + 1e-5).sqrt() + offset


class PairformerLayer(nn.Module):
    """One trunk Pairformer layer.

    Implements:
      1. Single self-attention with pair bias
      2. Pair row attention  (pair_attention1)
      3. Pair column attention (pair_attention2)
      4. Single SwiGLU transition
      5. Pair SwiGLU transition

    Triangle multiplication is intentionally omitted for simplicity.
    """

    SINGLE_DIM = 384
    PAIR_DIM   = 128
    SINGLE_HEADS = 16
    SINGLE_HEAD_DIM = 24
    PAIR_HEADS = 4
    PAIR_HEAD_DIM = 32

    def __init__(self) -> None:
        super().__init__()
        sd, pd = self.SINGLE_DIM, self.PAIR_DIM
        sh, shd = self.SINGLE_HEADS, self.SINGLE_HEAD_DIM
        ph, phd = self.PAIR_HEADS, self.PAIR_HEAD_DIM

        # ── single attention ──────────────────────────────────────────────
        self.sa_ln_scale  = nn.Parameter(torch.ones(sd))
        self.sa_ln_offset = nn.Parameter(torch.zeros(sd))
        self.sa_q_w  = nn.Parameter(torch.empty(sd, sh * shd))
        self.sa_q_b  = nn.Parameter(torch.zeros(sh * shd))
        self.sa_k_w  = nn.Parameter(torch.empty(sd, sh * shd))
        self.sa_v_w  = nn.Parameter(torch.empty(sd, sh * shd))
        self.sa_gate_w  = nn.Parameter(torch.empty(sd, sd))
        self.sa_out_w   = nn.Parameter(torch.empty(sd, sd))
        self.sa_pb_ln_scale  = nn.Parameter(torch.ones(pd))
        self.sa_pb_ln_offset = nn.Parameter(torch.zeros(pd))
        self.sa_pb_w  = nn.Parameter(torch.empty(pd, sh))

        # ── pair row attention (attention1) ───────────────────────────────
        self.pa1_ln_scale  = nn.Parameter(torch.ones(pd))
        self.pa1_ln_offset = nn.Parameter(torch.zeros(pd))
        self.pa1_q_w  = nn.Parameter(torch.empty(pd, ph * phd))
        self.pa1_k_w  = nn.Parameter(torch.empty(pd, ph * phd))
        self.pa1_v_w  = nn.Parameter(torch.empty(pd, ph * phd))
        self.pa1_pb_w = nn.Parameter(torch.empty(pd, ph))
        self.pa1_gate_w = nn.Parameter(torch.empty(pd, pd))
        self.pa1_out_w  = nn.Parameter(torch.empty(pd, pd))

        # ── pair col attention (attention2) ───────────────────────────────
        self.pa2_ln_scale  = nn.Parameter(torch.ones(pd))
        self.pa2_ln_offset = nn.Parameter(torch.zeros(pd))
        self.pa2_q_w  = nn.Parameter(torch.empty(pd, ph * phd))
        self.pa2_k_w  = nn.Parameter(torch.empty(pd, ph * phd))
        self.pa2_v_w  = nn.Parameter(torch.empty(pd, ph * phd))
        self.pa2_pb_w = nn.Parameter(torch.empty(pd, ph))
        self.pa2_gate_w = nn.Parameter(torch.empty(pd, pd))
        self.pa2_out_w  = nn.Parameter(torch.empty(pd, pd))

        # ── single transition (SwiGLU) ────────────────────────────────────
        self.st_ln_scale  = nn.Parameter(torch.ones(sd))
        self.st_ln_offset = nn.Parameter(torch.zeros(sd))
        self.st_w1 = nn.Parameter(torch.empty(sd, 3072))   # 8× expansion
        self.st_w2 = nn.Parameter(torch.empty(1536, sd))

        # ── pair transition (SwiGLU) ──────────────────────────────────────
        self.pt_ln_scale  = nn.Parameter(torch.ones(pd))
        self.pt_ln_offset = nn.Parameter(torch.zeros(pd))
        self.pt_w1 = nn.Parameter(torch.empty(pd, 1024))   # 8× expansion
        self.pt_w2 = nn.Parameter(torch.empty(512, pd))

        nn.init.xavier_uniform_(self.sa_q_w); nn.init.xavier_uniform_(self.sa_k_w)
        nn.init.xavier_uniform_(self.sa_v_w); nn.init.xavier_uniform_(self.sa_gate_w)
        nn.init.xavier_uniform_(self.sa_out_w); nn.init.xavier_uniform_(self.sa_pb_w)
        nn.init.xavier_uniform_(self.st_w1); nn.init.xavier_uniform_(self.st_w2)
        for w in [self.pa1_q_w, self.pa1_k_w, self.pa1_v_w, self.pa1_pb_w,
                  self.pa1_gate_w, self.pa1_out_w,
                  self.pa2_q_w, self.pa2_k_w, self.pa2_v_w, self.pa2_pb_w,
                  self.pa2_gate_w, self.pa2_out_w, self.pt_w1, self.pt_w2]:
            nn.init.xavier_uniform_(w)

    # ── helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _gated_attention(
        x: torch.Tensor,        # (N, D)
        q_w, k_w, v_w,          # (D, H*Dh), bias_q may be None
        gate_w, out_w,           # (D, D)
        pb_logits: torch.Tensor, # (N, N, H) bias
        q_b=None,
        num_heads: int = 4,
        head_dim: int = 32,
    ) -> torch.Tensor:
        N, D = x.shape
        scale = 1.0 / math.sqrt(head_dim)
        q = x @ q_w                      # (N, H*Dh)
        if q_b is not None:
            q = q + q_b
        q = q.view(N, num_heads, head_dim)  # (N, H, Dh)
        k = (x @ k_w).view(N, num_heads, head_dim)
        v = (x @ v_w).view(N, num_heads, head_dim)
        gate = torch.sigmoid(x @ gate_w)      # (N, D)

        # logits: (H, N, N)
        logits = torch.einsum("nhd,mhd->hnm", q, k) * scale
        logits = logits + pb_logits.permute(2, 0, 1)  # + (H, N, N)
        attn = F.softmax(logits, dim=-1)              # (H, N, N)
        out = torch.einsum("hnm,mhd->nhd", attn, v).reshape(N, D)  # (N, D)
        return (gate * out) @ out_w                   # (N, D)

    @staticmethod
    def _swiglu(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        h = x @ w1               # (N, 2*inner)
        a, b = h.chunk(2, dim=-1)
        return F.silu(a) * b @ w2  # (N, inner) → (N, D)

    # ── forward ────────────────────────────────────────────────────────────

    def forward(
        self,
        m: torch.Tensor,   # (N, 384) single representation
        z: torch.Tensor,   # (N, N, 128) pair representation
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N = m.shape[0]
        H_s, Dh_s = self.SINGLE_HEADS, self.SINGLE_HEAD_DIM
        H_p, Dh_p = self.PAIR_HEADS, self.PAIR_HEAD_DIM

        # ── 1. single attention with pair bias ─────────────────────────
        z_pb = _layer_norm(z, self.sa_pb_ln_scale, self.sa_pb_ln_offset)
        pair_bias_s = z_pb @ self.sa_pb_w               # (N, N, H_s)

        m_normed = _layer_norm(m, self.sa_ln_scale, self.sa_ln_offset)
        sa_out = self._gated_attention(
            m_normed, self.sa_q_w, self.sa_k_w, self.sa_v_w,
            self.sa_gate_w, self.sa_out_w,
            pb_logits=pair_bias_s,
            q_b=self.sa_q_b,
            num_heads=H_s, head_dim=Dh_s,
        )
        m = m + sa_out

        # ── 2. pair row attention ──────────────────────────────────────
        z_n1 = _layer_norm(z, self.pa1_ln_scale, self.pa1_ln_offset)
        # For each row i, attend over columns j
        pa1_out = torch.zeros_like(z)
        pb1 = z_n1 @ self.pa1_pb_w                     # (N, N, H_p)
        for i in range(N):
            row = z_n1[i]                              # (N, pd)
            pb_row = pb1[i]                            # (N, H_p)
            pb_row_mat = torch.zeros(N, N, H_p, device=z.device)
            pb_row_mat[i] = pb_row                     # broadcast bias along keys
            pa1_out[i] = self._gated_attention(
                row, self.pa1_q_w, self.pa1_k_w, self.pa1_v_w,
                self.pa1_gate_w, self.pa1_out_w,
                pb_logits=pb_row.unsqueeze(0).expand(N, -1, -1),
                num_heads=H_p, head_dim=Dh_p,
            )
        z = z + pa1_out

        # ── 3. pair column attention ───────────────────────────────────
        z_n2 = _layer_norm(z, self.pa2_ln_scale, self.pa2_ln_offset)
        pa2_out = torch.zeros_like(z)
        pb2 = z_n2 @ self.pa2_pb_w                     # (N, N, H_p)
        for j in range(N):
            col = z_n2[:, j, :]                        # (N, pd)
            pa2_out[:, j, :] = self._gated_attention(
                col, self.pa2_q_w, self.pa2_k_w, self.pa2_v_w,
                self.pa2_gate_w, self.pa2_out_w,
                pb_logits=pb2[:, j, :].unsqueeze(1).expand(-1, N, -1),
                num_heads=H_p, head_dim=Dh_p,
            )
        z = z + pa2_out

        # ── 4. single transition (SwiGLU) ──────────────────────────────
        m_n = _layer_norm(m, self.st_ln_scale, self.st_ln_offset)
        m = m + self._swiglu(m_n, self.st_w1, self.st_w2)

        # ── 5. pair transition (SwiGLU) ────────────────────────────────
        z_flat = z.view(N * N, -1)
        z_n = _layer_norm(z_flat, self.pt_ln_scale, self.pt_ln_offset)
        z_flat = z_flat + self._swiglu(z_n, self.pt_w1, self.pt_w2)
        z = z_flat.view(N, N, -1)

        return m, z


def _load_layer_weights(layer: PairformerLayer, params: dict, layer_idx: int) -> None:
    """Copy AF3 trunk_pairformer weights for layer_idx into a PairformerLayer."""
    prefix = "diffuser/evoformer/__layer_stack_no_per_layer_1/trunk_pairformer"
    sd, pd = PairformerLayer.SINGLE_DIM, PairformerLayer.PAIR_DIM
    H_s, Dh_s = PairformerLayer.SINGLE_HEADS, PairformerLayer.SINGLE_HEAD_DIM
    H_p, Dh_p = PairformerLayer.PAIR_HEADS, PairformerLayer.PAIR_HEAD_DIM

    def p(name: str) -> torch.Tensor:
        return params[f"{prefix}/{name}"][layer_idx].contiguous()

    with torch.no_grad():
        # single attention
        layer.sa_ln_scale .copy_(p("single_attention_layer_norm/scale"))
        layer.sa_ln_offset.copy_(p("single_attention_layer_norm/offset"))
        layer.sa_q_w .copy_(p("single_attention_q_projection/weights").reshape(sd, H_s * Dh_s))
        layer.sa_q_b .copy_(p("single_attention_q_projection/bias").reshape(H_s * Dh_s))
        layer.sa_k_w .copy_(p("single_attention_k_projection/weights").reshape(sd, H_s * Dh_s))
        layer.sa_v_w .copy_(p("single_attention_v_projection/weights").reshape(sd, H_s * Dh_s))
        layer.sa_gate_w.copy_(p("single_attention_gating_query/weights"))
        layer.sa_out_w .copy_(p("single_attention_transition2/weights"))
        layer.sa_pb_ln_scale .copy_(p("single_pair_logits_norm/scale"))
        layer.sa_pb_ln_offset.copy_(p("single_pair_logits_norm/offset"))
        layer.sa_pb_w.copy_(p("single_pair_logits_projection/weights"))

        # pair row attention
        layer.pa1_ln_scale .copy_(p("pair_attention1/act_norm/scale"))
        layer.pa1_ln_offset.copy_(p("pair_attention1/act_norm/offset"))
        layer.pa1_q_w .copy_(p("pair_attention1/q_projection/weights").reshape(pd, H_p * Dh_p))
        layer.pa1_k_w .copy_(p("pair_attention1/k_projection/weights").reshape(pd, H_p * Dh_p))
        layer.pa1_v_w .copy_(p("pair_attention1/v_projection/weights").reshape(pd, H_p * Dh_p))
        layer.pa1_pb_w.copy_(p("pair_attention1/pair_bias_projection/weights"))
        layer.pa1_gate_w.copy_(p("pair_attention1/gating_query/weights"))
        layer.pa1_out_w .copy_(p("pair_attention1/output_projection/weights"))

        # pair col attention
        layer.pa2_ln_scale .copy_(p("pair_attention2/act_norm/scale"))
        layer.pa2_ln_offset.copy_(p("pair_attention2/act_norm/offset"))
        layer.pa2_q_w .copy_(p("pair_attention2/q_projection/weights").reshape(pd, H_p * Dh_p))
        layer.pa2_k_w .copy_(p("pair_attention2/k_projection/weights").reshape(pd, H_p * Dh_p))
        layer.pa2_v_w .copy_(p("pair_attention2/v_projection/weights").reshape(pd, H_p * Dh_p))
        layer.pa2_pb_w.copy_(p("pair_attention2/pair_bias_projection/weights"))
        layer.pa2_gate_w.copy_(p("pair_attention2/gating_query/weights"))
        layer.pa2_out_w .copy_(p("pair_attention2/output_projection/weights"))

        # single transition
        layer.st_ln_scale .copy_(p("single_transition/input_layer_norm/scale"))
        layer.st_ln_offset.copy_(p("single_transition/input_layer_norm/offset"))
        layer.st_w1.copy_(p("single_transition/transition1/weights"))
        layer.st_w2.copy_(p("single_transition/transition2/weights"))

        # pair transition
        layer.pt_ln_scale .copy_(p("pair_transition/input_layer_norm/scale"))
        layer.pt_ln_offset.copy_(p("pair_transition/input_layer_norm/offset"))
        layer.pt_w1.copy_(p("pair_transition/transition1/weights"))
        layer.pt_w2.copy_(p("pair_transition/transition2/weights"))


class AF3TrunkEncoder(nn.Module):
    """Projects ESM-2 + contact-map features through AF3's Pairformer, then pools.

    Args:
        af3_bin: path to af3.bin model weights
        esm_dim: input ESM-2 embedding dimension (default 1280)
        num_layers: number of trunk Pairformer layers to use (1-48)
        af3_out_dim: final output dimension after pooling + projection
    """

    SINGLE_DIM = 384
    PAIR_DIM   = 128

    def __init__(
        self,
        af3_bin: Union[str, Path],
        esm_dim: int = 1280,
        num_layers: int = 4,
        af3_out_dim: int = 64,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers

        # Project ESM-2 per-residue embeddings → AF3 single rep
        self.esm_proj = nn.Linear(esm_dim, self.SINGLE_DIM, bias=False)
        # Project contact map (scalar) → AF3 pair rep
        self.contact_proj = nn.Linear(1, self.PAIR_DIM, bias=True)

        # Pairformer layers
        self.layers = nn.ModuleList([PairformerLayer() for _ in range(num_layers)])

        # Pooling heads
        # single: mean → (SINGLE_DIM,) → project → af3_out_dim
        # pair: mean + std → (2*PAIR_DIM,) → project → af3_out_dim
        self.single_head = nn.Sequential(
            nn.LayerNorm(self.SINGLE_DIM),
            nn.Linear(self.SINGLE_DIM, af3_out_dim),
            nn.ReLU(),
        )
        self.pair_head = nn.Sequential(
            nn.LayerNorm(2 * self.PAIR_DIM),
            nn.Linear(2 * self.PAIR_DIM, af3_out_dim),
            nn.ReLU(),
        )
        self.fuse = nn.Linear(2 * af3_out_dim, af3_out_dim)

        # Load AF3 weights
        if af3_bin is not None:
            params = load_af3_params(af3_bin)
            for i, layer in enumerate(self.layers):
                _load_layer_weights(layer, params, layer_idx=i)

    def forward(
        self,
        esm_per_residue: torch.Tensor,    # (N, esm_dim)
        contact_map: torch.Tensor,         # (N, N) binary
    ) -> dict[str, torch.Tensor]:
        """Returns {'af3_single': (384,), 'af3_pair_stats': (256,)}."""
        m = self.esm_proj(esm_per_residue)                # (N, 384)
        z = self.contact_proj(contact_map.unsqueeze(-1))  # (N, N, 128)

        for layer in self.layers:
            m, z = layer(m, z)

        single_pooled = m.mean(dim=0)                     # (384,)
        pair_mean = z.mean(dim=(0, 1))                    # (128,)
        pair_std  = z.std(dim=(0, 1))                     # (128,)
        pair_stats = torch.cat([pair_mean, pair_std])     # (256,)

        single_out = self.single_head(single_pooled.unsqueeze(0)).squeeze(0)  # (af3_out_dim,)
        pair_out   = self.pair_head(pair_stats.unsqueeze(0)).squeeze(0)       # (af3_out_dim,)
        fused = self.fuse(torch.cat([single_out, pair_out]))                  # (af3_out_dim,)

        return {
            "af3_single": single_pooled,    # (384,)  — raw pooled single rep
            "af3_pair_stats": pair_stats,   # (256,)  — raw pooled pair stats
            "af3_fused": fused,             # (af3_out_dim,) — projected, ready for CsatPredictor
        }


class AF3Embedder:
    """Stateless helper for offline featurization: runs AF3TrunkEncoder per protein."""

    def __init__(
        self,
        af3_bin: Union[str, Path],
        esm_dim: int = 1280,
        num_layers: int = 4,
        af3_out_dim: int = 64,
        device: str = "cpu",
    ) -> None:
        self.device = device
        self.model = AF3TrunkEncoder(
            af3_bin=af3_bin,
            esm_dim=esm_dim,
            num_layers=num_layers,
            af3_out_dim=af3_out_dim,
        ).to(device)
        self.model.eval()

    @torch.no_grad()
    def embed(
        self,
        esm_per_residue: torch.Tensor,  # (N, esm_dim) — can be on any device
        contact_map: torch.Tensor,       # (N, N)
    ) -> dict[str, torch.Tensor]:
        esm_per_residue = esm_per_residue.to(self.device)
        contact_map = contact_map.to(self.device)
        return self.model(esm_per_residue, contact_map)

    def embed_and_save(
        self,
        esm_per_residue: torch.Tensor,
        contact_map: torch.Tensor,
        save_path: Union[str, Path],
    ) -> None:
        feats = self.embed(esm_per_residue, contact_map)
        # Save as CPU tensors
        torch.save({k: v.cpu() for k, v in feats.items()}, save_path)
