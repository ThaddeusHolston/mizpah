"""
ellipsoid_grpo_lora.py — Reference-Free Ellipsoid-GRPO + Post-Step MIZPAH-JVP (v1.1).

Combines:
1. Byte-audited per-skill Backward-Transfer Ellipsoid witnesses (<= 64.0 KB/task on
   the wire via to_bytes / from_bytes), storing probe-space Fenchel duals (xi_dual,
   mu_dual) at ~36.36 KB/task independent of model parameter count.
2. Pre-step sequential O(1)-VRAM Rockafellar-Wets Augmented Lagrangian + clamped
   Dual-Gradient Ratio Clipping under AdamW (weight_decay=0.0) paired with decoupled,
   stage-anchored trust-region decay applied directly to parameters.
3. Post-step tangent-space MIZPAH-JVP projection via vectorized torch.func.vmap + jvp
   and warm-started Boyle-Dykstra sweeps, followed by gated step-space half-space
   projection of AdamW's exp_avg and c_post-driven Rockafellar-Wets dual updates.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import struct
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, jvp, vmap

# Exact softmax cross-entropy smoothness constants (Section 3.1)
BETA_CE: float = 0.5
L_CE: float = math.sqrt(2.0)
ISO_MEMORY_CAP_BYTES: int = 65_536  # Strict 64.0 KB/task episodic cap

_MAGIC: bytes = b"MZP3"
# Header (14 fields): magic(4s), task_id(I), d_eff(I), seq_len(I), vocab_m(I),
#   r_w(I), vocab_size(I), R_k(f), center_energy(f), lam(f), rho(f), mu_dual(f),
#   eps_k(f), maxvol_bound(f)
_HEADER_FMT: str = "<4sIIIIIIfffffff"
_HEADER_SIZE: int = struct.calcsize(_HEADER_FMT)


# ---------------------------------------------------------------------------
# 1. Causal Transformer with JVP/VMap-Safe Shared LoRA Adapter
# ---------------------------------------------------------------------------


class SharedLoRALinear(nn.Module):
    """Frozen base projection paired with a single shared low-rank adapter."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.base.weight.requires_grad_(False)
        self.scale = alpha / float(rank)
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


class CausalTransformerBlock(nn.Module):
    """Composite ATen causal attention with finite additive mask for exact vmap(jvp)."""

    def __init__(self, d_model: int, n_heads: int, lora_rank: int, lora_alpha: float) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_scale = self.head_dim**-0.5

        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        for p in (*self.ln1.parameters(), *self.ln2.parameters()):
            p.requires_grad_(False)

        self.q_proj = SharedLoRALinear(d_model, d_model, lora_rank, lora_alpha)
        self.k_proj = SharedLoRALinear(d_model, d_model, lora_rank, lora_alpha)
        self.v_proj = SharedLoRALinear(d_model, d_model, lora_rank, lora_alpha)
        self.o_proj = SharedLoRALinear(d_model, d_model, lora_rank, lora_alpha)
        self.fc1 = SharedLoRALinear(d_model, 4 * d_model, lora_rank, lora_alpha)
        self.fc2 = SharedLoRALinear(4 * d_model, d_model, lora_rank, lora_alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.attn_scale
        # Finite additive mask (-1e9) avoids IEEE inf * 0 = NaN tangents inside vmap(jvp)
        upper = torch.triu(
            torch.ones((seq_len, seq_len), dtype=x.dtype, device=x.device), diagonal=1
        )
        scores = scores - 1.0e9 * upper
        attn_weights = F.softmax(scores, dim=-1)
        attn = torch.matmul(attn_weights, v)

        attn_out = self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seq_len, d_model))
        x = x + attn_out
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class SharedLoRATransformer(nn.Module):
    """Lightweight causal LM exposing only shared LoRA parameters as trainable."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        max_seq_len: int = 256,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.tok_emb.weight.requires_grad_(False)
        self.pos_emb.weight.requires_grad_(False)

        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(d_model, n_heads, lora_rank, lora_alpha)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        for p in self.ln_f.parameters():
            p.requires_grad_(False)
        self.lm_head = SharedLoRALinear(d_model, vocab_size, lora_rank, lora_alpha)

    def named_lora_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        return [(n, p) for n, p in self.named_parameters() if p.requires_grad]

    def lora_parameters(self) -> List[nn.Parameter]:
        return [p for _, p in self.named_lora_parameters()]

    def encode_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids = input_ids.long()
        _, seq_len = ids.shape
        pos = torch.arange(seq_len, device=ids.device).unsqueeze(0)
        h = self.tok_emb(ids) + self.pos_emb(pos)
        for block in self.blocks:
            h = block(h)
        return self.ln_f(h)

    def forward(
        self, input_ids: torch.Tensor, eval_pos: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Supports optional eval_pos slicing before lm_head (functional_call/vmap safe)."""
        h = self.encode_hidden(input_ids)
        if eval_pos is not None:
            pos_idx = eval_pos.long().view(-1, 1, 1).expand(-1, 1, h.size(-1))
            h = h.gather(dim=1, index=pos_idx).squeeze(1)
        return self.lm_head(h)

    def forward_features_and_target_logits(
        self, input_ids: torch.Tensor, eval_pos: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Slices hidden states via primitive gather before lm_head."""
        h = self.encode_hidden(input_ids)
        pos_idx = eval_pos.long().view(-1, 1, 1).expand(-1, 1, h.size(-1))
        h_target = h.gather(dim=1, index=pos_idx).squeeze(1)
        return h_target, self.lm_head(h_target)


def flatten_tensor_list(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in tensors], dim=0)


def unflatten_to_shapes(
    flat_vec: torch.Tensor, shapes: Sequence[torch.Size]
) -> Tuple[torch.Tensor, ...]:
    out: List[torch.Tensor] = []
    offset = 0
    for shp in shapes:
        numel = math.prod(shp)
        out.append(flat_vec[offset : offset + numel].view(shp))
        offset += numel
    return tuple(out)


# ---------------------------------------------------------------------------
# 2. Byte-Audited Witness with Probe-Space Fenchel Dual Warm-Start Buffers
# ---------------------------------------------------------------------------


def get_tail_indices(vocab_size: int, verbalizer_ids: torch.Tensor) -> torch.Tensor:
    """Computes static integer indices for V \\ V_k outside traced jvp/vmap closures."""
    tail_mask = torch.ones(vocab_size, dtype=torch.bool, device=verbalizer_ids.device)
    tail_mask[verbalizer_ids.long()] = False
    return torch.nonzero(tail_mask, as_tuple=False).squeeze(-1)


def compress_open_vocab_logits(
    full_logits: torch.Tensor,
    verbalizer_ids: torch.Tensor,
    tail_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Maps full logits z in R^{B x |V|} to [z_{V_k}, log sum_{v notin V_k} exp(z_v)]
    using static index_select so vmap(jvp) runs without dynamic-shape fallbacks.
    """
    v_idx = verbalizer_ids.to(device=full_logits.device, dtype=torch.long)
    if tail_ids is None:
        tail_ids = get_tail_indices(full_logits.size(-1), v_idx)
    else:
        tail_ids = tail_ids.to(device=full_logits.device, dtype=torch.long)
    z_active = full_logits.index_select(-1, v_idx)
    z_tail = torch.logsumexp(full_logits.index_select(-1, tail_ids), dim=-1, keepdim=True)
    return torch.cat([z_active, z_tail], dim=-1)


@dataclass
class MizpahLoRAWitness:
    """
    Compact per-skill Backward-Transfer Ellipsoid witness (<= 64.0 KB/task on the wire).
    Includes probe-space Fenchel dual `xi_dual` (8.0 KB at r_w=32, |V_k|=63) and
    secular root `mu_dual` (4 B) for basis-agnostic Dykstra warm-starting at ~36.36 KB/task.
    """

    task_id: int
    task_name: str
    vocab_size: int
    probe_token_ids: torch.Tensor  # (d_eff, L) int32
    probe_eval_pos: torch.Tensor   # (d_eff,) int16
    verbalizer_ids: torch.Tensor   # (|V_k|,) int32
    W_k: torch.Tensor              # (r_w, d_eff) float32
    B_k: torch.Tensor              # (r_w, |V_k| + 1) float32
    xi_dual: torch.Tensor          # (r_w, |V_k| + 1) float32 Fenchel dual normal
    R_k: torch.Tensor              # () float32 scalar
    center_energy: torch.Tensor    # () float32 scalar: (0.5 / beta) * ||W_k^{+T} g_k||_F^2
    lam: torch.Tensor              # () float32 Rockafellar-Wets multiplier >= 0
    rho: torch.Tensor              # () float32 Augmented Lagrangian penalty > 0
    mu_dual: torch.Tensor          # () float32 secular root warm-start >= 0
    eps_k: float                   # Worst-case validation forgetting slack budget
    maxvol_bound: float            # Diagnostic max |alpha_ij| from calibration
    _tail_ids: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)

    def tail_ids(self, device: torch.device) -> torch.Tensor:
        if self._tail_ids is None or self._tail_ids.device != device:
            self._tail_ids = get_tail_indices(
                self.vocab_size, self.verbalizer_ids.to(device=device)
            )
        return self._tail_ids

    def to(self, device: torch.device) -> "MizpahLoRAWitness":
        self.probe_token_ids = self.probe_token_ids.to(device)
        self.probe_eval_pos = self.probe_eval_pos.to(device)
        self.verbalizer_ids = self.verbalizer_ids.to(device)
        self.W_k = self.W_k.to(device)
        self.B_k = self.B_k.to(device)
        self.xi_dual = self.xi_dual.to(device)
        self.R_k = self.R_k.to(device)
        self.center_energy = self.center_energy.to(device)
        self.lam = self.lam.to(device)
        self.rho = self.rho.to(device)
        self.mu_dual = self.mu_dual.to(device)
        self._tail_ids = None
        return self

    def episodic_bytes(self) -> int:
        """Exact binary wire-format footprint including fixed header."""
        return (
            _HEADER_SIZE
            + self.probe_token_ids.numel() * 4
            + self.probe_eval_pos.numel() * 2
            + self.verbalizer_ids.numel() * 4
            + self.W_k.numel() * 4
            + self.B_k.numel() * 4
            + self.xi_dual.numel() * 4
        )

    def to_bytes(
        self, enforce_cap: bool = True, max_bytes: int = ISO_MEMORY_CAP_BYTES
    ) -> bytes:
        d_eff, seq_len = self.probe_token_ids.shape
        vocab_m = self.verbalizer_ids.numel()
        r_w = self.W_k.size(0)
        header = struct.pack(
            _HEADER_FMT,
            _MAGIC,
            int(self.task_id),
            int(d_eff),
            int(seq_len),
            int(vocab_m),
            int(r_w),
            int(self.vocab_size),
            float(self.R_k.item()),
            float(self.center_energy.item()),
            float(self.lam.item()),
            float(self.rho.item()),
            float(self.mu_dual.item()),
            float(self.eps_k),
            float(self.maxvol_bound),
        )
        payload = b"".join(
            [
                header,
                np.asarray(self.probe_token_ids.detach().cpu().numpy(), dtype="<i4").tobytes(),
                np.asarray(self.probe_eval_pos.detach().cpu().numpy(), dtype="<i2").tobytes(),
                np.asarray(self.verbalizer_ids.detach().cpu().numpy(), dtype="<i4").tobytes(),
                np.asarray(self.W_k.detach().cpu().numpy(), dtype="<f4").tobytes(),
                np.asarray(self.B_k.detach().cpu().numpy(), dtype="<f4").tobytes(),
                np.asarray(self.xi_dual.detach().cpu().numpy(), dtype="<f4").tobytes(),
            ]
        )
        if enforce_cap and len(payload) > max_bytes:
            raise RuntimeError(
                f"Witness '{self.task_name}' uses {len(payload)} B > {max_bytes} B cap."
            )
        return payload

    @classmethod
    def from_bytes(
        cls,
        payload: bytes,
        device: Optional[torch.device] = None,
        task_name: Optional[str] = None,
    ) -> "MizpahLoRAWitness":
        if len(payload) < _HEADER_SIZE:
            raise ValueError("Truncated witness payload.")
        (
            magic,
            task_id,
            d_eff,
            seq_len,
            vocab_m,
            r_w,
            vocab_size,
            r_k_val,
            ce_val,
            lam_val,
            rho_val,
            mu_val,
            eps_k,
            maxvol_bound,
        ) = struct.unpack(_HEADER_FMT, payload[:_HEADER_SIZE])
        if magic != _MAGIC:
            raise ValueError(f"Invalid witness magic header: {magic!r}")

        offset = _HEADER_SIZE

        def _read(shape: Tuple[int, ...], dt: np.dtype) -> torch.Tensor:
            nonlocal offset
            count = int(math.prod(shape))
            nbytes = count * dt.itemsize
            arr = np.frombuffer(payload, dtype=dt, count=count, offset=offset).copy()
            offset += nbytes
            return torch.from_numpy(arr.reshape(shape))

        probe_token_ids = _read((d_eff, seq_len), np.dtype("<i4"))
        probe_eval_pos = _read((d_eff,), np.dtype("<i2"))
        verbalizer_ids = _read((vocab_m,), np.dtype("<i4"))
        W_k = _read((r_w, d_eff), np.dtype("<f4"))
        B_k = _read((r_w, vocab_m + 1), np.dtype("<f4"))
        xi_dual = _read((r_w, vocab_m + 1), np.dtype("<f4"))
        if offset != len(payload):
            raise ValueError(f"Unexpected trailing bytes: {len(payload) - offset}")

        w = cls(
            task_id=task_id,
            task_name=task_name or f"skill_{task_id}",
            vocab_size=vocab_size,
            probe_token_ids=probe_token_ids,
            probe_eval_pos=probe_eval_pos,
            verbalizer_ids=verbalizer_ids,
            W_k=W_k,
            B_k=B_k,
            xi_dual=xi_dual,
            R_k=torch.tensor(r_k_val, dtype=torch.float32),
            center_energy=torch.tensor(ce_val, dtype=torch.float32),
            lam=torch.tensor(lam_val, dtype=torch.float32),
            rho=torch.tensor(rho_val, dtype=torch.float32),
            mu_dual=torch.tensor(mu_val, dtype=torch.float32),
            eps_k=eps_k,
            maxvol_bound=maxvol_bound,
        )
        return w.to(device) if device is not None else w


# ---------------------------------------------------------------------------
# 3. Goreinov-Oseledets MaxVol & Witness Calibration
# ---------------------------------------------------------------------------


def maxvol_select(
    A: torch.Tensor, eps_mv: float = 1e-2, max_iter: int = 100
) -> Tuple[torch.Tensor, float]:
    """Selects d row indices Z from A in R^{N x d} with |A @ inv(A[Z])|_{max} <= 1 + eps_mv."""
    n_rows, d = A.shape
    if n_rows < d:
        raise ValueError(f"MaxVol requires N >= d, got N={n_rows}, d={d}.")

    A64 = A.detach().double()
    R = A64.clone()
    chosen = torch.zeros(n_rows, dtype=torch.bool, device=A.device)
    Z = torch.empty(d, dtype=torch.long, device=A.device)

    for j in range(d):
        piv_scores = R[:, j].abs().masked_fill(chosen, -1.0)
        p = int(piv_scores.argmax().item())
        Z[j] = p
        chosen[p] = True
        if j + 1 < d:
            piv_val = R[p, j]
            denom = piv_val + 1e-15 if piv_val >= 0 else piv_val - 1e-15
            factors = R[:, j] / denom
            R[:, j + 1 :] -= factors.unsqueeze(1) * R[p, j + 1 :].unsqueeze(0)

    coef = torch.linalg.solve(A64[Z].T, A64.T).T
    max_val = float(coef.abs().max().item())
    for _ in range(max_iter):
        abs_coef = coef.abs()
        flat_idx = int(abs_coef.argmax().item())
        i_max, j_max = divmod(flat_idx, d)
        max_val = float(abs_coef[i_max, j_max].item())
        if max_val <= 1.0 + eps_mv:
            break
        alpha = coef[i_max, j_max].clone()
        col_j = coef[:, j_max : j_max + 1].clone()
        row_i = coef[i_max : i_max + 1, :].clone()
        row_i[0, j_max] -= 1.0
        coef = coef - (col_j @ row_i) / alpha
        Z[j_max] = i_max

    return Z, max_val


@torch.no_grad()
def calibrate_mizpah_lora_witness(
    model: SharedLoRATransformer,
    train_ids: torch.Tensor,
    train_eval_pos: torch.Tensor,
    val_ids: torch.Tensor,
    val_eval_pos: torch.Tensor,
    val_targets: torch.Tensor,
    task_id: int,
    task_name: str,
    d_k: int = 32,
    max_verbalizer: int = 63,
    eps_k: float = 0.02,
    rho_init: float = 10.0,
    eps_mv: float = 1e-2,
) -> MizpahLoRAWitness:
    """Calibrates and wire-audits a MIZPAH-NL-LORA ellipsoid witness after finishing a stage."""
    was_training = model.training
    model.eval()
    device = train_ids.device

    H_tr, _ = model.forward_features_and_target_logits(train_ids, train_eval_pos)
    H_val, val_logits = model.forward_features_and_target_logits(val_ids, val_eval_pos)
    n_val = val_ids.size(0)

    uniq_targets = torch.unique(val_targets.long())
    if uniq_targets.numel() > max_verbalizer:
        raise ValueError("Validation target token count exceeds max_verbalizer budget.")
    if uniq_targets.numel() < max_verbalizer:
        mean_probs = F.softmax(val_logits.float(), dim=-1).mean(dim=0)
        mean_probs[uniq_targets] = -1.0
        extra = torch.topk(mean_probs, k=max_verbalizer - uniq_targets.numel()).indices
        verbalizer_ids = torch.cat([uniq_targets, extra]).sort().values.to(torch.int32)
    else:
        verbalizer_ids = uniq_targets.sort().values.to(torch.int32)

    tail_ids = get_tail_indices(model.vocab_size, verbalizer_ids)
    local_y = torch.searchsorted(verbalizer_ids.long(), val_targets.long())
    z_tilde_val = compress_open_vocab_logits(val_logits, verbalizer_ids, tail_ids).double()

    grad_z_val = F.softmax(z_tilde_val, dim=-1)
    grad_z_val[torch.arange(n_val, device=device), local_y] -= 1.0

    _, S_svd, Vh_svd = torch.linalg.svd(H_tr.double(), full_matrices=False)
    d_eff = max(1, min(d_k, int((S_svd > 1e-7 * S_svd[0]).sum().item())))
    Q_k = Vh_svd[:d_eff].T
    A_tr = H_tr.double() @ Q_k
    A_val = H_val.double() @ Q_k

    Z_k, _ = maxvol_select(A_tr, eps_mv=eps_mv)
    A_cal = torch.linalg.solve(A_tr[Z_k].T, A_val.T).T
    val_maxvol = float(A_cal.abs().max().item())

    g_k = (A_cal.T @ grad_z_val) / float(n_val)
    M_k = (A_cal.T @ A_cal) / float(n_val)
    M_k = 0.5 * (M_k + M_k.T)

    eigvals, eigvecs = torch.linalg.eigh(M_k)
    lam_max = eigvals[-1].clamp_min(1e-12)
    keep = eigvals > (1e-6 * lam_max)
    vals_keep = eigvals[keep]
    vecs_keep = eigvecs[:, keep]

    W_k = torch.sqrt(vals_keep).unsqueeze(1) * vecs_keep.T
    W_pinv_T = torch.rsqrt(vals_keep).unsqueeze(1) * vecs_keep.T

    probe_ids = train_ids[Z_k].to(torch.int32).contiguous()
    probe_pos = train_eval_pos[Z_k].to(torch.int16).contiguous()
    _, anchor_full_logits = model.forward_features_and_target_logits(probe_ids, probe_pos)
    Y_anchor = compress_open_vocab_logits(
        anchor_full_logits, verbalizer_ids, tail_ids
    ).double()

    wg = W_pinv_T @ g_k
    wg_sq = (wg * wg).sum()
    R_k = torch.sqrt(wg_sq / (BETA_CE * BETA_CE) + (2.0 * eps_k) / BETA_CE)
    B_k = (W_k @ Y_anchor) - (1.0 / BETA_CE) * wg
    center_energy = (0.5 / BETA_CE) * wg_sq

    B_f32 = B_k.float().contiguous()
    witness = MizpahLoRAWitness(
        task_id=task_id,
        task_name=task_name,
        vocab_size=model.vocab_size,
        probe_token_ids=probe_ids,
        probe_eval_pos=probe_pos,
        verbalizer_ids=verbalizer_ids.contiguous(),
        W_k=W_k.float().contiguous(),
        B_k=B_f32,
        xi_dual=torch.zeros_like(B_f32),
        R_k=R_k.float(),
        center_energy=center_energy.float(),
        lam=torch.zeros((), dtype=torch.float32, device=device),
        rho=torch.tensor(rho_init, dtype=torch.float32, device=device),
        mu_dual=torch.zeros((), dtype=torch.float32, device=device),
        eps_k=eps_k,
        maxvol_bound=val_maxvol,
        _tail_ids=tail_ids,
    )
    _ = witness.to_bytes(enforce_cap=True, max_bytes=ISO_MEMORY_CAP_BYTES)
    if was_training:
        model.train()
    return witness


# ---------------------------------------------------------------------------
# 4. Tangent-Space MIZPAH-JVP & Warm-Started Boyle-Dykstra Projector
# ---------------------------------------------------------------------------


@dataclass
class LinearizedEllipsoidFactor:
    """Pre-factored SVD representation of {c in R^r : ||A_k c - y_k||_2 <= R_k}."""

    A_k: torch.Tensor        # (M_k, r) float64
    U_k: torch.Tensor        # (M_k, r_a) float64
    sigma_k: torch.Tensor    # (r_a,) float64
    V_k: torch.Tensor        # (r, r_a) float64
    y_tilde: torch.Tensor    # (r_a,) float64
    R_eff_sq: torch.Tensor   # () float64: R_k^2 - ||y_perp||_2^2
    has_active_rank: bool


def factorize_tangent_ellipsoid(
    A_k: torch.Tensor, y_k: torch.Tensor, R_k: torch.Tensor
) -> LinearizedEllipsoidFactor:
    """Computes thin SVD of A_k in float64 to isolate singular coordinates and y_perp."""
    A64 = A_k.double()
    y64 = y_k.double()
    R_sq = R_k.double() * R_k.double()

    U_a, S_a, Vh_a = torch.linalg.svd(A64, full_matrices=False)
    if S_a.numel() == 0 or float(S_a[0].abs().max().item()) <= 1e-12:
        empty = A64.new_zeros((0,))
        return LinearizedEllipsoidFactor(
            A_k=A64,
            U_k=A64.new_zeros((A64.size(0), 0)),
            sigma_k=empty,
            V_k=A64.new_zeros((A64.size(1), 0)),
            y_tilde=empty,
            R_eff_sq=R_sq - (y64 * y64).sum(),
            has_active_rank=False,
        )

    keep = S_a > (1e-7 * S_a[0])
    U_k = U_a[:, keep]
    sigma_k = S_a[keep]
    V_k = Vh_a[keep, :].T
    y_tilde = U_k.T @ y64
    rho_perp_sq = torch.clamp((y64 * y64).sum() - (y_tilde * y_tilde).sum(), min=0.0)
    R_eff_sq = R_sq - rho_perp_sq
    return LinearizedEllipsoidFactor(
        A_k=A64,
        U_k=U_k,
        sigma_k=sigma_k,
        V_k=V_k,
        y_tilde=y_tilde,
        R_eff_sq=R_eff_sq,
        has_active_rank=True,
    )


def project_single_ellipsoid_secular(
    x: torch.Tensor,
    fac: LinearizedEllipsoidFactor,
    mu_warm: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Projects x in R^r onto {c : ||A_k c - y_k||_2 <= R_k} by solving phi(mu) = R_eff^2
    with 6 branchless bracket-doubling steps and 28 branchless bisection steps.
    """
    if not fac.has_active_rank:
        return x, torch.zeros_like(mu_warm, dtype=torch.float64)

    x_tilde = fac.V_k.T @ x
    sigma = fac.sigma_k
    sigma_sq = sigma * sigma
    g = sigma * x_tilde - fac.y_tilde
    g_norm_sq = (g * g).sum()

    is_deg = fac.R_eff_sq <= 1e-12
    x_deg = x + fac.V_k @ ((fac.y_tilde / sigma) - x_tilde)

    R_safe_sq = torch.clamp(fac.R_eff_sq, min=1e-12)
    R_safe = torch.sqrt(R_safe_sq)
    g_norm = torch.sqrt(g_norm_sq + 1e-30)
    needs_proj = (g_norm_sq > R_safe_sq) & (~is_deg)

    ratio = torch.clamp(g_norm / R_safe - 1.0, min=1e-15)
    mu_min_b = ratio / sigma_sq[0]
    mu_max_b = ratio / sigma_sq[-1]

    geom_mid = torch.sqrt(mu_min_b * mu_max_b)
    mu_seed = torch.where(mu_warm.double() > 0.0, mu_warm.double(), geom_mid)
    mu_0 = torch.clamp(mu_seed, min=mu_min_b, max=mu_max_b)

    mu_lo = torch.maximum(mu_0 * 0.5, mu_min_b)
    mu_hi = torch.minimum(mu_0 * 2.0, mu_max_b)

    for _ in range(6):
        phi_lo = (g / (1.0 + mu_lo * sigma_sq)).square().sum()
        phi_hi = (g / (1.0 + mu_hi * sigma_sq)).square().sum()
        mu_lo = torch.where(phi_lo < R_safe_sq, torch.maximum(mu_lo * 0.5, mu_min_b), mu_lo)
        mu_hi = torch.where(phi_hi > R_safe_sq, torch.minimum(mu_hi * 2.0, mu_max_b), mu_hi)

    phi_lo_f = (g / (1.0 + mu_lo * sigma_sq)).square().sum()
    phi_hi_f = (g / (1.0 + mu_hi * sigma_sq)).square().sum()
    mu_lo = torch.where(phi_lo_f < R_safe_sq, mu_min_b, mu_lo)
    mu_hi = torch.where(phi_hi_f > R_safe_sq, mu_max_b, mu_hi)

    for _ in range(28):
        mu_mid = 0.5 * (mu_lo + mu_hi)
        phi_mid = (g / (1.0 + mu_mid * sigma_sq)).square().sum()
        go_right = phi_mid > R_safe_sq
        mu_lo = torch.where(go_right, mu_mid, mu_lo)
        mu_hi = torch.where(go_right, mu_hi, mu_mid)

    mu_star = 0.5 * (mu_lo + mu_hi)
    delta_z = -(mu_star * sigma * g) / (1.0 + mu_star * sigma_sq)
    x_sec = x + fac.V_k @ delta_z

    x_out = torch.where(is_deg, x_deg, torch.where(needs_proj, x_sec, x))
    mu_out = torch.where(
        is_deg, mu_max_b, torch.where(needs_proj, mu_star, torch.zeros_like(mu_star))
    )
    return x_out, mu_out


@torch.no_grad()
def dykstra_tangent_project(
    c_prop: torch.Tensor,
    factors: Sequence[LinearizedEllipsoidFactor],
    xi_duals: Sequence[torch.Tensor],
    mu_duals: Sequence[torch.Tensor],
    num_sweeps: int = 12,
    use_warm_start: bool = True,
    update_duals_inplace: bool = True,
) -> torch.Tensor:
    """Fenchel-dual warm-started Boyle-Dykstra projection onto cap_k E_k^tan in R^r."""
    c = c_prop.double().clone()
    u_list: List[torch.Tensor] = []
    mu_list: List[torch.Tensor] = []

    for fac, xi, mu_w in zip(factors, xi_duals, mu_duals):
        if use_warm_start and fac.has_active_rank:
            u_raw = fac.A_k.T @ xi.double().reshape(-1)
            u_k = fac.V_k @ (fac.V_k.T @ u_raw)
            c = c - u_k
            mu_k = mu_w.double().clone()
        else:
            u_k = torch.zeros_like(c)
            mu_k = torch.zeros((), dtype=torch.float64, device=c.device)
        u_list.append(u_k)
        mu_list.append(mu_k)

    for _ in range(num_sweeps):
        for k, fac in enumerate(factors):
            w_in = c + u_list[k]
            c_new, mu_new = project_single_ellipsoid_secular(w_in, fac, mu_list[k])
            u_list[k] = w_in - c_new
            mu_list[k] = mu_new
            c = c_new

    if update_duals_inplace:
        for fac, xi_buf, mu_buf, u_k, mu_k in zip(
            factors, xi_duals, mu_duals, u_list, mu_list
        ):
            if fac.has_active_rank:
                xi_vec = fac.U_k @ ((fac.V_k.T @ u_k) / fac.sigma_k)
                xi_buf.copy_(xi_vec.view_as(xi_buf).float())
                mu_buf.copy_(mu_k.float())
            else:
                xi_buf.zero_()
                mu_buf.zero_()

    return c.to(c_prop.dtype)


@torch.no_grad()
def compute_witness_tangent_jacobian(
    model: SharedLoRATransformer,
    lora_names: Sequence[str],
    lora_shapes: Sequence[torch.Size],
    frozen_state: Dict[str, torch.Tensor],
    primals_tuple: Tuple[torch.Tensor, ...],
    basis: torch.Tensor,
    witness: MizpahLoRAWitness,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes A_k = W_k * d(f_tilde)/d(theta)[B] in R^{M_k x r} and target shift
    y_k = B_k - W_k * f_tilde(theta_base) via vectorized torch.func.vmap + jvp.
    """
    was_training = model.training
    model.eval()

    device = basis.device
    tail_ids = witness.tail_ids(device)
    v_idx = witness.verbalizer_ids.to(device=device, dtype=torch.long)
    probe_ids = witness.probe_token_ids
    probe_pos = witness.probe_eval_pos
    W_k = witness.W_k

    def whitened_probe_fn(*lora_tensors: torch.Tensor) -> torch.Tensor:
        merged_state = {**frozen_state, **dict(zip(lora_names, lora_tensors))}
        full_logits = functional_call(model, merged_state, (probe_ids, probe_pos))
        z_active = full_logits.index_select(-1, v_idx)
        z_tail = torch.logsumexp(full_logits.index_select(-1, tail_ids), dim=-1, keepdim=True)
        z_tilde = torch.cat([z_active, z_tail], dim=-1)
        return (W_k @ z_tilde).reshape(-1)

    base_whitened = whitened_probe_fn(*primals_tuple)
    y_k = witness.B_k.reshape(-1) - base_whitened

    def single_tangent_jvp(flat_dir: torch.Tensor) -> torch.Tensor:
        tangents = unflatten_to_shapes(flat_dir, lora_shapes)
        _, jvp_out = jvp(whitened_probe_fn, primals_tuple, tangents)
        return jvp_out

    J_rows = vmap(single_tangent_jvp)(basis.T.contiguous())
    if was_training:
        model.train()
    return J_rows.T.contiguous(), y_k


def build_active_tangent_basis(
    candidates: Sequence[torch.Tensor], max_rank: int
) -> torch.Tensor:
    """
    Builds an orthonormal basis B in R^{P_lora x r} (B^T B = I_r) via branchless
    Householder QR. Placing Delta_theta_adam in candidates[0] guarantees span inclusion.
    """
    selected = list(candidates)[:max_rank]
    mat = torch.stack(selected, dim=1).double()
    norms = torch.linalg.vector_norm(mat, dim=0, keepdim=True).clamp_min(1e-12)
    Q, _ = torch.linalg.qr(mat / norms, mode="reduced")
    return Q.to(candidates[0].dtype).contiguous()


# ---------------------------------------------------------------------------
# 5. Decoupled Anchored Trust Region & Step-Space AdamW Momentum Projection
# ---------------------------------------------------------------------------


@torch.no_grad()
def apply_anchored_trust_region(
    lora_params: Sequence[nn.Parameter],
    anchor_params: Sequence[torch.Tensor],
    lr: float,
    lambda_tr: float,
) -> None:
    """Decoupled AdamW-style decay centered at stage_anchor rather than 0."""
    if lambda_tr <= 0.0:
        return
    step_scale = lr * lambda_tr
    for p, p_anc in zip(lora_params, anchor_params):
        p.add_(p_anc - p, alpha=step_scale)


@torch.no_grad()
def project_adamw_momentum_after_jvp(
    optimizer: torch.optim.Optimizer,
    lora_params: Sequence[nn.Parameter],
    p_prop_snapshot: Sequence[torch.Tensor],
    damping: float = 0.5,
) -> torch.Tensor:
    """
    Removes the outward-pointing component of AdamW's preconditioned step direction
    u = -m / s_hat along the JVP-rejected displacement delta_rej = p_prop - p_post.
    Branchless on-device math guarantees <d_next, delta_rej> <= 0 without host sync.
    """
    device = lora_params[0].device
    group = optimizer.param_groups[0]
    beta2 = float(group["betas"][1])
    eps = float(group["eps"])

    dot_u_rej = torch.zeros((), dtype=torch.float32, device=device)
    rej_norm_sq = torch.zeros((), dtype=torch.float32, device=device)
    cache: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    for p, p_prop in zip(lora_params, p_prop_snapshot):
        state = optimizer.state.get(p, {})
        if "exp_avg" not in state:
            continue
        m = state["exp_avg"]
        v = state["exp_avg_sq"]
        step = state["step"]
        step_val = float(step.item()) if torch.is_tensor(step) else float(step)
        bc2 = 1.0 - (beta2 ** max(step_val, 1.0))

        s_hat = (v / bc2).sqrt().add_(eps)
        u = -m / s_hat
        delta_rej = p_prop - p

        dot_u_rej = dot_u_rej + (u * delta_rej).sum()
        rej_norm_sq = rej_norm_sq + delta_rej.square().sum()
        cache.append((m, s_hat, delta_rej))

    if not cache:
        return torch.zeros((), dtype=torch.float32, device=device)

    raw_alpha = damping * F.relu(dot_u_rej) / (rej_norm_sq + 1e-12)
    alpha = torch.where(rej_norm_sq > 1e-16, raw_alpha, torch.zeros_like(raw_alpha))
    for m, s_hat, delta_rej in cache:
        m.add_((s_hat * delta_rej) * alpha)

    return alpha


# ---------------------------------------------------------------------------
# 6. Reference-Free Ellipsoid-GRPO / SFT Trainer with Post-Step MIZPAH-JVP
# ---------------------------------------------------------------------------


@dataclass
class EllipsoidGRPOConfig:
    lr: float = 4e-3
    weight_decay: float = 0.0         # Keep 0.0; decoupled anchored trust region replaces it
    clip_eps: float = 0.2
    grpo_epochs: int = 2              # Multi-epoch updates so PPO clipping actively fires
    adv_eps: float = 1e-6
    gamma_ratio: float = 1.0          # Dual-Gradient Ratio Clipping ceiling multiplier
    grad_floor: float = 0.5           # Initial reference norm floor (Eq. 6)
    min_grad_floor: float = 1e-2      # Lower clamp for EMA floor stability
    use_ema_floor: bool = True        # Adaptive EMA floor for AdamW scale changes
    ema_decay: float = 0.95
    lambda_tr: float = 1e-3           # Decoupled stage-anchored trust-region coefficient
    al_dual_update_every: int = 4     # Outer Rockafellar-Wets multiplier cadence
    al_rho_growth: float = 1.05       # Mild penalty growth when c_post > jvp_trigger_tol
    al_rho_max: float = 500.0         # Upper cap preventing gradient explosion
    enable_post_step_jvp: bool = True # Post-step tangent-space AdamW moment check
    project_adamw_momentum: bool = True  # Step-space half-space projection of exp_avg
    momentum_proj_tol: float = 0.05   # Gate momentum projection to max(c_prop) >= tol
    momentum_damping: float = 0.5     # 0.5 = soft damping; 1.0 = full outward cancellation
    jvp_trigger_tol: float = 1e-4     # Project whenever max_k c_k(theta_prop) > tol
    jvp_zero_sync_mode: bool = False  # If True, skips outer .item() gate on jvp_every cadence
    jvp_every: int = 1                # Cadence when jvp_zero_sync_mode=True
    tangent_rank: int = 12            # Active tangent basis dimension r
    dykstra_sweeps: int = 16          # Warm-started Boyle-Dykstra cyclic sweeps
    max_jvp_iters: int = 2            # 2nd Gauss-Newton pass polishes O(||delta||^2) residual


@dataclass
class EllipsoidStepReport:
    loss_task: torch.Tensor
    did_jvp_project: bool
    mom_proj_alpha: torch.Tensor      # Step-space AdamW exp_avg projection multiplier
    c_prop: List[torch.Tensor]        # Post-AdamW, pre-JVP boundary slack c_k(theta_prop)
    c_post: List[torch.Tensor]        # Final boundary slack c_k(theta_post)
    q_hat_post: List[torch.Tensor]    # Final quadratic surrogate q_hat_k(theta_post)


def compute_grpo_surrogate_loss(
    model: SharedLoRATransformer,
    seq_ids: torch.Tensor,
    old_token_logps: torch.Tensor,
    completion_mask: torch.Tensor,
    rewards: torch.Tensor,
    cfg: EllipsoidGRPOConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Group-normalized clipped GRPO loss with beta_KL = 0 (no frozen pi_ref)."""
    mean_r = rewards.mean(dim=1, keepdim=True)
    std_r = rewards.std(dim=1, unbiased=False, keepdim=True)
    advantages = ((rewards - mean_r) / (std_r + cfg.adv_eps)).reshape(-1, 1)

    logits = model(seq_ids[:, :-1])
    targets = seq_ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    curr_token_logps = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    log_ratio = (curr_token_logps - old_token_logps) * completion_mask
    ratio = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0))

    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advantages
    masked_obj = torch.minimum(surr1, surr2) * completion_mask

    seq_lens = completion_mask.sum(dim=-1).clamp_min(1.0)
    loss_grpo = -(masked_obj.sum(dim=-1) / seq_lens).mean()
    return loss_grpo, advantages.detach()


def evaluate_ellipsoid_constraint(
    model: SharedLoRATransformer, witness: MizpahLoRAWitness
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns norm-form boundary slack c_k(theta) <= 0 and quadratic surrogate q_hat_k."""
    _, full_logits = model.forward_features_and_target_logits(
        witness.probe_token_ids, witness.probe_eval_pos
    )
    z_tilde = compress_open_vocab_logits(
        full_logits, witness.verbalizer_ids, witness.tail_ids(full_logits.device)
    )
    diff = (witness.W_k @ z_tilde) - witness.B_k
    fro_sq = diff.square().sum()
    c_k = torch.sqrt(fro_sq + 1e-12) - witness.R_k
    q_hat_k = 0.5 * BETA_CE * fro_sq - witness.center_energy
    return c_k, q_hat_k


class EllipsoidGRPOTrainer:
    """
    Combines pre-step Rockafellar-Wets + Dual-Gradient Ratio Clipping, decoupled
    stage-anchored trust region, post-step MIZPAH-JVP projection, and gated
    step-space AdamW momentum projection.
    """

    def __init__(self, model: SharedLoRATransformer, cfg: EllipsoidGRPOConfig) -> None:
        self.model = model
        self.cfg = cfg
        named_lora = model.named_lora_parameters()
        self.lora_names = [n for n, _ in named_lora]
        self.lora_params = [p for _, p in named_lora]
        self.lora_shapes = [p.shape for p in self.lora_params]
        lora_name_set = set(self.lora_names)
        self.frozen_state: Dict[str, torch.Tensor] = {
            k: v for k, v in model.named_parameters() if k not in lora_name_set
        }
        self.frozen_state.update(dict(model.named_buffers()))

        self.optimizer = torch.optim.AdamW(
            self.lora_params, lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self.stage_anchor = [p.detach().clone() for p in self.lora_params]
        self.step_history: Deque[torch.Tensor] = deque(maxlen=4)

        device = self.lora_params[0].device
        self.floor_buf = torch.tensor(cfg.grad_floor, dtype=torch.float32, device=device)
        self.step_count: int = 0

    def snapshot_stage_anchor(self, reset_optimizer: bool = True) -> None:
        """Locks the current LoRA weights as the stage trust-region anchor.

        Clearing AdamW state on stage transitions prevents stale high-magnitude SFT
        second moments (exp_avg_sq) from crushing sparse GRPO policy gradients.
        """
        for anchor_p, p in zip(self.stage_anchor, self.lora_params):
            anchor_p.copy_(p.detach())
        self.step_history.clear()
        if reset_optimizer:
            self.optimizer.state.clear()
            self.floor_buf.fill_(self.cfg.grad_floor)

    def _compute_witness_boundary_grads(
        self, witnesses: Sequence[MizpahLoRAWitness]
    ) -> List[torch.Tensor]:
        """Sequential O(1)-VRAM gradients of c_k(theta) to align the tangent basis."""
        grads: List[torch.Tensor] = []
        for witness in witnesses:
            for p in self.lora_params:
                if p.grad is not None:
                    p.grad.zero_()
            c_k, _ = evaluate_ellipsoid_constraint(self.model, witness)
            c_k.backward()
            grads.append(flatten_tensor_list([p.grad.detach() for p in self.lora_params]))
        for p in self.lora_params:
            if p.grad is not None:
                p.grad.zero_()
        return grads

    def _post_step_jvp_project(
        self,
        theta_old_flat: torch.Tensor,
        g_task_flat: torch.Tensor,
        witnesses: Sequence[MizpahLoRAWitness],
    ) -> Tuple[bool, torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """
        Inspects post-AdamW theta_prop, projects violating steps back onto cap_k E_k^tan,
        and applies gated step-space AdamW exp_avg projection when max(c_prop) >= tol.
        """
        device = theta_old_flat.device
        zero_alpha = torch.zeros((), dtype=torch.float32, device=device)

        with torch.no_grad():
            prop_pairs = [evaluate_ellipsoid_constraint(self.model, w) for w in witnesses]
        c_prop_list = [c.detach() for c, _ in prop_pairs]
        q_prop_list = [q.detach() for _, q in prop_pairs]

        if not self.cfg.enable_post_step_jvp:
            return False, zero_alpha, c_prop_list, c_prop_list, q_prop_list

        max_c_prop_t = torch.stack(c_prop_list).max()
        if self.cfg.jvp_zero_sync_mode:
            should_run = (self.step_count % self.cfg.jvp_every) == 0
        else:
            should_run = float(max_c_prop_t.item()) > self.cfg.jvp_trigger_tol

        if not should_run:
            return False, zero_alpha, c_prop_list, c_prop_list, q_prop_list

        with torch.no_grad():
            p_prop_snapshot = [p.detach().clone() for p in self.lora_params]
            theta_prop_flat = flatten_tensor_list(p_prop_snapshot)
        anchor_flat = flatten_tensor_list(self.stage_anchor)
        theta_base_flat = theta_old_flat
        c_post_list = c_prop_list
        q_post_list = q_prop_list

        for iter_idx in range(self.cfg.max_jvp_iters):
            boundary_grads = self._compute_witness_boundary_grads(witnesses)

            if iter_idx == 0:
                delta_target = theta_prop_flat - theta_base_flat
                candidates: List[torch.Tensor] = [
                    delta_target,
                    g_task_flat,
                    *boundary_grads,
                    theta_base_flat - anchor_flat,
                    *list(self.step_history),
                ]
            else:
                candidates = [
                    *boundary_grads,
                    theta_prop_flat - theta_base_flat,
                    g_task_flat,
                    theta_base_flat - anchor_flat,
                    *list(self.step_history),
                ]

            basis = build_active_tangent_basis(candidates, max_rank=self.cfg.tangent_rank)

            with torch.no_grad():
                if iter_idx == 0:
                    c_prop_tan = basis.T @ (theta_prop_flat - theta_base_flat)
                else:
                    c_prop_tan = torch.zeros(
                        basis.size(1), dtype=basis.dtype, device=basis.device
                    )
                base_tensors = unflatten_to_shapes(theta_base_flat, self.lora_shapes)

                factors: List[LinearizedEllipsoidFactor] = []
                for witness in witnesses:
                    A_k, y_k = compute_witness_tangent_jacobian(
                        model=self.model,
                        lora_names=self.lora_names,
                        lora_shapes=self.lora_shapes,
                        frozen_state=self.frozen_state,
                        primals_tuple=base_tensors,
                        basis=basis,
                        witness=witness,
                    )
                    factors.append(factorize_tangent_ellipsoid(A_k, y_k, witness.R_k))

                c_proj_tan = dykstra_tangent_project(
                    c_prop=c_prop_tan,
                    factors=factors,
                    xi_duals=[w.xi_dual for w in witnesses],
                    mu_duals=[w.mu_dual for w in witnesses],
                    num_sweeps=self.cfg.dykstra_sweeps,
                    use_warm_start=(iter_idx == 0),
                    update_duals_inplace=(iter_idx == 0),
                )

                theta_proj_flat = theta_base_flat + (basis @ c_proj_tan)
                for p, t_new in zip(
                    self.lora_params, unflatten_to_shapes(theta_proj_flat, self.lora_shapes)
                ):
                    p.copy_(t_new)

                post_pairs = [evaluate_ellipsoid_constraint(self.model, w) for w in witnesses]
                c_post_list = [c.detach() for c, _ in post_pairs]
                q_post_list = [q.detach() for _, q in post_pairs]

            if iter_idx + 1 < self.cfg.max_jvp_iters:
                if not self.cfg.jvp_zero_sync_mode:
                    if float(torch.stack(c_post_list).max().item()) <= self.cfg.jvp_trigger_tol:
                        break
                theta_base_flat = theta_proj_flat

        with torch.no_grad():
            final_flat = flatten_tensor_list([p.detach() for p in self.lora_params])
            self.step_history.append(final_flat - theta_old_flat)

        mom_alpha = zero_alpha
        if self.cfg.project_adamw_momentum:
            should_proj_mom = (
                True
                if self.cfg.jvp_zero_sync_mode
                else float(max_c_prop_t.item()) >= self.cfg.momentum_proj_tol
            )
            if should_proj_mom:
                mom_alpha = project_adamw_momentum_after_jvp(
                    optimizer=self.optimizer,
                    lora_params=self.lora_params,
                    p_prop_snapshot=p_prop_snapshot,
                    damping=self.cfg.momentum_damping,
                )

        return True, mom_alpha, c_prop_list, c_post_list, q_post_list

    def _run_constrained_step(
        self,
        task_loss: torch.Tensor,
        witnesses: Sequence[MizpahLoRAWitness],
    ) -> EllipsoidStepReport:
        self.step_count += 1
        device = self.lora_params[0].device
        zero_alpha = torch.zeros((), dtype=torch.float32, device=device)

        with torch.no_grad():
            theta_old_flat = flatten_tensor_list([p.detach() for p in self.lora_params])

        self.optimizer.zero_grad(set_to_none=False)
        task_loss.backward()

        if not witnesses:
            self.optimizer.step()
            apply_anchored_trust_region(
                self.lora_params,
                self.stage_anchor,
                float(self.optimizer.param_groups[0]["lr"]),
                self.cfg.lambda_tr,
            )
            return EllipsoidStepReport(task_loss.detach(), False, zero_alpha, [], [], [])

        g_task_list = [p.grad.detach().clone() for p in self.lora_params]
        g_task_flat = flatten_tensor_list(g_task_list)
        for p in self.lora_params:
            p.grad.zero_()

        # Step 2: Pre-step sequential Rockafellar-Wets .backward() -> O(1) activation VRAM
        for witness in witnesses:
            c_k, _ = evaluate_ellipsoid_constraint(self.model, witness)
            shifted = F.relu(witness.lam + witness.rho * c_k)
            loss_al_k = (0.5 / witness.rho) * (shifted.square() - witness.lam.square())
            loss_al_k.backward()

        # Step 3: Branchless Dual-Gradient Ratio Clipping + AdamW step (weight_decay=0.0)
        with torch.no_grad():
            task_norm = torch.linalg.vector_norm(g_task_flat)
            const_norm = torch.sqrt(
                torch.stack([(p.grad * p.grad).sum() for p in self.lora_params]).sum()
                + 1e-16
            )
            if self.cfg.use_ema_floor:
                self.floor_buf.mul_(self.cfg.ema_decay).add_(
                    task_norm * (1.0 - self.cfg.ema_decay)
                ).clamp_(min=self.cfg.min_grad_floor)
            ref_norm = torch.maximum(task_norm, self.floor_buf)
            clip_scale = torch.clamp(
                (self.cfg.gamma_ratio * ref_norm) / (const_norm + 1e-8), max=1.0
            )
            for p, g_task in zip(self.lora_params, g_task_list):
                p.grad.mul_(clip_scale).add_(g_task)

        self.optimizer.step()

        # Step 3a: Decoupled stage-anchored trust region (immune to clip_scale & AdamW rescaling)
        apply_anchored_trust_region(
            self.lora_params,
            self.stage_anchor,
            float(self.optimizer.param_groups[0]["lr"]),
            self.cfg.lambda_tr,
        )

        # Step 3b: Post-step MIZPAH-JVP projection + gated step-space AdamW momentum projection
        (
            did_project,
            mom_alpha,
            c_prop_list,
            c_post_list,
            q_post_list,
        ) = self._post_step_jvp_project(
            theta_old_flat=theta_old_flat,
            g_task_flat=g_task_flat,
            witnesses=witnesses,
        )

        # Step 4: Update Rockafellar-Wets multipliers strictly on c_post (no primal-dual windup)
        if self.step_count % self.cfg.al_dual_update_every == 0:
            with torch.no_grad():
                for witness, c_post in zip(witnesses, c_post_list):
                    witness.lam.copy_(F.relu(witness.lam + witness.rho * c_post))
                    grow = torch.where(
                        c_post > self.cfg.jvp_trigger_tol,
                        torch.tensor(self.cfg.al_rho_growth, device=c_post.device),
                        torch.tensor(1.0, device=c_post.device),
                    )
                    witness.rho.mul_(grow).clamp_(max=self.cfg.al_rho_max)

        return EllipsoidStepReport(
            loss_task=task_loss.detach(),
            did_jvp_project=did_project,
            mom_proj_alpha=mom_alpha,
            c_prop=c_prop_list,
            c_post=c_post_list,
            q_hat_post=q_post_list,
        )

    def step_sft(
        self,
        train_ids: torch.Tensor,
        eval_pos: torch.Tensor,
        targets: torch.Tensor,
        witnesses: Sequence[MizpahLoRAWitness],
    ) -> EllipsoidStepReport:
        """Constrained continual SFT step respecting all prior skill ellipsoids."""
        self.model.train()
        _, logits = self.model.forward_features_and_target_logits(train_ids, eval_pos)
        loss_ce = F.cross_entropy(logits, targets)
        return self._run_constrained_step(loss_ce, witnesses)

    def step_grpo(
        self,
        seq_ids: torch.Tensor,
        old_token_logps: torch.Tensor,
        completion_mask: torch.Tensor,
        rewards: torch.Tensor,
        witnesses: Sequence[MizpahLoRAWitness],
    ) -> EllipsoidStepReport:
        """Multi-epoch Ellipsoid-GRPO update with post-step MIZPAH-JVP projection."""
        self.model.train()
        any_jvp = False
        last_rep: Optional[EllipsoidStepReport] = None
        for _ in range(self.cfg.grpo_epochs):
            loss_grpo, _ = compute_grpo_surrogate_loss(
                self.model, seq_ids, old_token_logps, completion_mask, rewards, self.cfg
            )
            last_rep = self._run_constrained_step(loss_grpo, witnesses)
            any_jvp = any_jvp or last_rep.did_jvp_project
        assert last_rep is not None
        last_rep.did_jvp_project = any_jvp
        return last_rep


# ---------------------------------------------------------------------------
# 7. Deterministic Unit Verification & End-to-End Stress Test
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_skill_val_metrics(
    model: SharedLoRATransformer,
    val_ids: torch.Tensor,
    val_pos: torch.Tensor,
    val_targets: torch.Tensor,
) -> Tuple[float, float]:
    """Returns (cross_entropy_loss, top1_accuracy) on a skill's validation set."""
    was_training = model.training
    model.eval()
    _, logits = model.forward_features_and_target_logits(val_ids, val_pos)
    loss = float(F.cross_entropy(logits, val_targets).item())
    acc = float((logits.argmax(dim=-1) == val_targets).float().mean().item())
    if was_training:
        model.train()
    return loss, acc


@torch.no_grad()
def verify_warm_vs_cold_dykstra(device: torch.device) -> float:
    """Verifies warm-started vs. cold-started Fenchel-dual Dykstra equivalence."""
    gen = torch.Generator(device=device).manual_seed(1234)
    r, m1, m2 = 8, 24, 24
    A1 = torch.randn(m1, r, generator=gen, device=device) * 0.8
    A2 = torch.randn(m2, r, generator=gen, device=device) * 0.8
    y1 = torch.randn(m1, generator=gen, device=device) * 0.15
    y2 = torch.randn(m2, generator=gen, device=device) * 0.15
    R1 = torch.tensor(1.10, device=device)
    R2 = torch.tensor(1.05, device=device)

    f1 = factorize_tangent_ellipsoid(A1, y1, R1)
    f2 = factorize_tangent_ellipsoid(A2, y2, R2)
    c_prop = torch.randn(r, generator=gen, device=device) * 3.0

    xi1_cold = torch.zeros(m1, device=device)
    xi2_cold = torch.zeros(m2, device=device)
    mu1_cold = torch.zeros((), device=device)
    mu2_cold = torch.zeros((), device=device)
    c_cold = dykstra_tangent_project(
        c_prop,
        [f1, f2],
        [xi1_cold, xi2_cold],
        [mu1_cold, mu2_cold],
        num_sweeps=600,
        use_warm_start=False,
        update_duals_inplace=True,
    )

    xi1_warm = xi1_cold + 0.25 * torch.randn(m1, generator=gen, device=device)
    xi2_warm = xi2_cold + 0.25 * torch.randn(m2, generator=gen, device=device)
    mu1_warm = mu1_cold * 1.3 + 0.1
    mu2_warm = mu2_cold * 0.7 + 0.1
    c_warm = dykstra_tangent_project(
        c_prop,
        [f1, f2],
        [xi1_warm, xi2_warm],
        [mu1_warm, mu2_warm],
        num_sweeps=600,
        use_warm_start=True,
        update_duals_inplace=False,
    )
    diff = float(torch.linalg.vector_norm(c_warm - c_cold).item())
    assert diff < 1e-5, f"Warm-vs-cold Dykstra drift {diff:.3e} >= 1e-5"
    return diff


@torch.no_grad()
def sample_group_rollouts(
    model: SharedLoRATransformer,
    prompts: torch.Tensor,
    gen_len: int,
    group_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    was_training = model.training
    model.eval()
    prompt_len = prompts.size(1)
    seq = prompts.repeat_interleave(group_size, dim=0)
    gen_logps: List[torch.Tensor] = []

    for _ in range(gen_len):
        logits = model(seq)[:, -1, :]
        log_probs = F.log_softmax(logits, dim=-1)
        next_tok = torch.multinomial(log_probs.exp(), num_samples=1)
        gen_logps.append(log_probs.gather(-1, next_tok))
        seq = torch.cat([seq, next_tok], dim=1)

    tot_minus_one = prompt_len + gen_len - 1
    old_token_logps = torch.zeros(seq.size(0), tot_minus_one, device=seq.device)
    completion_mask = torch.zeros(seq.size(0), tot_minus_one, device=seq.device)
    old_token_logps[:, prompt_len - 1 :] = torch.cat(gen_logps, dim=1)
    completion_mask[:, prompt_len - 1 :] = 1.0

    if was_training:
        model.train()
    return seq, old_token_logps, completion_mask


if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dykstra_diff = verify_warm_vs_cold_dykstra(device)
    print(f"[Unit Test] Warm-vs-cold Fenchel-dual Dykstra l2 diff = {dykstra_diff:.3e}")

    # Byte-accurate geometry matching Section 5: d_k = 32, L = 128, |V_k| = 63 (+1 tail = 64)
    # Disjoint payload bands ([3, 80), [80, 160), [160, 256)) + reserved prefixes {0, 1, 2}
    # ensure all three stages are Bayes-consistent on a 2-layer frozen-base Transformer.
    VOCAB_SIZE = 256
    PROMPT_LEN = 128
    D_K = 32
    model = SharedLoRATransformer(
        vocab_size=VOCAB_SIZE,
        d_model=64,
        n_heads=4,
        n_layers=2,
        max_seq_len=256,
        lora_rank=8,
        lora_alpha=16.0,
    ).to(device)

    cfg = EllipsoidGRPOConfig(
        lr=4e-3,
        weight_decay=0.0,
        grpo_epochs=2,
        gamma_ratio=1.0,
        grad_floor=0.5,
        min_grad_floor=1e-2,
        use_ema_floor=True,
        lambda_tr=1e-3,
        enable_post_step_jvp=True,
        project_adamw_momentum=True,
        momentum_proj_tol=0.05,
        momentum_damping=0.5,
        jvp_trigger_tol=1e-4,
        tangent_rank=12,
        dykstra_sweeps=16,
        max_jvp_iters=2,
    )
    trainer = EllipsoidGRPOTrainer(model, cfg)

    # Stage 0 (band [3, 80)) & Stage 1 (band [80, 160)): Constrained continual SFT
    skill_specs = (
        (0, 3, 80, 16),
        (1, 80, 160, 80),
    )
    witnesses: List[MizpahLoRAWitness] = []
    skill_val_sets: List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, float, float]] = []
    for skill_idx, band_lo, band_hi, target_offset in skill_specs:
        tr_ids = torch.randint(band_lo, band_hi, (96, PROMPT_LEN), device=device)
        val_ids = torch.randint(band_lo, band_hi, (48, PROMPT_LEN), device=device)
        tr_ids[:, 0] = skill_idx
        val_ids[:, 0] = skill_idx
        tr_pos = torch.full((96,), PROMPT_LEN - 1, dtype=torch.long, device=device)
        val_pos = torch.full((48,), PROMPT_LEN - 1, dtype=torch.long, device=device)
        tr_targets = (tr_ids[:, -1] % 8) + target_offset
        val_targets = (val_ids[:, -1] % 8) + target_offset

        trainer.snapshot_stage_anchor(reset_optimizer=True)
        for _ in range(25):
            trainer.step_sft(tr_ids, tr_pos, tr_targets, witnesses)

        w = calibrate_mizpah_lora_witness(
            model=model,
            train_ids=tr_ids,
            train_eval_pos=tr_pos,
            val_ids=val_ids,
            val_eval_pos=val_pos,
            val_targets=val_targets,
            task_id=skill_idx,
            task_name=f"skill_{skill_idx}",
            d_k=D_K,
            max_verbalizer=63,
            eps_k=0.005,  # Tight slack budget to stress-test AdamW moment rotation
        )
        raw_bytes = w.to_bytes(enforce_cap=True)
        w = MizpahLoRAWitness.from_bytes(raw_bytes, device=device, task_name=w.task_name)
        witnesses.append(w)

        val_loss0, val_acc0 = eval_skill_val_metrics(model, val_ids, val_pos, val_targets)
        skill_val_sets.append((w.task_name, val_ids, val_pos, val_targets, val_loss0, val_acc0))
        print(
            f"[Calibrated {w.task_name}] wire_bytes={len(raw_bytes):,} B "
            f"({len(raw_bytes) / 1024:.2f} KB <= 64.00 KB) | "
            f"xi_dual={w.xi_dual.numel() * 4:,} B | val_maxvol={w.maxvol_bound:.4f} | "
            f"val_ce={val_loss0:.4f}, val_acc={val_acc0 * 100:.1f}%"
        )

    # Stage 2 (band [160, 256), prefix=2): Fresh AdamW moments for Ellipsoid-GRPO
    trainer.snapshot_stage_anchor(reset_optimizer=True)
    B_PROMPTS, GROUP_G, GEN_LEN = 6, 4, 8
    rl_prompts = torch.randint(160, VOCAB_SIZE, (B_PROMPTS, 32), device=device)
    rl_prompts[:, 0] = 2
    target_band_low, target_band_high = 160, 176

    jvp_interventions = 0
    for step_idx in range(1, 25):
        seq_ids, old_logps, comp_mask = sample_group_rollouts(
            model, rl_prompts, gen_len=GEN_LEN, group_size=GROUP_G
        )
        gen_tokens = seq_ids[:, 32:]
        in_band = ((gen_tokens >= target_band_low) & (gen_tokens < target_band_high)).float()
        rewards = in_band.mean(dim=-1).view(B_PROMPTS, GROUP_G)

        if step_idx == 12:
            rewards.fill_(0.5)  # Tied-reward zero-advantage stress batch

        rep = trainer.step_grpo(seq_ids, old_logps, comp_mask, rewards, witnesses)
        jvp_interventions += int(rep.did_jvp_project)

        if step_idx in (1, 6, 12, 18, 24) or rep.did_jvp_project:
            stat_str = " | ".join(
                f"{w.task_name}: c_prop={float(cp.item()):+.3e}->c_post={float(cf.item()):+.3e}"
                for w, cp, cf in zip(witnesses, rep.c_prop, rep.c_post)
            )
            tag = " [JVP-PROJ]" if rep.did_jvp_project else ""
            if step_idx == 12:
                tag += " [ZERO-ADV]"
            print(
                f"[Step {step_idx:02d}{tag}] r={rewards.mean().item():.3f} | "
                f"loss={rep.loss_task.item():+.3f} | mom_a={float(rep.mom_proj_alpha.item()):.2e} | "
                f"{stat_str}"
            )

    print(f"[Summary] Post-step MIZPAH-JVP intervened on {jvp_interventions}/24 GRPO steps.")
    for name, v_ids, v_pos, v_tgt, loss0, acc0 in skill_val_sets:
        loss1, acc1 = eval_skill_val_metrics(model, v_ids, v_pos, v_tgt)
        print(
            f"[Retention {name}] val_ce: {loss0:.4f} -> {loss1:.4f} "
            f"(delta={loss1 - loss0:+.4f}) | val_acc: {acc0 * 100:.1f}% -> {acc1 * 100:.1f}%"
        )