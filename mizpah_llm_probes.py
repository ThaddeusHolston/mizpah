"""
mizpah_llm_probes.py — v1.1 Iso-Memory (<= 64 KB/task) LLM LoRA Probe Cache.

Implements:
1. Exact open-vocabulary logit compression via verbalizer slicing + scalar tail
   LogSumExp channel z_tail = log(sum_{v not in V_k} exp(z_v)), preserving exact
   full-vocabulary cross-entropy loss, gradients, and smoothness constants
   (L = sqrt(2), beta_CE = 0.5).
2. Strict <= 65,536 bytes/task binary serialization and byte-budget auditing
   (no pickle/zip overhead) for multi-decision-token LLM prompts.
3. Norm-form Backward-Transfer Ellipsoid constraints with sequential O(1)-VRAM
   Rockafellar-Wets Augmented Lagrangian gradient accumulation and EMA-floored
   Dual-Gradient Ratio Clipping for AdamW post-training.
4. Eager-mode causal LoRA Transformer + torch.func.jvp tangent operator for
   exact MIZPAH-JVP verification on CPU/GPU without fused-SDPA JVP errors.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, jvp

MAX_TASK_BYTES: int = 65_536  # Strict 64 KB/task iso-memory cap
_MAGIC: bytes = b"MZP1"
# Header: magic(4s), task_id(I), d_k(I), seq_len(I), num_dec(I), vocab_m(I),
#         eps_k(f), beta_ce(f), float_dtype_code(B: 0=fp32, 1=fp16)
_HEADER_FMT: str = "<4sIIIIIffB"
_HEADER_SIZE: int = struct.calcsize(_HEADER_FMT)


def build_tail_indices(vocab_size: int, verbalizer_ids: torch.Tensor) -> torch.Tensor:
    """Return sorted complement indices V \\ V_k for JVP-safe LogSumExp."""
    v_ids = verbalizer_ids.to(dtype=torch.long)
    if v_ids.ndim != 1 or v_ids.numel() == 0:
        raise ValueError("verbalizer_ids must be a non-empty 1D tensor.")
    if v_ids.numel() >= vocab_size:
        raise ValueError("verbalizer_ids must be a strict subset of the vocabulary.")
    if torch.unique(v_ids).numel() != v_ids.numel():
        raise ValueError("verbalizer_ids must contain unique token IDs.")
    if int(v_ids.min()) < 0 or int(v_ids.max()) >= vocab_size:
        raise ValueError("verbalizer_ids out of range for vocab_size.")

    mask = torch.ones(vocab_size, dtype=torch.bool, device=v_ids.device)
    mask[v_ids] = False
    return torch.nonzero(mask, as_tuple=False).squeeze(-1)


def compress_logits(
    full_logits: torch.Tensor,
    verbalizer_ids: torch.Tensor,
    tail_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compress full-vocab logits (..., V) -> (..., |V_k| + 1) with exact z_tail.

    Uses index_select rather than -inf masking so forward-mode AD (torch.func.jvp)
    and backward autograd remain strictly NaN-free.
    """
    vocab_size = full_logits.shape[-1]
    v_ids = verbalizer_ids.to(device=full_logits.device, dtype=torch.long)
    if tail_ids is None:
        t_ids = build_tail_indices(vocab_size, v_ids)
    else:
        t_ids = tail_ids.to(device=full_logits.device, dtype=torch.long)

    active_logits = full_logits.index_select(-1, v_ids)
    tail_logits = full_logits.index_select(-1, t_ids)
    z_tail = torch.logsumexp(tail_logits, dim=-1, keepdim=True)
    return torch.cat([active_logits, z_tail], dim=-1)


@dataclass
class LLMTaskProbeWitness:
    """Byte-audited per-task geometric witness for MIZPAH-NL-LORA / MIZPAH-JVP."""

    task_id: int
    input_ids: torch.Tensor           # (d_k, L) int32
    seq_lengths: torch.Tensor         # (d_k,) int16
    decision_positions: torch.Tensor  # (d_k, s) int16
    verbalizer_ids: torch.Tensor      # (M,) int32
    anchor_logits: torch.Tensor       # (d_k, s, M + 1) float32 or float16
    val_probe_grad: torch.Tensor      # (d_k, s, M + 1) float32 or float16
    whitened_gram: torch.Tensor       # (d_k * s, d_k * s) float32 or float16
    epsilon_k: float = 0.05
    beta_ce: float = 0.5
    float_storage_dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        if self.float_storage_dtype not in (torch.float32, torch.float16):
            raise ValueError("float_storage_dtype must be torch.float32 or torch.float16.")
        self.input_ids = self.input_ids.detach().cpu().to(torch.int32).contiguous()
        self.seq_lengths = self.seq_lengths.detach().cpu().to(torch.int16).contiguous()
        self.decision_positions = (
            self.decision_positions.detach().cpu().to(torch.int16).contiguous()
        )
        self.verbalizer_ids = (
            self.verbalizer_ids.detach().cpu().to(torch.int32).contiguous()
        )
        self.anchor_logits = (
            self.anchor_logits.detach().cpu().to(self.float_storage_dtype).contiguous()
        )
        self.val_probe_grad = (
            self.val_probe_grad.detach().cpu().to(self.float_storage_dtype).contiguous()
        )
        self.whitened_gram = (
            self.whitened_gram.detach().cpu().to(self.float_storage_dtype).contiguous()
        )
        self._validate_shapes()

    def _validate_shapes(self) -> None:
        d_k, seq_len = self.input_ids.shape
        if self.seq_lengths.shape != (d_k,):
            raise ValueError(f"Expected seq_lengths ({d_k},), got {self.seq_lengths.shape}")
        if self.decision_positions.ndim != 2 or self.decision_positions.shape[0] != d_k:
            raise ValueError("decision_positions must have shape (d_k, s).")
        s = self.decision_positions.shape[1]
        if int(self.decision_positions.min()) < 0 or int(self.decision_positions.max()) >= seq_len:
            raise ValueError("decision_positions out of bounds for sequence length L.")
        m = self.verbalizer_ids.shape[0]
        expected_logits = (d_k, s, m + 1)
        if self.anchor_logits.shape != expected_logits:
            raise ValueError(f"anchor_logits {self.anchor_logits.shape} != {expected_logits}")
        if self.val_probe_grad.shape != expected_logits:
            raise ValueError(f"val_probe_grad {self.val_probe_grad.shape} != {expected_logits}")
        n_obs = d_k * s
        if self.whitened_gram.shape != (n_obs, n_obs):
            raise ValueError(f"whitened_gram {self.whitened_gram.shape} != {(n_obs, n_obs)}")

    def byte_breakdown(self) -> Dict[str, int]:
        """Exact byte accounting of every serialized field."""
        f_bytes = 4 if self.float_storage_dtype == torch.float32 else 2
        breakdown = {
            "header": _HEADER_SIZE,
            "input_ids": self.input_ids.numel() * 4,
            "seq_lengths": self.seq_lengths.numel() * 2,
            "decision_positions": self.decision_positions.numel() * 2,
            "verbalizer_ids": self.verbalizer_ids.numel() * 4,
            "anchor_logits": self.anchor_logits.numel() * f_bytes,
            "val_probe_grad": self.val_probe_grad.numel() * f_bytes,
            "whitened_gram": self.whitened_gram.numel() * f_bytes,
        }
        breakdown["total_bytes"] = sum(breakdown.values())
        return breakdown

    def to_bytes(self, enforce_cap: bool = True, max_bytes: int = MAX_TASK_BYTES) -> bytes:
        """Serialize into a deterministic little-endian binary payload."""
        d_k, seq_len = self.input_ids.shape
        num_dec = self.decision_positions.shape[1]
        vocab_m = self.verbalizer_ids.shape[0]
        dtype_code = 0 if self.float_storage_dtype == torch.float32 else 1
        np_fdtype = "<f4" if dtype_code == 0 else "<f2"

        header = struct.pack(
            _HEADER_FMT,
            _MAGIC,
            int(self.task_id),
            int(d_k),
            int(seq_len),
            int(num_dec),
            int(vocab_m),
            float(self.epsilon_k),
            float(self.beta_ce),
            dtype_code,
        )
        parts = [
            header,
            np.asarray(self.input_ids.numpy(), dtype="<i4").tobytes(),
            np.asarray(self.seq_lengths.numpy(), dtype="<i2").tobytes(),
            np.asarray(self.decision_positions.numpy(), dtype="<i2").tobytes(),
            np.asarray(self.verbalizer_ids.numpy(), dtype="<i4").tobytes(),
            np.asarray(self.anchor_logits.numpy(), dtype=np_fdtype).tobytes(),
            np.asarray(self.val_probe_grad.numpy(), dtype=np_fdtype).tobytes(),
            np.asarray(self.whitened_gram.numpy(), dtype=np_fdtype).tobytes(),
        ]
        payload = b"".join(parts)
        if enforce_cap and len(payload) > max_bytes:
            raise ValueError(
                f"Witness for task {self.task_id} is {len(payload)} bytes, "
                f"exceeding the strict {max_bytes}-byte cap."
            )
        return payload

    @classmethod
    def from_bytes(cls, payload: bytes) -> "LLMTaskProbeWitness":
        """Deserialize a binary payload back into an LLMTaskProbeWitness."""
        if len(payload) < _HEADER_SIZE:
            raise ValueError("Payload truncated before header.")
        magic, task_id, d_k, seq_len, num_dec, vocab_m, eps_k, beta_ce, dtype_code = (
            struct.unpack(_HEADER_FMT, payload[:_HEADER_SIZE])
        )
        if magic != _MAGIC:
            raise ValueError(f"Invalid magic header: {magic!r}")
        if dtype_code not in (0, 1):
            raise ValueError(f"Unknown float dtype code: {dtype_code}")

        f_dtype = torch.float32 if dtype_code == 0 else torch.float16
        np_fdtype = np.dtype("<f4" if dtype_code == 0 else "<f2")
        offset = _HEADER_SIZE

        def _read(shape: Tuple[int, ...], dt: np.dtype) -> torch.Tensor:
            nonlocal offset
            count = int(math.prod(shape))
            nbytes = count * dt.itemsize
            if offset + nbytes > len(payload):
                raise ValueError("Payload truncated while reading tensor.")
            arr = np.frombuffer(payload, dtype=dt, count=count, offset=offset).copy()
            offset += nbytes
            return torch.from_numpy(arr.reshape(shape))

        input_ids = _read((d_k, seq_len), np.dtype("<i4"))
        seq_lengths = _read((d_k,), np.dtype("<i2"))
        decision_positions = _read((d_k, num_dec), np.dtype("<i2"))
        verbalizer_ids = _read((vocab_m,), np.dtype("<i4"))
        anchor_logits = _read((d_k, num_dec, vocab_m + 1), np_fdtype)
        val_probe_grad = _read((d_k, num_dec, vocab_m + 1), np_fdtype)
        whitened_gram = _read((d_k * num_dec, d_k * num_dec), np_fdtype)

        if offset != len(payload):
            raise ValueError(f"Trailing bytes in payload: {len(payload) - offset}")

        return cls(
            task_id=task_id,
            input_ids=input_ids,
            seq_lengths=seq_lengths,
            decision_positions=decision_positions,
            verbalizer_ids=verbalizer_ids,
            anchor_logits=anchor_logits,
            val_probe_grad=val_probe_grad,
            whitened_gram=whitened_gram,
            epsilon_k=eps_k,
            beta_ce=beta_ce,
            float_storage_dtype=f_dtype,
        )


def backward_transfer_ellipsoid_constraint(
    witness: LLMTaskProbeWitness,
    current_compressed_logits: torch.Tensor,
    eps_norm: float = 1e-12,
) -> torch.Tensor:
    """Compute norm-form Backward-Transfer Ellipsoid violation c_k(theta) <= 0.

    c_k(theta) = || W_k (f_tilde(X_Zk) - Y_anchor) + (1/beta_CE) W_k^{+T} g_k ||_F - R_k
    """
    device = current_compressed_logits.device
    calc_dtype = (
        torch.float64 if current_compressed_logits.dtype == torch.float64 else torch.float32
    )
    d_k, s, c_dim = current_compressed_logits.shape
    n_obs = d_k * s

    anchor = witness.anchor_logits.to(device=device, dtype=calc_dtype).reshape(n_obs, c_dim)
    g_k = witness.val_probe_grad.to(device=device, dtype=calc_dtype).reshape(n_obs, c_dim)
    w_k = witness.whitened_gram.to(device=device, dtype=calc_dtype)
    delta = current_compressed_logits.to(dtype=calc_dtype).reshape(n_obs, c_dim) - anchor

    w_pinv_t_g = torch.linalg.pinv(w_k).T @ g_k
    shift = w_pinv_t_g / witness.beta_ce
    radius = torch.sqrt(
        torch.sum(shift * shift) + (2.0 * witness.epsilon_k) / witness.beta_ce
    )
    shifted = w_k @ delta + shift
    norm_val = torch.sqrt(torch.sum(shifted * shifted) + eps_norm)
    return norm_val - radius


class MizpahNLLoRAConstraintManager:
    """O(1)-VRAM sequential Rockafellar-Wets AL accumulator with EMA ratio clipping."""

    def __init__(
        self,
        rho: float = 5.0,
        ratio_gamma: float = 1.0,
        ema_decay: float = 0.95,
        min_floor: float = 1e-3,
        max_task_bytes: int = MAX_TASK_BYTES,
    ) -> None:
        self.rho = rho
        self.ratio_gamma = ratio_gamma
        self.ema_decay = ema_decay
        self.min_floor = min_floor
        self.max_task_bytes = max_task_bytes
        self.witnesses: List[LLMTaskProbeWitness] = []
        self.duals: List[float] = []
        self.ema_task_grad_norm: Optional[float] = None

    def register_witness(self, witness: LLMTaskProbeWitness) -> int:
        """Audit byte budget and append a new task witness."""
        raw = witness.to_bytes(enforce_cap=True, max_bytes=self.max_task_bytes)
        self.witnesses.append(witness)
        self.duals.append(0.0)
        return len(raw)

    def combine_with_ratio_clipping(
        self,
        task_grads: Sequence[torch.Tensor],
        const_grads: Sequence[torch.Tensor],
    ) -> List[torch.Tensor]:
        """Apply EMA-floored Dual-Gradient Ratio Clipping (AdamW/GRPO safe)."""
        task_norm = float(
            torch.sqrt(sum(torch.sum(g * g) for g in task_grads) + 1e-16).item()
        )
        const_norm = float(
            torch.sqrt(sum(torch.sum(g * g) for g in const_grads) + 1e-16).item()
        )
        if self.ema_task_grad_norm is None:
            self.ema_task_grad_norm = max(task_norm, self.min_floor)
        else:
            self.ema_task_grad_norm = (
                self.ema_decay * self.ema_task_grad_norm
                + (1.0 - self.ema_decay) * task_norm
            )

        floor_val = max(0.5 * self.ema_task_grad_norm, self.min_floor)
        cap = self.ratio_gamma * max(task_norm, floor_val)
        scale = min(1.0, cap / (const_norm + 1e-8))
        return [gt + scale * gc for gt, gc in zip(task_grads, const_grads)]

    def step_constraints_o1_vram(
        self,
        model: nn.Module,
        trainable_params: Sequence[nn.Parameter],
        update_duals: bool = True,
    ) -> Tuple[List[torch.Tensor], List[float]]:
        """Accumulate constraint gradients sequentially (O(1) peak activation VRAM)."""
        accum = [torch.zeros_like(p) for p in trainable_params]
        violations: List[float] = []
        device = trainable_params[0].device

        for idx, witness in enumerate(self.witnesses):
            ids = witness.input_ids.to(device=device, dtype=torch.long)
            dec_pos = witness.decision_positions.to(device=device, dtype=torch.long)
            full_logits = model(ids, dec_pos)
            comp_logits = compress_logits(full_logits, witness.verbalizer_ids)
            c_k = backward_transfer_ellipsoid_constraint(witness, comp_logits)

            lam = self.duals[idx]
            shifted_dual = F.relu(c_k * self.rho + lam)
            al_loss = (shifted_dual * shifted_dual - lam * lam) / (2.0 * self.rho)

            grads = torch.autograd.grad(
                al_loss, trainable_params, retain_graph=False, allow_unused=False
            )
            for acc, g in zip(accum, grads):
                acc.add_(g.detach())

            c_val = float(c_k.detach().item())
            violations.append(c_val)
            if update_duals:
                self.duals[idx] = max(0.0, lam + self.rho * c_val)

        return accum, violations


# ---------------------------------------------------------------------------
# Eager-mode 2-layer Causal Transformer with LoRA for exact JVP verification
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Frozen base linear layer + trainable low-rank LoRA adapter (B @ A)."""

    def __init__(
        self, in_features: int, out_features: int, rank: int = 4, alpha: float = 8.0
    ) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.empty(out_features, rank))
        self.scaling = alpha / float(rank)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.normal_(self.lora_B, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling


class EagerCausalBlock(nn.Module):
    """Single causal Transformer block using eager attention (100% JVP-safe)."""

    def __init__(self, d_model: int, n_heads: int, lora_rank: int = 4) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = LoRALinear(d_model, d_model, rank=lora_rank)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = LoRALinear(d_model, d_model, rank=lora_rank)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, 2 * d_model)
        self.fc2 = nn.Linear(2 * d_model, d_model)

        for mod in (self.ln1, self.k_proj, self.o_proj, self.ln2, self.fc1, self.fc2):
            for p in mod.parameters():
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        # Finite additive causal mask avoids 0 * inf = NaN under forward-mode JVP
        upper = torch.triu(
            torch.ones((seq_len, seq_len), device=x.device, dtype=x.dtype), diagonal=1
        )
        scores = scores - 1e9 * upper
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.o_proj(out)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class TinyCausalLoRATransformer(nn.Module):
    """2-layer eager causal Transformer with LoRA adapters on Q/V projections."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        max_seq_len: int = 128,
        lora_rank: int = 4,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [EagerCausalBlock(d_model, n_heads, lora_rank=lora_rank) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        for mod in (self.tok_emb, self.pos_emb, self.ln_f, self.lm_head):
            for p in mod.parameters():
                p.requires_grad_(False)

    def lora_named_parameters(self) -> Dict[str, nn.Parameter]:
        return {n: p for n, p in self.named_parameters() if p.requires_grad}

    def forward(
        self, input_ids: torch.Tensor, decision_positions: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        batch_idx = torch.arange(bsz, device=input_ids.device).unsqueeze(1)
        selected = x[batch_idx, decision_positions.long()]  # (B, s, d_model)
        return self.lm_head(selected)  # (B, s, vocab_size)


def compute_lora_compressed_logits_jvp(
    model: TinyCausalLoRATransformer,
    input_ids: torch.Tensor,
    decision_positions: torch.Tensor,
    verbalizer_ids: torch.Tensor,
    tangents: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (compressed_logits, J_LoRA @ tangents) via eager torch.func.jvp."""
    lora_params = model.lora_named_parameters()
    frozen_state: Dict[str, torch.Tensor] = {
        k: v for k, v in model.named_parameters() if k not in lora_params
    }
    frozen_state.update(dict(model.named_buffers()))
    tail_ids = build_tail_indices(model.vocab_size, verbalizer_ids.to(input_ids.device))

    def _fn(active_lora: Dict[str, torch.Tensor]) -> torch.Tensor:
        merged_state = {**frozen_state, **active_lora}
        full_logits = functional_call(model, merged_state, (input_ids, decision_positions))
        return compress_logits(full_logits, verbalizer_ids, tail_ids=tail_ids)

    return jvp(_fn, (lora_params,), (tangents,))