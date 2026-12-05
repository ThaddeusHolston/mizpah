"""
mizpah_hf_peft.py — Production HuggingFace PeftModel Wrapper for MIZPAH-NL-LORA / Ellipsoid-GRPO (v1.1).

Features:
1. True pre-lm_head hidden-state slicing: gathers only the (d_k, D) decision-token
   hidden states (and (B*G, gen_len, D) completion states in GRPO) before projecting
   through lm_head, avoiding full-sequence full-vocab materialization.
2. Exact P_perp row mean-centering in open-vocabulary logit compression and vmap(jvp),
   removing the zero-curvature softmax shift gauge mode while preserving beta_CE = 0.5,
   with minimal target-only verbalizer calibration (max_verbalizer=None) by default.
3. Exception-safe dropout toggling around probe and rollout passes for deterministic
   c_k(theta) and exact importance-sampling ratios even when lora_dropout > 0.
4. Strict <= 64.0 KB/task binary wire-format witnesses (MZP3) with probe-space
   Fenchel duals (xi_dual, mu_dual) for basis-agnostic Boyle-Dykstra warm-starting.
5. Scoped torch.nn.attention.sdpa_kernel(SDPBackend.MATH) strictly around vmap(jvp)
   so main SFT/GRPO forward/backward passes retain FlashAttention speed.
6. Decoupled stage-anchored trust region (weight_decay=0.0), c_post-driven
   Rockafellar-Wets duals, gated step-space AdamW momentum projection, and
   reference-free Ellipsoid-GRPO (beta_KL = 0) sharing the same calibrated witnesses.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import struct
from typing import Deque, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, jvp, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel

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
# 1. HuggingFace PeftModel Pre-lm_head Slicing & Dropout Context
# ---------------------------------------------------------------------------


def resolve_hf_backbone_and_head(model: nn.Module) -> Tuple[nn.Module, nn.Module, int]:
    """Resolves (backbone, lm_head, vocab_size) for standard HF CausalLMs and PeftModels."""
    raw = model.get_base_model() if hasattr(model, "get_base_model") else model

    backbone = None
    for attr in ("model", "transformer", "gpt_neox", "decoder"):
        cand = getattr(raw, attr, None)
        if isinstance(cand, nn.Module):
            backbone = cand
            break
    if backbone is None:
        raise ValueError(
            f"Could not locate transformer backbone on {type(raw).__name__}. "
            "Expected attribute 'model', 'transformer', 'gpt_neox', or 'decoder'."
        )

    lm_head = None
    for attr in ("lm_head", "embed_out", "output"):
        cand = getattr(raw, attr, None)
        if isinstance(cand, nn.Module):
            lm_head = cand
            break
    if lm_head is None:
        raise ValueError(
            f"Could not locate LM head on {type(raw).__name__}. "
            "Expected attribute 'lm_head', 'embed_out', or 'output'."
        )

    vocab_size = getattr(getattr(raw, "config", None), "vocab_size", None)
    if vocab_size is None:
        vocab_size = getattr(lm_head, "out_features", None)
    if vocab_size is None:
        raise ValueError("Could not infer vocab_size from model.config or lm_head.")

    return backbone, lm_head, int(vocab_size)


class _PreHeadProbeModule(nn.Module):
    """Slices last_hidden_state at eval_pos BEFORE lm_head (functional_call & vmap safe)."""

    def __init__(self, backbone: nn.Module, lm_head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.lm_head = lm_head

    def forward_features_and_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        eval_pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        h = out.last_hidden_state  # (B, L, D)
        pos_idx = eval_pos.long().view(-1, 1, 1).expand(-1, 1, h.size(-1))
        h_target = h.gather(dim=1, index=pos_idx).squeeze(1)  # (B, D)
        logits = self.lm_head(h_target)  # (B, V) — never materializes (B, L, V)
        return h_target, logits

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        eval_pos: torch.Tensor,
    ) -> torch.Tensor:
        _, logits = self.forward_features_and_logits(input_ids, attention_mask, eval_pos)
        return logits


@contextmanager
def _deterministic_probe_mode(model: nn.Module) -> Iterator[None]:
    """Disables all nn.Dropout layers (including PEFT lora_dropout) during probe/rollout passes."""
    saved: List[Tuple[nn.Module, bool]] = []
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            saved.append((mod, mod.training))
            mod.eval()
    try:
        yield
    finally:
        for mod, was_training in saved:
            mod.train(was_training)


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
# 2. Exact Open-Vocabulary Logit Compression (P_perp) & Wire-Audited Witness
# ---------------------------------------------------------------------------


def get_tail_indices(vocab_size: int, verbalizer_ids: torch.Tensor) -> torch.Tensor:
    """Computes static complement indices V \\ V_k outside traced jvp/vmap closures."""
    tail_mask = torch.ones(vocab_size, dtype=torch.bool, device=verbalizer_ids.device)
    tail_mask[verbalizer_ids.long()] = False
    return torch.nonzero(tail_mask, as_tuple=False).squeeze(-1)


def compress_open_vocab_logits(
    full_logits: torch.Tensor,
    verbalizer_ids: torch.Tensor,
    tail_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Maps (B, V) logits -> row mean-centered (B, |V_k| + 1) in float32 via P_perp.
    Removes the zero-curvature softmax shift gauge mode (1 in ker(H_CE)) while
    leaving softmax probabilities, gradients, and the beta_CE = 0.5 bound exact.
    """
    logits_f32 = full_logits.float()
    v_idx = verbalizer_ids.to(device=logits_f32.device, dtype=torch.long)
    if tail_ids is None:
        tail_ids = get_tail_indices(logits_f32.size(-1), v_idx)
    else:
        tail_ids = tail_ids.to(device=logits_f32.device, dtype=torch.long)
    z_active = logits_f32.index_select(-1, v_idx)
    z_tail = torch.logsumexp(logits_f32.index_select(-1, tail_ids), dim=-1, keepdim=True)
    z_tilde = torch.cat([z_active, z_tail], dim=-1)
    return z_tilde - z_tilde.mean(dim=-1, keepdim=True)


@dataclass
class MizpahHFWitness:
    """Strict <= 64.0 KB/task binary witness with probe-space Fenchel dual buffers."""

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
    center_energy: torch.Tensor    # () float32 scalar
    lam: torch.Tensor              # () float32 Rockafellar-Wets multiplier >= 0
    rho: torch.Tensor              # () float32 Augmented Lagrangian penalty > 0
    mu_dual: torch.Tensor          # () float32 secular root warm-start >= 0
    eps_k: float
    maxvol_bound: float
    _tail_ids: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)

    def tail_ids(self, device: torch.device) -> torch.Tensor:
        if self._tail_ids is None or self._tail_ids.device != device:
            self._tail_ids = get_tail_indices(
                self.vocab_size, self.verbalizer_ids.to(device=device)
            )
        return self._tail_ids

    def to(self, device: torch.device) -> "MizpahHFWitness":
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
    ) -> "MizpahHFWitness":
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
# 3. Goreinov-Oseledets MaxVol & HF Witness Calibration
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


def _make_attention_mask(
    input_ids: torch.Tensor, pad_token_id: Optional[int]
) -> torch.Tensor:
    if pad_token_id is None:
        return torch.ones_like(input_ids, dtype=torch.long)
    return (input_ids != pad_token_id).long()


@torch.no_grad()
def calibrate_hf_peft_witness(
    model: nn.Module,
    train_ids: torch.Tensor,
    train_eval_pos: torch.Tensor,
    val_ids: torch.Tensor,
    val_eval_pos: torch.Tensor,
    val_targets: torch.Tensor,
    task_id: int,
    task_name: str,
    pad_token_id: Optional[int] = None,
    d_k: int = 32,
    max_verbalizer: Optional[int] = None,
    eps_k: float = 0.02,
    rho_init: float = 10.0,
    eps_mv: float = 1e-2,
    batch_size: int = 32,
) -> MizpahHFWitness:
    """
    Calibrates a <= 64 KB/task witness via batched pre-lm_head hidden-state slicing.

    When `max_verbalizer` is None (default) or <= 0, uses strictly the exact unique
    target verbalizer token IDs present in `val_targets` (zero filler tokens).
    """
    backbone, lm_head, vocab_size = resolve_hf_backbone_and_head(model)
    probe_mod = _PreHeadProbeModule(backbone, lm_head)
    device = next(model.parameters()).device

    def _collect(ids_all: torch.Tensor, pos_all: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats_list, logits_list = [], []
        for s in range(0, ids_all.size(0), batch_size):
            b_ids = ids_all[s : s + batch_size].to(device=device, dtype=torch.long)
            b_pos = pos_all[s : s + batch_size].to(device=device, dtype=torch.long)
            b_mask = _make_attention_mask(b_ids, pad_token_id)
            h_t, l_t = probe_mod.forward_features_and_logits(b_ids, b_mask, b_pos)
            feats_list.append(h_t.float())
            logits_list.append(l_t.float())
        return torch.cat(feats_list, dim=0), torch.cat(logits_list, dim=0)

    with _deterministic_probe_mode(model):
        H_tr, _ = _collect(train_ids, train_eval_pos)
        H_val, val_logits = _collect(val_ids, val_eval_pos)

        n_val = val_ids.size(0)
        val_targets_dev = val_targets.to(device=device, dtype=torch.long)
        uniq_targets = torch.unique(val_targets_dev)

        if max_verbalizer is None or max_verbalizer <= 0:
            verbalizer_ids = uniq_targets.sort().values.to(torch.int32)
        else:
            if uniq_targets.numel() > max_verbalizer:
                raise ValueError("Validation target token count exceeds max_verbalizer budget.")
            if uniq_targets.numel() < max_verbalizer:
                mean_probs = F.softmax(val_logits, dim=-1).mean(dim=0)
                mean_probs[uniq_targets] = -1.0
                extra = torch.topk(mean_probs, k=max_verbalizer - uniq_targets.numel()).indices
                verbalizer_ids = torch.cat([uniq_targets, extra]).sort().values.to(torch.int32)
            else:
                verbalizer_ids = uniq_targets.sort().values.to(torch.int32)

        tail_ids = get_tail_indices(vocab_size, verbalizer_ids)
        local_y = torch.searchsorted(verbalizer_ids.long(), val_targets_dev)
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

        Z_cpu = Z_k.cpu()
        probe_ids = train_ids[Z_cpu].to(device=device, dtype=torch.int32).contiguous()
        probe_pos = train_eval_pos[Z_cpu].to(device=device, dtype=torch.int16).contiguous()
        probe_mask = _make_attention_mask(probe_ids.long(), pad_token_id)
        _, anchor_full_logits = probe_mod.forward_features_and_logits(
            probe_ids.long(), probe_mask, probe_pos.long()
        )
        Y_anchor = compress_open_vocab_logits(
            anchor_full_logits, verbalizer_ids, tail_ids
        ).double()

    wg = W_pinv_T @ g_k
    wg_sq = (wg * wg).sum()
    R_k = torch.sqrt(wg_sq / (BETA_CE * BETA_CE) + (2.0 * eps_k) / BETA_CE)
    B_k = (W_k @ Y_anchor) - (1.0 / BETA_CE) * wg
    center_energy = (0.5 / BETA_CE) * wg_sq

    B_f32 = B_k.float().contiguous()
    witness = MizpahHFWitness(
        task_id=task_id,
        task_name=task_name,
        vocab_size=vocab_size,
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
    return witness


# ---------------------------------------------------------------------------
# 4. Tangent-Space MIZPAH-JVP (SDPBackend.MATH) & Boyle-Dykstra Projector
# ---------------------------------------------------------------------------


@dataclass
class LinearizedEllipsoidFactor:
    A_k: torch.Tensor
    U_k: torch.Tensor
    sigma_k: torch.Tensor
    V_k: torch.Tensor
    y_tilde: torch.Tensor
    R_eff_sq: torch.Tensor
    has_active_rank: bool


def factorize_tangent_ellipsoid(
    A_k: torch.Tensor, y_k: torch.Tensor, R_k: torch.Tensor
) -> LinearizedEllipsoidFactor:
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
    num_sweeps: int = 16,
    use_warm_start: bool = True,
    update_duals_inplace: bool = True,
) -> torch.Tensor:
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


def build_active_tangent_basis(
    candidates: Sequence[torch.Tensor], max_rank: int
) -> torch.Tensor:
    selected = list(candidates)[:max_rank]
    mat = torch.stack(selected, dim=1).double()
    norms = torch.linalg.vector_norm(mat, dim=0, keepdim=True).clamp_min(1e-12)
    Q, _ = torch.linalg.qr(mat / norms, mode="reduced")
    return Q.to(candidates[0].dtype).contiguous()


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
    deltas = torch._foreach_sub(anchor_params, lora_params)
    torch._foreach_add_(lora_params, deltas, alpha=step_scale)


@torch.no_grad()
def project_adamw_momentum_after_jvp(
    optimizer: torch.optim.Optimizer,
    lora_params: Sequence[nn.Parameter],
    p_prop_snapshot: Sequence[torch.Tensor],
    damping: float = 0.5,
) -> torch.Tensor:
    """Removes the outward component of AdamW step direction u = -m / s_hat."""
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
# 5. Reference-Free Ellipsoid-GRPO Rollout Sampling & Surrogate Loss
# ---------------------------------------------------------------------------


@dataclass
class HFGRPORolloutBatch:
    """KV-cached rollout bundle for reference-free Ellipsoid-GRPO on HF PeftModels."""

    seq_ids: torch.Tensor          # (B * G, prompt_len + gen_len) int64
    attention_mask: torch.Tensor   # (B * G, prompt_len + gen_len) int64
    old_token_logps: torch.Tensor  # (B * G, gen_len) float32
    completion_mask: torch.Tensor  # (B * G, gen_len) float32
    prompt_len: int
    group_size: int
    temperature: float = 1.0

    @property
    def completion_ids(self) -> torch.Tensor:
        return self.seq_ids[:, self.prompt_len :]


def _left_pad_prompts(
    prompt_ids: torch.Tensor,
    prompt_attention_mask: torch.Tensor,
    pad_token_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Aligns variable-length prompts to left-padding so completions append contiguously."""
    if bool(prompt_attention_mask.all().item()):
        return prompt_ids, prompt_attention_mask

    bsz = prompt_ids.size(0)
    active_rows = [
        prompt_ids[i][prompt_attention_mask[i].bool()] for i in range(bsz)
    ]
    max_len = max(1, max(int(r.numel()) for r in active_rows))
    out_ids = torch.full(
        (bsz, max_len), pad_token_id, dtype=prompt_ids.dtype, device=prompt_ids.device
    )
    out_mask = torch.zeros(
        (bsz, max_len),
        dtype=prompt_attention_mask.dtype,
        device=prompt_attention_mask.device,
    )
    for i, row in enumerate(active_rows):
        n_tok = int(row.numel())
        if n_tok > 0:
            out_ids[i, max_len - n_tok :] = row
            out_mask[i, max_len - n_tok :] = 1
    return out_ids, out_mask


@torch.no_grad()
def sample_hf_group_rollouts(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    gen_len: int,
    group_size: int,
    prompt_attention_mask: Optional[torch.Tensor] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> HFGRPORolloutBatch:
    """
    Samples `group_size` completions per prompt via KV-cached decoding with exact
    position_ids alignment and dropout disabled.
    """
    if gen_len <= 0:
        raise ValueError(f"gen_len must be > 0, got {gen_len}.")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0.0, got {temperature}.")

    backbone, lm_head, _ = resolve_hf_backbone_and_head(model)
    device = next(model.parameters()).device
    pad_id = 0 if pad_token_id is None else int(pad_token_id)

    p_ids = prompt_ids.to(device=device, dtype=torch.long)
    if prompt_attention_mask is None:
        p_mask = _make_attention_mask(p_ids, pad_token_id)
    else:
        p_mask = prompt_attention_mask.to(device=device, dtype=torch.long)

    p_ids, p_mask = _left_pad_prompts(p_ids, p_mask, pad_id)
    prompt_len = int(p_ids.size(1))

    seq = p_ids.repeat_interleave(group_size, dim=0)
    attn_mask = p_mask.repeat_interleave(group_size, dim=0)
    total_rows = int(seq.size(0))

    finished = torch.zeros(total_rows, dtype=torch.bool, device=device)
    gen_logps: List[torch.Tensor] = []
    gen_masks: List[torch.Tensor] = []

    with _deterministic_probe_mode(model):
        pos_ids = (attn_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        out = backbone(
            input_ids=seq,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=True,
            return_dict=True,
        )
        past_kv = out.past_key_values
        last_logits = lm_head(out.last_hidden_state[:, -1, :]).float()

        for step_idx in range(gen_len):
            scaled = last_logits / float(temperature)
            log_probs = F.log_softmax(scaled, dim=-1)

            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cum_probs > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                filt_probs = sorted_probs.masked_fill(remove, 0.0)
                filt_probs = filt_probs / filt_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                sampled_pos = torch.multinomial(filt_probs, num_samples=1)
                next_tok = sorted_idx.gather(-1, sampled_pos)
            else:
                next_tok = torch.multinomial(log_probs.exp(), num_samples=1)

            active = ~finished
            step_mask = active.float()
            tok_lp = log_probs.gather(-1, next_tok).squeeze(-1) * step_mask

            if eos_token_id is not None:
                next_tok = torch.where(
                    active.unsqueeze(-1), next_tok, torch.full_like(next_tok, pad_id)
                )

            gen_logps.append(tok_lp)
            gen_masks.append(step_mask)

            seq = torch.cat([seq, next_tok], dim=1)
            attn_mask = torch.cat([attn_mask, active.long().unsqueeze(-1)], dim=1)

            if eos_token_id is not None:
                finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))

            if step_idx + 1 < gen_len:
                next_pos = (attn_mask.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
                out = backbone(
                    input_ids=next_tok,
                    attention_mask=attn_mask,
                    position_ids=next_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                    return_dict=True,
                )
                past_kv = out.past_key_values
                last_logits = lm_head(out.last_hidden_state[:, -1, :]).float()

    return HFGRPORolloutBatch(
        seq_ids=seq,
        attention_mask=attn_mask,
        old_token_logps=torch.stack(gen_logps, dim=1),
        completion_mask=torch.stack(gen_masks, dim=1),
        prompt_len=prompt_len,
        group_size=group_size,
        temperature=float(temperature),
    )


def compute_hf_grpo_surrogate_loss(
    probe_module: _PreHeadProbeModule,
    rollout: HFGRPORolloutBatch,
    rewards: torch.Tensor,
    cfg: "MizpahHFConfig",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Reference-free clipped GRPO loss (beta_KL = 0) with pre-lm_head completion slicing
    so only the (B * G, gen_len, D) generated states are projected into vocabulary logits.
    """
    device = next(probe_module.parameters()).device
    r_2d = rewards.to(device=device, dtype=torch.float32).reshape(-1, rollout.group_size)
    mean_r = r_2d.mean(dim=1, keepdim=True)
    std_r = r_2d.std(dim=1, unbiased=False, keepdim=True)
    advantages = ((r_2d - mean_r) / (std_r + cfg.adv_eps)).reshape(-1, 1)

    in_ids = rollout.seq_ids[:, :-1].to(device=device, dtype=torch.long)
    in_mask = rollout.attention_mask[:, :-1].to(device=device, dtype=torch.long)
    in_pos_ids = (in_mask.cumsum(dim=-1) - 1).clamp_min(0)

    out = probe_module.backbone(
        input_ids=in_ids,
        attention_mask=in_mask,
        position_ids=in_pos_ids,
        use_cache=False,
        return_dict=True,
    )
    h_comp = out.last_hidden_state[:, rollout.prompt_len - 1 :, :]  # (BG, gen_len, D)
    comp_logits = probe_module.lm_head(h_comp).float() / float(rollout.temperature)

    targets = rollout.completion_ids.to(device=device, dtype=torch.long)
    log_probs = F.log_softmax(comp_logits, dim=-1)
    curr_token_logps = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    old_logps = rollout.old_token_logps.to(device=device, dtype=torch.float32)
    comp_mask = rollout.completion_mask.to(device=device, dtype=torch.float32)

    log_ratio = (curr_token_logps - old_logps) * comp_mask
    ratio = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0))

    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advantages
    masked_obj = torch.minimum(surr1, surr2) * comp_mask

    seq_lens = comp_mask.sum(dim=-1).clamp_min(1.0)
    loss_grpo = -(masked_obj.sum(dim=-1) / seq_lens).mean()
    return loss_grpo, advantages.detach()


# ---------------------------------------------------------------------------
# 6. Production HuggingFace PeftModel Trainer (SFT & Reference-Free GRPO)
# ---------------------------------------------------------------------------


@dataclass
class MizpahHFConfig:
    lr: float = 2e-4
    weight_decay: float = 0.0          # Keep 0.0; decoupled anchored trust region replaces it
    clip_eps: float = 0.2
    grpo_epochs: int = 2               # Multi-epoch updates so PPO clipping actively fires
    adv_eps: float = 1e-6
    gamma_ratio: float = 1.0
    grad_floor: float = 0.5
    min_grad_floor: float = 1e-2
    use_ema_floor: bool = True
    ema_decay: float = 0.95
    lambda_tr: float = 1e-3            # Decoupled stage-anchored trust-region coefficient
    al_dual_update_every: int = 4
    al_rho_growth: float = 1.05
    al_rho_max: float = 500.0
    enable_post_step_jvp: bool = True
    project_adamw_momentum: bool = True
    momentum_proj_tol: float = 0.05
    momentum_damping: float = 0.5
    jvp_trigger_tol: float = 1e-4
    jvp_zero_sync_mode: bool = False
    jvp_every: int = 1
    tangent_rank: int = 12
    dykstra_sweeps: int = 16
    max_jvp_iters: int = 2


@dataclass
class MizpahHFStepReport:
    loss_task: torch.Tensor
    did_jvp_project: bool
    mom_proj_alpha: torch.Tensor
    c_prop: List[torch.Tensor]
    c_post: List[torch.Tensor]
    q_hat_post: List[torch.Tensor]


class MizpahHFPeftTrainer:
    """Continual SFT & Ellipsoid-GRPO trainer for HuggingFace PeftModel CausalLMs."""

    def __init__(
        self,
        model: nn.Module,
        cfg: MizpahHFConfig,
        pad_token_id: Optional[int] = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.pad_token_id = pad_token_id

        backbone, lm_head, self.vocab_size = resolve_hf_backbone_and_head(model)
        self.probe_module = _PreHeadProbeModule(backbone, lm_head)

        named_lora = [
            (n, p) for n, p in self.probe_module.named_parameters() if p.requires_grad
        ]
        if not named_lora:
            raise ValueError("No trainable LoRA parameters found inside backbone/lm_head.")

        self.lora_names: List[str] = [n for n, _ in named_lora]
        self.lora_params: List[nn.Parameter] = [p for _, p in named_lora]
        self.lora_shapes: List[torch.Size] = [p.shape for p in self.lora_params]
        self.lora_dtypes: List[torch.dtype] = [p.dtype for p in self.lora_params]

        lora_name_set = set(self.lora_names)
        self.frozen_state: Dict[str, torch.Tensor] = {
            k: v
            for k, v in self.probe_module.named_parameters()
            if k not in lora_name_set
        }
        self.frozen_state.update(dict(self.probe_module.named_buffers()))

        self.optimizer = torch.optim.AdamW(
            self.lora_params, lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self.stage_anchor: List[torch.Tensor] = [p.detach().clone() for p in self.lora_params]
        self.step_history: Deque[torch.Tensor] = deque(maxlen=4)

        device = self.lora_params[0].device
        self.floor_buf = torch.tensor(cfg.grad_floor, dtype=torch.float32, device=device)
        self.step_count: int = 0

    def snapshot_stage_anchor(self, reset_optimizer: bool = True) -> None:
        """Snapshots LoRA weights as stage anchor and optionally resets AdamW moments."""
        for anc, p in zip(self.stage_anchor, self.lora_params):
            anc.copy_(p.detach())
        self.step_history.clear()
        if reset_optimizer:
            self.optimizer.state.clear()
            self.floor_buf.fill_(self.cfg.grad_floor)

    def evaluate_witness(
        self, witness: MizpahHFWitness
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluates c_k(theta) <= 0 and q_hat_k using pre-lm_head hidden-state slicing."""
        probe_ids = witness.probe_token_ids.long()
        probe_mask = _make_attention_mask(probe_ids, self.pad_token_id)
        full_logits = self.probe_module(probe_ids, probe_mask, witness.probe_eval_pos.long())
        z_tilde = compress_open_vocab_logits(
            full_logits, witness.verbalizer_ids, witness.tail_ids(full_logits.device)
        )
        diff = (witness.W_k @ z_tilde) - witness.B_k
        fro_sq = diff.square().sum()
        c_k = torch.sqrt(fro_sq + 1e-12) - witness.R_k
        q_hat_k = 0.5 * BETA_CE * fro_sq - witness.center_energy
        return c_k, q_hat_k

    @torch.no_grad()
    def _compute_witness_tangent_jacobian(
        self,
        primals_tuple: Tuple[torch.Tensor, ...],
        basis: torch.Tensor,
        witness: MizpahHFWitness,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes A_k = W_k * J_LoRA[B] via vmap(jvp) strictly under SDPBackend.MATH."""
        device = basis.device
        tail_ids = witness.tail_ids(device)
        v_idx = witness.verbalizer_ids.to(device=device, dtype=torch.long)
        probe_ids = witness.probe_token_ids.long()
        probe_pos = witness.probe_eval_pos.long()
        probe_mask = _make_attention_mask(probe_ids, self.pad_token_id)
        W_k = witness.W_k

        def whitened_probe_fn(*lora_tensors: torch.Tensor) -> torch.Tensor:
            merged_state = {**self.frozen_state, **dict(zip(self.lora_names, lora_tensors))}
            full_logits = functional_call(
                self.probe_module, merged_state, (probe_ids, probe_mask, probe_pos)
            ).float()
            z_active = full_logits.index_select(-1, v_idx)
            z_tail = torch.logsumexp(
                full_logits.index_select(-1, tail_ids), dim=-1, keepdim=True
            )
            z_tilde = torch.cat([z_active, z_tail], dim=-1)
            z_tilde = z_tilde - z_tilde.mean(dim=-1, keepdim=True)
            return (W_k @ z_tilde).reshape(-1)

        def single_tangent_jvp(flat_dir: torch.Tensor) -> torch.Tensor:
            raw_tangents = unflatten_to_shapes(flat_dir, self.lora_shapes)
            typed_tangents = tuple(
                t.to(dtype=dt) for t, dt in zip(raw_tangents, self.lora_dtypes)
            )
            _, jvp_out = jvp(whitened_probe_fn, primals_tuple, typed_tangents)
            return jvp_out

        # Scoped SDPBackend.MATH enables exact forward-mode AD without affecting main SDPA
        with _deterministic_probe_mode(self.model), sdpa_kernel(SDPBackend.MATH):
            base_whitened = whitened_probe_fn(*primals_tuple)
            y_k = witness.B_k.reshape(-1) - base_whitened
            J_rows = vmap(single_tangent_jvp)(basis.T.contiguous())

        return J_rows.T.contiguous(), y_k

    def _compute_witness_boundary_grads(
        self, witnesses: Sequence[MizpahHFWitness]
    ) -> List[torch.Tensor]:
        grads: List[torch.Tensor] = []
        with _deterministic_probe_mode(self.model):
            for witness in witnesses:
                self.optimizer.zero_grad(set_to_none=False)
                c_k, _ = self.evaluate_witness(witness)
                c_k.backward()
                grads.append(
                    flatten_tensor_list([p.grad.detach().float() for p in self.lora_params])
                )
        self.optimizer.zero_grad(set_to_none=False)
        return grads

    def _post_step_jvp_project(
        self,
        theta_old_flat: torch.Tensor,
        g_task_flat: torch.Tensor,
        witnesses: Sequence[MizpahHFWitness],
    ) -> Tuple[bool, torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        device = theta_old_flat.device
        zero_alpha = torch.zeros((), dtype=torch.float32, device=device)

        with torch.no_grad(), _deterministic_probe_mode(self.model):
            prop_pairs = [self.evaluate_witness(w) for w in witnesses]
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
            theta_prop_flat = flatten_tensor_list([p.float() for p in p_prop_snapshot])
        anchor_flat = flatten_tensor_list([p.float() for p in self.stage_anchor])
        theta_base_flat = theta_old_flat
        c_post_list = c_prop_list
        q_post_list = q_prop_list

        for iter_idx in range(self.cfg.max_jvp_iters):
            boundary_grads = self._compute_witness_boundary_grads(witnesses)

            if iter_idx == 0:
                candidates: List[torch.Tensor] = [
                    theta_prop_flat - theta_base_flat,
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

                raw_base = unflatten_to_shapes(theta_base_flat, self.lora_shapes)
                base_tensors = tuple(
                    t.to(dtype=dt) for t, dt in zip(raw_base, self.lora_dtypes)
                )

                factors: List[LinearizedEllipsoidFactor] = []
                for witness in witnesses:
                    A_k, y_k = self._compute_witness_tangent_jacobian(
                        primals_tuple=base_tensors, basis=basis, witness=witness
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
                    p.copy_(t_new.to(dtype=p.dtype))

                with _deterministic_probe_mode(self.model):
                    post_pairs = [self.evaluate_witness(w) for w in witnesses]
                c_post_list = [c.detach() for c, _ in post_pairs]
                q_post_list = [q.detach() for _, q in post_pairs]

            if iter_idx + 1 < self.cfg.max_jvp_iters:
                if not self.cfg.jvp_zero_sync_mode:
                    if float(torch.stack(c_post_list).max().item()) <= self.cfg.jvp_trigger_tol:
                        break
                theta_base_flat = theta_proj_flat

        with torch.no_grad():
            final_flat = flatten_tensor_list([p.detach().float() for p in self.lora_params])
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

    def step_from_loss(
        self,
        task_loss: torch.Tensor,
        witnesses: Sequence[MizpahHFWitness],
    ) -> MizpahHFStepReport:
        """Runs a full constrained optimization step from any scalar SFT or GRPO loss."""
        self.step_count += 1
        device = self.lora_params[0].device
        zero_alpha = torch.zeros((), dtype=torch.float32, device=device)

        with torch.no_grad():
            theta_old_flat = flatten_tensor_list([p.detach().float() for p in self.lora_params])

        # Step 1: Task gradient (releases main forward graph immediately)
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
            return MizpahHFStepReport(task_loss.detach(), False, zero_alpha, [], [], [])

        g_task_list = [
            p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
            for p in self.lora_params
        ]
        g_task_flat = flatten_tensor_list([g.float() for g in g_task_list])

        # Step 2: Sequential O(1)-VRAM Rockafellar-Wets AL accumulation (deterministic dropout)
        g_const_list = [torch.zeros_like(p) for p in self.lora_params]
        with _deterministic_probe_mode(self.model):
            for witness in witnesses:
                self.optimizer.zero_grad(set_to_none=False)
                c_k, _ = self.evaluate_witness(witness)
                shifted = F.relu(witness.lam + witness.rho * c_k)
                loss_al_k = (0.5 / witness.rho) * (shifted.square() - witness.lam.square())
                loss_al_k.backward()
                step_grads = [
                    p.grad.detach() if p.grad is not None else torch.zeros_like(p)
                    for p in self.lora_params
                ]
                torch._foreach_add_(g_const_list, step_grads)

        # Step 3: Vectorized zero-sync Dual-Gradient Ratio Clipping + AdamW step
        with torch.no_grad():
            task_norm = torch.linalg.vector_norm(
                torch.stack(torch._foreach_norm([g.float() for g in g_task_list]))
            )
            const_norm = torch.linalg.vector_norm(
                torch.stack(torch._foreach_norm([g.float() for g in g_const_list]))
            )
            if self.cfg.use_ema_floor:
                self.floor_buf.mul_(self.cfg.ema_decay).add_(
                    task_norm * (1.0 - self.cfg.ema_decay)
                ).clamp_(min=self.cfg.min_grad_floor)
            ref_norm = torch.maximum(task_norm, self.floor_buf)
            clip_scale = torch.clamp(
                (self.cfg.gamma_ratio * ref_norm) / (const_norm + 1e-8), max=1.0
            )
            torch._foreach_mul_(g_const_list, clip_scale)
            torch._foreach_add_(g_task_list, g_const_list)
            for p, g in zip(self.lora_params, g_task_list):
                p.grad = g

        self.optimizer.step()

        # Step 3a: Decoupled stage-anchored trust region
        apply_anchored_trust_region(
            self.lora_params,
            self.stage_anchor,
            float(self.optimizer.param_groups[0]["lr"]),
            self.cfg.lambda_tr,
        )

        # Step 3b: Post-step MIZPAH-JVP projection (SDPBackend.MATH) + gated momentum proj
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

        # Step 4: c_post-driven Rockafellar-Wets multiplier updates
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

        return MizpahHFStepReport(
            loss_task=task_loss.detach(),
            did_jvp_project=did_project,
            mom_proj_alpha=mom_alpha,
            c_prop=c_prop_list,
            c_post=c_post_list,
            q_hat_post=q_post_list,
        )

    def step_sft(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        witnesses: Sequence[MizpahHFWitness],
    ) -> MizpahHFStepReport:
        """Standard HF CausalLM SFT step respecting all prior skill ellipsoids."""
        self.model.train()
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )
        return self.step_from_loss(out.loss, witnesses)

    def sample_rollouts(
        self,
        prompt_ids: torch.Tensor,
        gen_len: int,
        group_size: int,
        prompt_attention_mask: Optional[torch.Tensor] = None,
        eos_token_id: Optional[int] = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> HFGRPORolloutBatch:
        """Convenience wrapper for KV-cached group rollout sampling."""
        return sample_hf_group_rollouts(
            model=self.model,
            prompt_ids=prompt_ids,
            gen_len=gen_len,
            group_size=group_size,
            prompt_attention_mask=prompt_attention_mask,
            pad_token_id=self.pad_token_id,
            eos_token_id=eos_token_id,
            temperature=temperature,
            top_p=top_p,
        )

    def step_grpo(
        self,
        rollout: HFGRPORolloutBatch,
        rewards: torch.Tensor,
        witnesses: Sequence[MizpahHFWitness],
        grpo_epochs: Optional[int] = None,
    ) -> MizpahHFStepReport:
        """Multi-epoch reference-free Ellipsoid-GRPO update respecting all prior witnesses."""
        epochs = self.cfg.grpo_epochs if grpo_epochs is None else int(grpo_epochs)
        if epochs <= 0:
            raise ValueError(f"grpo_epochs must be > 0, got {epochs}.")

        any_jvp = False
        max_alpha = torch.zeros(
            (), dtype=torch.float32, device=self.lora_params[0].device
        )
        last_rep: Optional[MizpahHFStepReport] = None
        for _ in range(epochs):
            self.model.train()
            loss_grpo, _ = compute_hf_grpo_surrogate_loss(
                self.probe_module, rollout, rewards, self.cfg
            )
            last_rep = self.step_from_loss(loss_grpo, witnesses)
            any_jvp = any_jvp or last_rep.did_jvp_project
            max_alpha = torch.maximum(max_alpha, last_rep.mom_proj_alpha)

        assert last_rep is not None
        last_rep.did_jvp_project = any_jvp
        last_rep.mom_proj_alpha = max_alpha
        return last_rep


# ---------------------------------------------------------------------------
# 7. Offline CPU/GPU Smoke Test on LlamaForCausalLM + PEFT LoRA (SFT + GRPO)
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        pad_token_id=0,
    )
    base_model = LlamaForCausalLM(base_cfg).to(device)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg).to(device)

    cfg = MizpahHFConfig(
        lr=3e-3,
        weight_decay=0.0,
        grpo_epochs=2,
        lambda_tr=1e-3,
        enable_post_step_jvp=True,
        project_adamw_momentum=True,
        momentum_proj_tol=0.05,
        momentum_damping=0.5,
    )
    trainer = MizpahHFPeftTrainer(peft_model, cfg, pad_token_id=0)

    # Calibrate skill_0 on L=128, d_k=32, |V_k|=63 and audit <= 64 KB wire format
    tr_ids = torch.randint(3, 256, (64, 128), device=device)
    val_ids = torch.randint(3, 256, (32, 128), device=device)
    tr_pos = torch.full((64,), 127, dtype=torch.long, device=device)
    val_pos = torch.full((32,), 127, dtype=torch.long, device=device)
    val_targets = (val_ids[:, -1] % 8) + 16

    w0 = calibrate_hf_peft_witness(
        model=peft_model,
        train_ids=tr_ids,
        train_eval_pos=tr_pos,
        val_ids=val_ids,
        val_eval_pos=val_pos,
        val_targets=val_targets,
        task_id=0,
        task_name="hf_skill_0",
        pad_token_id=0,
        d_k=32,
        max_verbalizer=63,
        eps_k=0.005,
    )
    raw = w0.to_bytes(enforce_cap=True)
    w0 = MizpahHFWitness.from_bytes(raw, device=device, task_name=w0.task_name)
    print(
        f"[HF PeftModel Calibrated {w0.task_name}] wire_bytes={len(raw):,} B "
        f"({len(raw) / 1024:.2f} KB <= 64.00 KB) | val_maxvol={w0.maxvol_bound:.4f}"
    )

    # Stage 1: Constrained SFT steps
    trainer.snapshot_stage_anchor(reset_optimizer=True)
    sft_ids = torch.randint(3, 256, (8, 32), device=device)
    sft_mask = torch.ones_like(sft_ids)
    sft_labels = sft_ids.clone()
    for step_i in range(1, 4):
        rep = trainer.step_sft(sft_ids, sft_mask, sft_labels, [w0])
        tag = " [JVP-PROJ]" if rep.did_jvp_project else ""
        print(
            f"[HF SFT  {step_i:02d}{tag}] loss={rep.loss_task.item():.4f} | "
            f"c_prop={float(rep.c_prop[0].item()):+.3e} -> c_post={float(rep.c_post[0].item()):+.3e}"
        )

    # Stage 2: Reference-free Ellipsoid-GRPO sharing the exact same witness w0
    trainer.snapshot_stage_anchor(reset_optimizer=True)
    rl_prompts = torch.randint(3, 256, (4, 16), device=device)
    for step_i in range(1, 5):
        rollout = trainer.sample_rollouts(rl_prompts, gen_len=6, group_size=4)
        in_band = ((rollout.completion_ids >= 160) & (rollout.completion_ids < 176)).float()
        rewards = in_band.mean(dim=-1).view(4, 4)
        if step_i == 3:
            rewards.fill_(0.5)  # Tied-reward zero-advantage check

        rep = trainer.step_grpo(rollout, rewards, [w0])
        tag = " [JVP-PROJ]" if rep.did_jvp_project else ""
        if step_i == 3:
            tag += " [ZERO-ADV]"
        print(
            f"[HF GRPO {step_i:02d}{tag}] r={rewards.mean().item():.3f} | "
            f"loss={rep.loss_task.item():+.4f} | mom_a={float(rep.mom_proj_alpha.item()):.2e} | "
            f"c_prop={float(rep.c_prop[0].item()):+.3e} -> c_post={float(rep.c_post[0].item()):+.3e}"
        )