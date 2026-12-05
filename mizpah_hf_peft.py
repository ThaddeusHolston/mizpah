"""
mizpah_hf_peft.py — Production HuggingFace PeftModel Wrapper for MIZPAH-NL-LORA / Ellipsoid-GRPO (v1.2).

Features:
1. Pre-lm_head hidden-state slicing with causal post-eval_pos probe trimming and
   |V_k|-column index_fill open-vocabulary P_perp logit compression.
2. Native fused-SDPA Reverse-Mode Newton-Dykstra projector (default v1.2):
   exact float64 active-set QP solver for m <= 2 active witnesses (scaled KKT
   convergence checks for m > 2), 2% interior margin, forward-only curvature &
   radial diagnostics with iterate/witness attribution, 6-step no_grad bisection
   safeguard, and explicit finiteness/rollback handling with optimizer-state scrub.
3. Legacy tangent-subspace vmap(jvp) projector (projection_mode="tangent_jvp")
   retained with documented tail_ids.index_select under SDPBackend.MATH for A/B
   comparison, plus tangent-basis candidate count and numerical-rank logging.
4. Reference-free Ellipsoid-GRPO (beta_KL = 0) with exact zero-advantage masking
   on tied groups (r_max == r_min), deterministic dropout-disabled scoring matching
   rollout mode while keeping autograd enabled, matched top_p truncation/renormalization,
   and optional token-level Shannon entropy bonus (-beta_ent * H(pi_theta)).
5. Exact zero-approximation Step-2 AL fast-path, strict <= 64.0 KB/task MZP3 wire
   serialization, and decoupled stage-anchored trust region (weight_decay=0.0).
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import struct
import time
from typing import Any, Deque, Dict, Iterator, List, Optional, Sequence, Tuple, Union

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

    def forward_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        eval_pos: torch.Tensor,
    ) -> torch.Tensor:
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        h = out.last_hidden_state
        pos_idx = eval_pos.long().view(-1, 1, 1).expand(-1, 1, h.size(-1))
        return h.gather(dim=1, index=pos_idx).squeeze(1)

    def forward_features_and_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        eval_pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_target = self.forward_features(input_ids, attention_mask, eval_pos)
        logits = self.lm_head(h_target)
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
    """Disables nn.Dropout layers (including PEFT lora_dropout) while preserving autograd."""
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
    """Maps (B, V) logits -> row mean-centered (B, |V_k| + 1) in float32 via |V_k| index_fill."""
    logits_f32 = full_logits.float()
    v_idx = verbalizer_ids.to(device=logits_f32.device, dtype=torch.long)
    z_active = logits_f32.index_select(-1, v_idx)
    if v_idx.numel() < logits_f32.size(-1):
        masked_tail = logits_f32.index_fill(-1, v_idx, float("-inf"))
        z_tail = torch.logsumexp(masked_tail, dim=-1, keepdim=True)
    else:
        if tail_ids is None:
            tail_ids = get_tail_indices(logits_f32.size(-1), v_idx)
        else:
            tail_ids = tail_ids.to(device=logits_f32.device, dtype=torch.long)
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
    _max_probe_len: Optional[int] = field(default=None, repr=False, compare=False)
    _probe_ids_long: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _probe_pos_long: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)
    _probe_mask_cache: Optional[Tuple[Optional[int], torch.Tensor]] = field(
        default=None, repr=False, compare=False
    )

    def tail_ids(self, device: torch.device) -> torch.Tensor:
        if self._tail_ids is None or self._tail_ids.device != device:
            self._tail_ids = get_tail_indices(
                self.vocab_size, self.verbalizer_ids.to(device=device)
            )
        return self._tail_ids

    def prepared_probes(
        self, pad_token_id: Optional[int]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns cached causal-trimmed (probe_ids_long, probe_mask, probe_pos_long)."""
        if self._max_probe_len is None:
            self._max_probe_len = min(
                int(self.probe_token_ids.size(1)),
                int(self.probe_eval_pos.max().item()) + 1,
            )
        if (
            self._probe_ids_long is None
            or self._probe_ids_long.device != self.probe_token_ids.device
        ):
            self._probe_ids_long = (
                self.probe_token_ids[:, : self._max_probe_len].long().contiguous()
            )
            self._probe_pos_long = self.probe_eval_pos.long().contiguous()
            self._probe_mask_cache = None

        if (
            self._probe_mask_cache is None
            or self._probe_mask_cache[0] != pad_token_id
            or self._probe_mask_cache[1].device != self._probe_ids_long.device
        ):
            mask = _make_attention_mask(self._probe_ids_long, pad_token_id)
            self._probe_mask_cache = (pad_token_id, mask)

        return self._probe_ids_long, self._probe_mask_cache[1], self._probe_pos_long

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
        self._probe_ids_long = None
        self._probe_pos_long = None
        self._probe_mask_cache = None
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
    trim_probes: bool = True,
) -> MizpahHFWitness:
    """Calibrates a <= 64 KB/task witness via batched pre-lm_head hidden-state slicing."""
    backbone, lm_head, vocab_size = resolve_hf_backbone_and_head(model)
    probe_mod = _PreHeadProbeModule(backbone, lm_head)
    device = next(model.parameters()).device

    def _collect(
        ids_all: torch.Tensor, pos_all: torch.Tensor, need_logits: bool
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        feats_list: List[torch.Tensor] = []
        logits_list: List[torch.Tensor] = []
        for s in range(0, ids_all.size(0), batch_size):
            b_ids = ids_all[s : s + batch_size].to(device=device, dtype=torch.long)
            b_pos = pos_all[s : s + batch_size].to(device=device, dtype=torch.long)
            b_max_len = min(int(b_ids.size(1)), int(b_pos.max().item()) + 1)
            b_ids_trim = b_ids[:, :b_max_len]
            b_mask = _make_attention_mask(b_ids_trim, pad_token_id)
            if need_logits:
                h_t, l_t = probe_mod.forward_features_and_logits(b_ids_trim, b_mask, b_pos)
                feats_list.append(h_t.float())
                logits_list.append(l_t.float())
            else:
                h_t = probe_mod.forward_features(b_ids_trim, b_mask, b_pos)
                feats_list.append(h_t.float())
        feats = torch.cat(feats_list, dim=0)
        logits = torch.cat(logits_list, dim=0) if need_logits else None
        return feats, logits

    with _deterministic_probe_mode(model):
        H_tr, _ = _collect(train_ids, train_eval_pos, need_logits=False)
        H_val, val_logits = _collect(val_ids, val_eval_pos, need_logits=True)
        assert val_logits is not None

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

        local_y = torch.searchsorted(verbalizer_ids.long(), val_targets_dev)
        z_tilde_val = compress_open_vocab_logits(val_logits, verbalizer_ids).double()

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
        probe_pos = train_eval_pos[Z_cpu].to(device=device, dtype=torch.int16).contiguous()
        raw_probe_ids = train_ids[Z_cpu]
        if trim_probes:
            max_p = min(int(raw_probe_ids.size(1)), int(probe_pos.max().item()) + 1)
            raw_probe_ids = raw_probe_ids[:, :max_p]
        probe_ids = raw_probe_ids.to(device=device, dtype=torch.int32).contiguous()
        probe_mask = _make_attention_mask(probe_ids.long(), pad_token_id)
        _, anchor_full_logits = probe_mod.forward_features_and_logits(
            probe_ids.long(), probe_mask, probe_pos.long()
        )
        Y_anchor = compress_open_vocab_logits(anchor_full_logits, verbalizer_ids).double()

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
    )
    _ = witness.to_bytes(enforce_cap=True, max_bytes=ISO_MEMORY_CAP_BYTES)
    return witness


# ---------------------------------------------------------------------------
# 4. Exact/Convergent Half-Space QP Solver & Legacy Tangent-JVP Solver
# ---------------------------------------------------------------------------


def _kkt_from_numpy(M: np.ndarray, b: np.ndarray, a: np.ndarray) -> Dict[str, Any]:
    if b.size == 0:
        return {
            "primal_feas_res": 0.0,
            "dual_nonneg_res": 0.0,
            "comp_res": 0.0,
            "qp_converged": True,
        }
    if not (np.all(np.isfinite(M)) and np.all(np.isfinite(b)) and np.all(np.isfinite(a))):
        return {
            "primal_feas_res": float("inf"),
            "dual_nonneg_res": float("inf"),
            "comp_res": float("inf"),
            "qp_converged": False,
        }
    v = M @ a - b
    p_feas = float(np.max(np.maximum(0.0, -v)))
    d_neg = float(np.max(np.maximum(0.0, -a)))
    comp = float(np.max(np.abs(a * v)))
    scale_b = max(1.0, float(np.max(np.abs(b))))
    scale_a = max(1.0, float(np.max(np.abs(a))))
    converged = bool(
        (p_feas <= 1e-6 * scale_b)
        and (d_neg <= 1e-12)
        and (comp <= 1e-5 * scale_b * scale_a)
    )
    return {
        "primal_feas_res": p_feas,
        "dual_nonneg_res": d_neg,
        "comp_res": comp,
        "qp_converged": converged,
    }


@torch.no_grad()
def compute_halfspace_qp_kkt(
    gram: torch.Tensor,
    rhs: torch.Tensor,
    alpha: torch.Tensor,
) -> Dict[str, Any]:
    """Evaluates exact float64 KKT residuals & scaled convergence status for the half-space QP."""
    M = gram.detach().to(device="cpu", dtype=torch.float64).numpy()
    b = rhs.detach().to(device="cpu", dtype=torch.float64).numpy()
    a = alpha.detach().to(device="cpu", dtype=torch.float64).numpy()
    return _kkt_from_numpy(M, b, a)


@torch.no_grad()
def solve_halfspace_qp(
    gram: torch.Tensor,
    rhs: torch.Tensor,
    num_sweeps: int = 512,
    tol: float = 1e-12,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Solves the dual half-space projection QP:
        min_theta 0.5 ||theta - theta_prop||^2  s.t.  <g_k, theta - theta_prop> <= -b_k
    where theta = theta_prop - sum_k alpha_k g_k, alpha_k >= 0, M = G G^T.

    For m <= 2 active witnesses, enumerates all <= 4 active sets directly in float64
    (handling ill-conditioned nearly-opposite feasible half-spaces exactly and flagging
    truly inconsistent/singular systems). For m > 2, runs float64 Hildreth/Boyle-Dykstra
    sweeps and verifies scaled KKT tolerances.
    """
    m = int(rhs.numel())
    if m == 0:
        empty = torch.zeros(0, dtype=torch.float64, device=gram.device)
        return empty, {
            "primal_feas_res": 0.0,
            "dual_nonneg_res": 0.0,
            "comp_res": 0.0,
            "qp_converged": True,
            "qp_status": "empty",
        }

    M = gram.detach().to(device="cpu", dtype=torch.float64).numpy()
    b = rhs.detach().to(device="cpu", dtype=torch.float64).numpy()
    if not (np.all(np.isfinite(M)) and np.all(np.isfinite(b))):
        zeros = torch.zeros(m, dtype=torch.float64, device=gram.device)
        return zeros, {
            "primal_feas_res": float("inf"),
            "dual_nonneg_res": float("inf"),
            "comp_res": float("inf"),
            "qp_converged": False,
            "qp_status": "nonfinite_input",
        }

    if m <= 2:
        candidates: List[np.ndarray] = [np.zeros(m, dtype=np.float64)]
        for i in range(m):
            if M[i, i] > 1e-20:
                a = np.zeros(m, dtype=np.float64)
                a[i] = b[i] / M[i, i]
                candidates.append(a)
        if m == 2:
            det = float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
            scale_m = max(float(M[0, 0] * M[1, 1]), 1.0)
            if det > 1e-18 * scale_m:
                a2 = np.array(
                    [
                        (M[1, 1] * b[0] - M[0, 1] * b[1]) / det,
                        (M[0, 0] * b[1] - M[1, 0] * b[0]) / det,
                    ],
                    dtype=np.float64,
                )
                candidates.append(a2)

        best_a: Optional[np.ndarray] = None
        best_kkt: Optional[Dict[str, Any]] = None
        best_obj = float("inf")
        for cand in candidates:
            if not np.all(np.isfinite(cand)):
                continue
            if float(np.min(cand)) < -1e-10:
                continue
            a_clean = np.maximum(cand, 0.0)
            kkt = _kkt_from_numpy(M, b, a_clean)
            if kkt["qp_converged"]:
                obj = float(a_clean @ (M @ a_clean))
                if obj < best_obj:
                    best_obj = obj
                    best_a = a_clean
                    best_kkt = kkt

        if best_a is not None and best_kkt is not None:
            best_kkt["qp_status"] = "exact_active_set"
            return torch.from_numpy(best_a).to(device=gram.device, dtype=torch.float64), best_kkt

        zeros = np.zeros(m, dtype=np.float64)
        kkt_fail = _kkt_from_numpy(M, b, zeros)
        kkt_fail["qp_converged"] = False
        kkt_fail["qp_status"] = "infeasible_or_singular"
        return torch.from_numpy(zeros).to(device=gram.device, dtype=torch.float64), kkt_fail

    # General m > 2: float64 Hildreth / Boyle-Dykstra dual sweeps with KKT verification
    alpha = np.zeros(m, dtype=np.float64)
    diag = np.diag(M)
    max_diag = float(np.max(diag)) if m > 0 else 1.0
    reg = 1e-14 * max(max_diag, 1.0)
    diag_safe = diag + reg

    for _ in range(num_sweeps):
        max_change = 0.0
        for k in range(m):
            if diag[k] <= 1e-20:
                continue
            res_k = float(b[k] - np.dot(M[k], alpha))
            a_old = alpha[k]
            a_new = max(0.0, a_old + res_k / diag_safe[k])
            diff = abs(a_new - a_old)
            if diff > max_change:
                max_change = diff
            alpha[k] = a_new
        if max_change <= tol:
            break

    kkt = _kkt_from_numpy(M, b, alpha)
    kkt["qp_status"] = "dykstra_converged" if kkt["qp_converged"] else "dykstra_not_converged"
    return torch.from_numpy(alpha).to(device=gram.device, dtype=torch.float64), kkt


@torch.no_grad()
def project_halfspaces_dykstra(
    gram: torch.Tensor,
    rhs: torch.Tensor,
    num_sweeps: int = 512,
    tol: float = 1e-12,
) -> torch.Tensor:
    """Backward-compatible wrapper returning only the dual vector alpha."""
    alpha, _ = solve_halfspace_qp(gram, rhs, num_sweeps=num_sweeps, tol=tol)
    return alpha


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
def _tangent_candidate_rank(candidates: Sequence[torch.Tensor], max_rank: int) -> Tuple[int, int]:
    selected = list(candidates)[:max_rank]
    mat = torch.stack(selected, dim=1).double()
    norms = torch.linalg.vector_norm(mat, dim=0, keepdim=True)
    nonzero = (norms.squeeze(0) > 1e-12)
    if not bool(nonzero.any().item()):
        return len(selected), 0
    normed = mat[:, nonzero] / norms[:, nonzero]
    s_vals = torch.linalg.svdvals(normed)
    rank = int((s_vals > 1e-7 * s_vals[0]).sum().item()) if s_vals.numel() > 0 else 0
    return len(selected), rank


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

    seq_ids: torch.Tensor                              # (B * G, prompt_len + gen_len) int64
    attention_mask: torch.Tensor                       # (B * G, prompt_len + gen_len) int64
    old_token_logps: torch.Tensor                      # (B * G, gen_len) float32
    completion_mask: torch.Tensor                      # (B * G, gen_len) float32
    prompt_len: int
    group_size: int
    temperature: float = 1.0
    top_p: float = 1.0
    token_entropies: Optional[torch.Tensor] = None     # (B * G, gen_len) float32

    @property
    def completion_ids(self) -> torch.Tensor:
        return self.seq_ids[:, self.prompt_len :]


def _compute_policy_log_probs(
    logits: torch.Tensor, temperature: float, top_p: float = 1.0
) -> torch.Tensor:
    """Shared temperature + optional top_p truncation/renormalization for sampling & scoring."""
    scaled = logits.float() / float(temperature)
    if float(top_p) >= 1.0:
        return F.log_softmax(scaled, dim=-1)
    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    remove = cum_probs > float(top_p)
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    orig_remove = torch.zeros_like(remove).scatter(-1, sorted_idx, remove)
    filtered_logits = scaled.masked_fill(orig_remove, float("-inf"))
    return F.log_softmax(filtered_logits, dim=-1)


def _safe_token_entropy(log_probs: torch.Tensor) -> torch.Tensor:
    """NaN-safe Shannon entropy H(pi) = -sum_v p_v log p_v (safe when top_p < 1 masks to -inf)."""
    safe_lp = torch.where(torch.isfinite(log_probs), log_probs, torch.zeros_like(log_probs))
    return -(log_probs.exp() * safe_lp).sum(dim=-1)


def _left_pad_prompts(
    prompt_ids: torch.Tensor,
    prompt_attention_mask: torch.Tensor,
    pad_token_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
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
    """Samples `group_size` completions per prompt via KV-cached decoding (dropout disabled)."""
    if gen_len <= 0:
        raise ValueError(f"gen_len must be > 0, got {gen_len}.")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0.0, got {temperature}.")

    backbone, lm_head, _ = resolve_hf_backbone_and_head(model)
    device = next(model.parameters()).device
    pad_id = 0 if pad_token_id is None else int(pad_token_id)

    p_ids = prompt_ids.to(device=device, dtype=torch.long)
    p_mask = (
        _make_attention_mask(p_ids, pad_token_id)
        if prompt_attention_mask is None
        else prompt_attention_mask.to(device=device, dtype=torch.long)
    )
    p_ids, p_mask = _left_pad_prompts(p_ids, p_mask, pad_id)
    prompt_len = int(p_ids.size(1))

    seq = p_ids.repeat_interleave(group_size, dim=0)
    attn_mask = p_mask.repeat_interleave(group_size, dim=0)
    total_rows = int(seq.size(0))

    finished = torch.zeros(total_rows, dtype=torch.bool, device=device)
    gen_logps: List[torch.Tensor] = []
    gen_masks: List[torch.Tensor] = []
    gen_ents: List[torch.Tensor] = []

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
            log_probs = _compute_policy_log_probs(
                last_logits, temperature=temperature, top_p=top_p
            )
            probs = log_probs.exp()
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            next_tok = torch.multinomial(probs, num_samples=1)

            active = ~finished
            step_mask = active.float()
            tok_lp = torch.where(
                active,
                log_probs.gather(-1, next_tok).squeeze(-1),
                torch.zeros(total_rows, dtype=torch.float32, device=device),
            )
            tok_ent = torch.where(
                active,
                _safe_token_entropy(log_probs),
                torch.zeros(total_rows, dtype=torch.float32, device=device),
            )

            if eos_token_id is not None:
                next_tok = torch.where(
                    active.unsqueeze(-1), next_tok, torch.full_like(next_tok, pad_id)
                )

            gen_logps.append(tok_lp)
            gen_masks.append(step_mask)
            gen_ents.append(tok_ent)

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
        top_p=float(top_p),
        token_entropies=torch.stack(gen_ents, dim=1),
    )


def compute_hf_grpo_surrogate_loss(
    probe_module: _PreHeadProbeModule,
    rollout: HFGRPORolloutBatch,
    rewards: torch.Tensor,
    cfg: "MizpahHFConfig",
    return_entropy: bool = False,
) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, float]]:
    """
    Reference-free clipped GRPO loss (beta_KL = 0):
      - Explicitly zeros advantages for tied groups (r_max == r_min) to prevent
        float32 centering noise from leaking nonzero policy gradients.
      - Disables dropout during the gradient-bearing surrogate forward so rollout
        and scoring log-probabilities match under identical weights.
      - Applies the exact same temperature and top_p truncation/renormalization.
      - When cfg.beta_ent > 0, subtracts beta_ent * mean_seq_entropy (NaN-safe
        even under top_p < 1); when cfg.beta_ent == 0, the autograd graph is
        bit-identical to v1.2 (69a2a7c).
    """
    if cfg.beta_ent < 0.0:
        raise ValueError(f"beta_ent must be >= 0.0, got {cfg.beta_ent}.")

    device = next(probe_module.parameters()).device
    r_2d = rewards.to(device=device, dtype=torch.float32).reshape(-1, rollout.group_size)
    has_contrast = r_2d.max(dim=1, keepdim=True).values > r_2d.min(dim=1, keepdim=True).values
    mean_r = r_2d.mean(dim=1, keepdim=True)
    std_r = r_2d.std(dim=1, unbiased=False, keepdim=True)
    raw_adv = (r_2d - mean_r) / (std_r + cfg.adv_eps)
    advantages = torch.where(has_contrast, raw_adv, torch.zeros_like(raw_adv)).reshape(-1, 1)

    in_ids = rollout.seq_ids[:, :-1].to(device=device, dtype=torch.long)
    in_mask = rollout.attention_mask[:, :-1].to(device=device, dtype=torch.long)
    in_pos_ids = (in_mask.cumsum(dim=-1) - 1).clamp_min(0)

    with _deterministic_probe_mode(probe_module):
        out = probe_module.backbone(
            input_ids=in_ids,
            attention_mask=in_mask,
            position_ids=in_pos_ids,
            use_cache=False,
            return_dict=True,
        )
        h_comp = out.last_hidden_state[:, rollout.prompt_len - 1 :, :]
        comp_logits = probe_module.lm_head(h_comp).float()

    log_probs = _compute_policy_log_probs(
        comp_logits, temperature=rollout.temperature, top_p=rollout.top_p
    )
    targets = rollout.completion_ids.to(device=device, dtype=torch.long)
    curr_token_logps = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    old_logps = rollout.old_token_logps.to(device=device, dtype=torch.float32)
    comp_mask = rollout.completion_mask.to(device=device, dtype=torch.float32)
    active_bool = comp_mask > 0.0

    safe_curr_logps = torch.where(active_bool, curr_token_logps, old_logps)
    log_ratio = torch.where(active_bool, safe_curr_logps - old_logps, torch.zeros_like(old_logps))
    ratio = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0))

    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advantages
    masked_obj = torch.minimum(surr1, surr2) * comp_mask

    seq_lens = comp_mask.sum(dim=-1).clamp_min(1.0)
    loss_grpo = -(masked_obj.sum(dim=-1) / seq_lens).mean()

    mean_ent_val = 0.0
    if cfg.beta_ent > 0.0:
        tok_ent = _safe_token_entropy(log_probs)
        mean_ent = ((tok_ent * comp_mask).sum(dim=-1) / seq_lens).mean()
        loss_grpo = loss_grpo - float(cfg.beta_ent) * mean_ent
        mean_ent_val = float(mean_ent.detach().item())
    elif return_entropy:
        with torch.no_grad():
            tok_ent = _safe_token_entropy(log_probs)
            mean_ent_val = float((((tok_ent * comp_mask).sum(dim=-1) / seq_lens).mean()).item())

    if return_entropy:
        return loss_grpo, advantages.detach(), mean_ent_val
    return loss_grpo, advantages.detach()


# ---------------------------------------------------------------------------
# 6. Production HuggingFace PeftModel Trainer (SFT & Reference-Free GRPO)
# ---------------------------------------------------------------------------


@dataclass
class MizpahHFConfig:
    lr: float = 2e-4
    weight_decay: float = 0.0
    clip_eps: float = 0.2
    grpo_epochs: int = 2
    adv_eps: float = 1e-6
    beta_ent: float = 0.0
    gamma_ratio: float = 1.0
    grad_floor: float = 0.5
    min_grad_floor: float = 1e-2
    use_ema_floor: bool = True
    ema_decay: float = 0.95
    lambda_tr: float = 1e-3
    al_dual_update_every: int = 4
    al_rho_growth: float = 1.05
    al_rho_max: float = 500.0
    al_skip_inactive_backward: bool = True
    enable_post_step_jvp: bool = True
    projection_mode: str = "newton_dykstra"  # "newton_dykstra" (v1.2) or "tangent_jvp" (v1.1)
    proj_interior_margin: float = 0.02
    proj_near_active_frac: float = 0.05
    proj_backtrack_steps: int = 6
    sync_proj_timing: bool = False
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
    inner_proj_count: int = 0
    active_witness_backwards: int = 0
    proj_wall_sec: float = 0.0
    feasible_verified: bool = True
    proj_status: str = "feasible_skip"
    mean_token_entropy: Optional[float] = None


class MizpahHFPeftTrainer:
    """Continual SFT & Ellipsoid-GRPO trainer for HuggingFace PeftModel CausalLMs."""

    def __init__(
        self,
        model: nn.Module,
        cfg: MizpahHFConfig,
        pad_token_id: Optional[int] = None,
    ) -> None:
        if cfg.projection_mode not in ("newton_dykstra", "tangent_jvp"):
            raise ValueError(
                f"Unknown projection_mode={cfg.projection_mode!r}. "
                "Expected 'newton_dykstra' or 'tangent_jvp'."
            )
        if cfg.beta_ent < 0.0:
            raise ValueError(f"beta_ent must be >= 0.0, got {cfg.beta_ent}.")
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
        self._last_post_theta_flat: Optional[torch.Tensor] = None
        self._last_c_post_by_witness: Dict[int, torch.Tensor] = {}
        self.last_proj_diag: Dict[str, Any] = {}

    def snapshot_stage_anchor(self, reset_optimizer: bool = True) -> None:
        for anc, p in zip(self.stage_anchor, self.lora_params):
            anc.copy_(p.detach())
        self.step_history.clear()
        self._last_post_theta_flat = None
        self._last_c_post_by_witness.clear()
        self.last_proj_diag = {}
        if reset_optimizer:
            self.optimizer.state.clear()
            self.floor_buf.fill_(self.cfg.grad_floor)

    @torch.no_grad()
    def _load_flat_lora(self, flat_vec: torch.Tensor) -> None:
        for p, t_new in zip(self.lora_params, unflatten_to_shapes(flat_vec, self.lora_shapes)):
            p.copy_(t_new.to(dtype=p.dtype))

    @torch.no_grad()
    def _scrub_nonfinite_optimizer_state(self) -> int:
        """Deletes any AdamW state entry containing NaN/Inf so future steps stay finite."""
        scrubbed = 0
        for p in self.lora_params:
            st = self.optimizer.state.get(p)
            if not st:
                continue
            bad = any(
                torch.is_tensor(val) and not bool(torch.isfinite(val).all().item())
                for val in st.values()
            )
            if bad:
                del self.optimizer.state[p]
                scrubbed += 1
        return scrubbed

    def evaluate_witness_with_residual(
        self, witness: MizpahHFWitness
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probe_ids, probe_mask, probe_pos = witness.prepared_probes(self.pad_token_id)
        full_logits = self.probe_module(probe_ids, probe_mask, probe_pos)
        z_tilde = compress_open_vocab_logits(full_logits, witness.verbalizer_ids)
        r_k = (witness.W_k @ z_tilde) - witness.B_k
        fro_sq = r_k.square().sum()
        c_k = torch.sqrt(fro_sq + 1e-12) - witness.R_k
        q_hat_k = 0.5 * BETA_CE * fro_sq - witness.center_energy
        return c_k, q_hat_k, r_k

    def evaluate_witness(
        self, witness: MizpahHFWitness
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c_k, q_hat_k, _ = self.evaluate_witness_with_residual(witness)
        return c_k, q_hat_k

    @torch.no_grad()
    def _eval_all_witnesses_nograd(
        self, witnesses: Sequence[MizpahHFWitness]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        with _deterministic_probe_mode(self.model):
            triples = [self.evaluate_witness_with_residual(w) for w in witnesses]
        return (
            [c.detach() for c, _, _ in triples],
            [q.detach() for _, q, _ in triples],
            [r.detach() for _, _, r in triples],
        )

    @torch.no_grad()
    def _compute_witness_tangent_jacobian(
        self,
        primals_tuple: Tuple[torch.Tensor, ...],
        basis: torch.Tensor,
        witness: MizpahHFWitness,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Legacy v1.1: vmap(jvp) using complement tail_ids.index_select under SDPBackend.MATH."""
        device = basis.device
        tail_ids = witness.tail_ids(device)
        v_idx = witness.verbalizer_ids.to(device=device, dtype=torch.long)
        probe_ids, probe_mask, probe_pos = witness.prepared_probes(self.pad_token_id)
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
                    flatten_tensor_list([
                        p.grad.detach().float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)
                        for p in self.lora_params
                    ])
                )
        self.optimizer.zero_grad(set_to_none=False)
        return grads

    @staticmethod
    def _preserved_step_fraction(
        theta_old: torch.Tensor, theta_prop: torch.Tensor, theta_post: torch.Tensor
    ) -> Tuple[float, float]:
        d_prop = (theta_prop - theta_old).double()
        d_post = (theta_post - theta_old).double()
        denom = float((d_prop * d_prop).sum().item())
        frac = float((d_post * d_prop).sum().item()) / denom if denom > 1e-24 else 1.0
        shift = float(torch.linalg.vector_norm((theta_post - theta_prop).double()).item())
        return frac, shift

    @staticmethod
    def _all_finite_list(tensors: Sequence[torch.Tensor]) -> bool:
        return all(bool(torch.isfinite(t).all().item()) for t in tensors)

    def _post_step_newton_dykstra_project(
        self,
        theta_old_flat: torch.Tensor,
        witnesses: Sequence[MizpahHFWitness],
        c_prop_list: List[torch.Tensor],
        q_prop_list: List[torch.Tensor],
        max_c_prop_t: torch.Tensor,
    ) -> Tuple[bool, torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        device = theta_old_flat.device
        zero_alpha = torch.zeros((), dtype=torch.float32, device=device)

        with torch.no_grad():
            p_prop_snapshot = [p.detach().clone() for p in self.lora_params]
            theta_prop_flat = flatten_tensor_list([p.float() for p in p_prop_snapshot])

        theta_curr_flat = theta_prop_flat
        c_curr_list = c_prop_list

        best_theta_flat = theta_prop_flat
        best_c_list = c_prop_list
        best_q_list = q_prop_list
        best_max_c = float(max_c_prop_t.item())
        best_source = "prop"

        active_cuts: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        dykstra_sweeps = max(512, self.cfg.dykstra_sweeps * 16)
        sqp_iters_run = 0
        active_backwards = 0
        diag_iter = 0
        diag_witness_indices: List[int] = []
        last_perp_energy = 0.0
        last_radial_lin_err = 0.0
        last_kkt: Dict[str, Any] = {
            "primal_feas_res": 0.0,
            "dual_nonneg_res": 0.0,
            "comp_res": 0.0,
            "qp_converged": True,
            "qp_status": "not_run",
        }
        last_stationarity_res = 0.0

        for iter_idx in range(1, self.cfg.max_jvp_iters + 1):
            sqp_iters_run = iter_idx
            selected_idx = [
                k
                for k, (w, c_val) in enumerate(zip(witnesses, c_curr_list))
                if float(c_val.item()) > -self.cfg.proj_near_active_frac * float(w.R_k.item())
            ]
            if not selected_idx:
                selected_idx = [int(torch.stack(c_curr_list).argmax().item())]

            r_curr_map: Dict[int, torch.Tensor] = {}
            g_curr_map: Dict[int, torch.Tensor] = {}
            grad_nonfinite = False

            with _deterministic_probe_mode(self.model):
                for k in selected_idx:
                    w = witnesses[k]
                    self.optimizer.zero_grad(set_to_none=False)
                    c_k, _, r_k = self.evaluate_witness_with_residual(w)
                    c_k.backward()
                    active_backwards += 1
                    g_k = flatten_tensor_list([
                        p.grad.detach().float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)
                        for p in self.lora_params
                    ])
                    if not (bool(torch.isfinite(g_k).all().item()) and bool(torch.isfinite(c_k).item())):
                        grad_nonfinite = True
                        break
                    r_curr_map[k] = r_k.detach().double()
                    g_curr_map[k] = g_k.detach().double()
                    c_scalar = float(c_k.detach().item())
                    eta_k = (
                        self.cfg.proj_interior_margin * float(w.R_k.item())
                        if c_scalar > 0.0
                        else 0.0
                    )
                    b_k = (
                        c_k.detach().double()
                        + eta_k
                        + torch.dot(g_k.double(), (theta_prop_flat - theta_curr_flat).double())
                    )
                    active_cuts[k] = (g_k, b_k)
            self.optimizer.zero_grad(set_to_none=False)

            diag_iter = iter_idx
            diag_witness_indices = sorted(active_cuts.keys())
            if grad_nonfinite:
                last_kkt = {
                    "primal_feas_res": float("inf"),
                    "dual_nonneg_res": float("inf"),
                    "comp_res": float("inf"),
                    "qp_converged": False,
                    "qp_status": "nonfinite_witness_grad",
                }
                break

            with torch.no_grad():
                cut_list = [active_cuts[k] for k in diag_witness_indices]
                G = torch.stack([g for g, _ in cut_list], dim=0)
                rhs = torch.stack([b for _, b in cut_list], dim=0)
                gram = G.double() @ G.double().T
                alpha, last_kkt = solve_halfspace_qp(gram, rhs, num_sweeps=dykstra_sweeps)

                if not last_kkt["qp_converged"]:
                    break

                delta64 = alpha @ G.double()
                theta_cand_flat = (theta_prop_flat.double() - delta64).to(theta_prop_flat.dtype)
                last_stationarity_res = float(
                    torch.linalg.vector_norm(
                        (theta_cand_flat.double() - theta_prop_flat.double()) + delta64
                    ).item()
                )

                if not bool(torch.isfinite(theta_cand_flat).all().item()):
                    last_kkt["qp_converged"] = False
                    last_kkt["qp_status"] = "nonfinite_qp_step"
                    break

                self._load_flat_lora(theta_cand_flat)
                cand_c_list, cand_q_list, cand_r_list = self._eval_all_witnesses_nograd(witnesses)
                if not self._all_finite_list(cand_c_list):
                    break
                cand_max_c = float(torch.stack(cand_c_list).max().item())

                d_lin = (theta_cand_flat - theta_curr_flat).double()
                iter_perp = 0.0
                iter_rad = 0.0
                for k in selected_idx:
                    r0 = r_curr_map[k]
                    r0_norm = torch.sqrt((r0 * r0).sum() + 1e-12)
                    r_hat = r0 / r0_norm
                    h = cand_r_list[k].double() - r0
                    s = (r_hat * h).sum()
                    h_perp = h - s * r_hat
                    iter_perp = max(iter_perp, float((h_perp * h_perp).sum().item()))
                    rad_err = abs(float((s - torch.dot(g_curr_map[k], d_lin)).item()))
                    iter_rad = max(iter_rad, rad_err)
                last_perp_energy = iter_perp
                last_radial_lin_err = iter_rad

                if cand_max_c < best_max_c:
                    best_theta_flat = theta_cand_flat
                    best_c_list = cand_c_list
                    best_q_list = cand_q_list
                    best_max_c = cand_max_c
                    best_source = f"sqp_iter_{iter_idx}"

                if cand_max_c <= self.cfg.jvp_trigger_tol:
                    break

                theta_curr_flat = theta_cand_flat
                c_curr_list = cand_c_list

        pre_bisect_max_c = best_max_c
        used_bisection = False
        bisect_frac = 1.0
        deployed_source = best_source
        proj_status = "sqp_feasible" if best_max_c <= self.cfg.jvp_trigger_tol else "infeasible_failure"

        with torch.no_grad():
            self._load_flat_lora(best_theta_flat)
            c_post_list = best_c_list
            q_post_list = best_q_list

            if best_max_c > self.cfg.jvp_trigger_tol and self.cfg.proj_backtrack_steps > 0:
                used_bisection = True
                lo = 0.0
                hi = 1.0
                direction = best_theta_flat - theta_old_flat
                feasible_best: Optional[
                    Tuple[float, torch.Tensor, List[torch.Tensor], List[torch.Tensor]]
                ] = None
                best_infeas_frac = 1.0

                for _ in range(self.cfg.proj_backtrack_steps):
                    mid = 0.5 * (lo + hi)
                    cand_bt = theta_old_flat + mid * direction
                    self._load_flat_lora(cand_bt)
                    bt_c, bt_q, _ = self._eval_all_witnesses_nograd(witnesses)
                    if not self._all_finite_list(bt_c):
                        hi = mid
                        continue
                    bt_max = float(torch.stack(bt_c).max().item())
                    if bt_max <= self.cfg.jvp_trigger_tol:
                        lo = mid
                        feasible_best = (mid, cand_bt, bt_c, bt_q)
                    else:
                        hi = mid
                        if bt_max < best_max_c:
                            best_infeas_frac = mid
                            best_theta_flat = cand_bt
                            best_c_list = bt_c
                            best_q_list = bt_q
                            best_max_c = bt_max

                if feasible_best is not None:
                    bisect_frac, best_theta_flat, c_post_list, q_post_list = feasible_best
                    self._load_flat_lora(best_theta_flat)
                    deployed_source = "bisection"
                    proj_status = "bisection_feasible"
                else:
                    self._load_flat_lora(theta_old_flat)
                    old_c, old_q, _ = self._eval_all_witnesses_nograd(witnesses)
                    old_ok = self._all_finite_list(old_c)
                    old_max = float(torch.stack(old_c).max().item()) if old_ok else float("inf")
                    if old_ok and old_max <= self.cfg.jvp_trigger_tol:
                        bisect_frac = 0.0
                        best_theta_flat = theta_old_flat
                        c_post_list = old_c
                        q_post_list = old_q
                        deployed_source = "rollback_old"
                        proj_status = "rollback_old_feasible"
                    elif old_ok and old_max < best_max_c:
                        bisect_frac = 0.0
                        best_theta_flat = theta_old_flat
                        c_post_list = old_c
                        q_post_list = old_q
                        deployed_source = "rollback_old"
                        proj_status = "infeasible_failure"
                    else:
                        bisect_frac = best_infeas_frac
                        self._load_flat_lora(best_theta_flat)
                        c_post_list = best_c_list
                        q_post_list = best_q_list
                        proj_status = "infeasible_failure"

            max_c_post_val = (
                float(torch.stack(c_post_list).max().item())
                if self._all_finite_list(c_post_list)
                else float("inf")
            )
            feasible_verified = bool(
                math.isfinite(max_c_post_val) and (max_c_post_val <= self.cfg.jvp_trigger_tol)
            )
            self.step_history.append(best_theta_flat - theta_old_flat)
            pres_frac, shift_norm = self._preserved_step_fraction(
                theta_old_flat, theta_prop_flat, best_theta_flat
            )
            self.last_proj_diag = {
                "mode": "newton_dykstra",
                "did_project": True,
                "proj_status": proj_status,
                "feasible_verified": feasible_verified,
                "deployed_source": deployed_source,
                "sqp_iters": sqp_iters_run,
                "active_witness_backwards": active_backwards,
                "diag_iter": diag_iter,
                "diag_witness_indices": diag_witness_indices,
                "pre_bisect_max_c": pre_bisect_max_c,
                "used_bisection": used_bisection,
                "bisect_frac": bisect_frac,
                "max_c_post": max_c_post_val,
                "preserved_prop_frac": pres_frac,
                "delta_from_prop_norm": shift_norm,
                "max_perp_energy": last_perp_energy,
                "max_abs_radial_lin_err": last_radial_lin_err,
                "qp_converged": bool(last_kkt["qp_converged"]),
                "qp_status": str(last_kkt["qp_status"]),
                "qp_primal_feas_res": last_kkt["primal_feas_res"],
                "qp_dual_nonneg_res": last_kkt["dual_nonneg_res"],
                "qp_comp_res": last_kkt["comp_res"],
                "qp_stationarity_res": last_stationarity_res,
                "scrubbed_opt_params": 0,
            }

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

    def _post_step_jvp_project(
        self,
        theta_old_flat: torch.Tensor,
        g_task_flat: torch.Tensor,
        witnesses: Sequence[MizpahHFWitness],
    ) -> Tuple[bool, torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        device = theta_old_flat.device
        zero_alpha = torch.zeros((), dtype=torch.float32, device=device)

        # Explicit finiteness gate BEFORE trigger comparison (prevents NaN > tol == False bypass)
        prop_finite = self._all_finite_list(self.lora_params)
        if prop_finite:
            c_prop_list, q_prop_list, _ = self._eval_all_witnesses_nograd(witnesses)
            c_finite = self._all_finite_list(c_prop_list)
        else:
            c_prop_list = [torch.tensor(float("nan"), device=device) for _ in witnesses]
            q_prop_list = [torch.tensor(float("nan"), device=device) for _ in witnesses]
            c_finite = False

        if not (prop_finite and c_finite):
            scrubbed = self._scrub_nonfinite_optimizer_state()
            if bool(torch.isfinite(theta_old_flat).all().item()):
                self._load_flat_lora(theta_old_flat)
                old_c, old_q, _ = self._eval_all_witnesses_nograd(witnesses)
                old_ok = self._all_finite_list(old_c)
                old_max = float(torch.stack(old_c).max().item()) if old_ok else float("inf")
                feas_ok = bool(old_ok and (old_max <= self.cfg.jvp_trigger_tol))
                status = (
                    "nonfinite_proposal_rollback_feasible"
                    if feas_ok
                    else "nonfinite_proposal_rollback_infeasible"
                )
            else:
                old_c, old_q = c_prop_list, q_prop_list
                old_max = float("nan")
                feas_ok = False
                status = "nonfinite_no_feasible_rollback"

            self.last_proj_diag = {
                "mode": self.cfg.projection_mode,
                "did_project": True,
                "proj_status": status,
                "feasible_verified": feas_ok,
                "deployed_source": "rollback_old",
                "sqp_iters": 0,
                "active_witness_backwards": 0,
                "diag_iter": 0,
                "diag_witness_indices": [],
                "pre_bisect_max_c": float("nan"),
                "used_bisection": False,
                "bisect_frac": 0.0,
                "max_c_post": old_max,
                "preserved_prop_frac": 0.0,
                "delta_from_prop_norm": float("nan"),
                "max_perp_energy": None,
                "max_abs_radial_lin_err": None,
                "qp_converged": False,
                "qp_status": "skipped_nonfinite",
                "qp_primal_feas_res": None,
                "qp_dual_nonneg_res": None,
                "qp_comp_res": None,
                "qp_stationarity_res": None,
                "scrubbed_opt_params": scrubbed,
            }
            return True, zero_alpha, c_prop_list, old_c, old_q

        max_c_prop_t = torch.stack(c_prop_list).max()
        max_c_prop_val = float(max_c_prop_t.item())

        if not self.cfg.enable_post_step_jvp:
            self.last_proj_diag = {
                "mode": self.cfg.projection_mode,
                "did_project": False,
                "proj_status": "disabled",
                "feasible_verified": max_c_prop_val <= self.cfg.jvp_trigger_tol,
                "deployed_source": "none",
                "sqp_iters": 0,
                "active_witness_backwards": 0,
                "diag_iter": 0,
                "diag_witness_indices": [],
                "pre_bisect_max_c": max_c_prop_val,
                "used_bisection": False,
                "bisect_frac": 1.0,
                "max_c_post": max_c_prop_val,
                "preserved_prop_frac": 1.0,
                "delta_from_prop_norm": 0.0,
                "max_perp_energy": None,
                "max_abs_radial_lin_err": None,
                "qp_converged": True,
                "qp_status": "not_run",
                "qp_primal_feas_res": None,
                "qp_dual_nonneg_res": None,
                "qp_comp_res": None,
                "qp_stationarity_res": None,
                "scrubbed_opt_params": 0,
            }
            return False, zero_alpha, c_prop_list, c_prop_list, q_prop_list

        should_run = (
            (self.step_count % self.cfg.jvp_every) == 0
            if self.cfg.jvp_zero_sync_mode
            else max_c_prop_val > self.cfg.jvp_trigger_tol
        )
        if not should_run:
            self.last_proj_diag = {
                "mode": self.cfg.projection_mode,
                "did_project": False,
                "proj_status": "feasible_skip",
                "feasible_verified": max_c_prop_val <= self.cfg.jvp_trigger_tol,
                "deployed_source": "none",
                "sqp_iters": 0,
                "active_witness_backwards": 0,
                "diag_iter": 0,
                "diag_witness_indices": [],
                "pre_bisect_max_c": max_c_prop_val,
                "used_bisection": False,
                "bisect_frac": 1.0,
                "max_c_post": max_c_prop_val,
                "preserved_prop_frac": 1.0,
                "delta_from_prop_norm": 0.0,
                "max_perp_energy": None,
                "max_abs_radial_lin_err": None,
                "qp_converged": True,
                "qp_status": "not_run",
                "qp_primal_feas_res": None,
                "qp_dual_nonneg_res": None,
                "qp_comp_res": None,
                "qp_stationarity_res": None,
                "scrubbed_opt_params": 0,
            }
            return False, zero_alpha, c_prop_list, c_prop_list, q_prop_list

        if self.cfg.projection_mode == "newton_dykstra":
            return self._post_step_newton_dykstra_project(
                theta_old_flat=theta_old_flat,
                witnesses=witnesses,
                c_prop_list=c_prop_list,
                q_prop_list=q_prop_list,
                max_c_prop_t=max_c_prop_t,
            )

        # Legacy v1.1 tangent-subspace vmap(jvp) + SDPBackend.MATH solver
        with torch.no_grad():
            p_prop_snapshot = [p.detach().clone() for p in self.lora_params]
            theta_prop_flat = flatten_tensor_list([p.float() for p in p_prop_snapshot])
        anchor_flat = flatten_tensor_list([p.float() for p in self.stage_anchor])
        theta_base_flat = theta_old_flat
        c_post_list = c_prop_list
        q_post_list = q_prop_list
        iters_run = 0
        active_backwards = 0
        cand_count = 0
        cand_rank = 0

        for iter_idx in range(self.cfg.max_jvp_iters):
            iters_run += 1
            boundary_grads = self._compute_witness_boundary_grads(witnesses)
            active_backwards += len(witnesses)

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

            if iter_idx == 0:
                cand_count, cand_rank = _tangent_candidate_rank(
                    candidates, max_rank=self.cfg.tangent_rank
                )
            basis = build_active_tangent_basis(candidates, max_rank=self.cfg.tangent_rank)

            with torch.no_grad():
                c_prop_tan = (
                    basis.T @ (theta_prop_flat - theta_base_flat)
                    if iter_idx == 0
                    else torch.zeros(basis.size(1), dtype=basis.dtype, device=basis.device)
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
                self._load_flat_lora(theta_proj_flat)
                c_post_list, q_post_list, _ = self._eval_all_witnesses_nograd(witnesses)

            if iter_idx + 1 < self.cfg.max_jvp_iters:
                if not self.cfg.jvp_zero_sync_mode:
                    if float(torch.stack(c_post_list).max().item()) <= self.cfg.jvp_trigger_tol:
                        break
                theta_base_flat = theta_proj_flat

        with torch.no_grad():
            final_flat = flatten_tensor_list([p.detach().float() for p in self.lora_params])
            self.step_history.append(final_flat - theta_old_flat)
            pres_frac, shift_norm = self._preserved_step_fraction(
                theta_old_flat, theta_prop_flat, final_flat
            )
            max_c_post_val = float(torch.stack(c_post_list).max().item())
            feas_ok = bool(math.isfinite(max_c_post_val) and max_c_post_val <= self.cfg.jvp_trigger_tol)
            self.last_proj_diag = {
                "mode": "tangent_jvp",
                "did_project": True,
                "proj_status": "tangent_jvp_feasible" if feas_ok else "tangent_jvp_infeasible",
                "feasible_verified": feas_ok,
                "deployed_source": f"tangent_jvp_iter_{iters_run}",
                "sqp_iters": iters_run,
                "active_witness_backwards": active_backwards,
                "tangent_candidate_count": cand_count,
                "tangent_numerical_rank": cand_rank,
                "diag_iter": iters_run,
                "diag_witness_indices": list(range(len(witnesses))),
                "pre_bisect_max_c": max_c_post_val,
                "used_bisection": False,
                "bisect_frac": 1.0,
                "max_c_post": max_c_post_val,
                "preserved_prop_frac": pres_frac,
                "delta_from_prop_norm": shift_norm,
                "max_perp_energy": None,
                "max_abs_radial_lin_err": None,
                "qp_converged": True,
                "qp_status": "secular_dykstra",
                "qp_primal_feas_res": None,
                "qp_dual_nonneg_res": None,
                "qp_comp_res": None,
                "qp_stationarity_res": None,
                "scrubbed_opt_params": 0,
            }

        mom_alpha = zero_alpha
        if self.cfg.project_adamw_momentum:
            should_proj_mom = (
                True
                if self.cfg.jvp_zero_sync_mode
                else max_c_prop_val >= self.cfg.momentum_proj_tol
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

        # Step 1: Task gradient
        self.optimizer.zero_grad(set_to_none=False)
        task_loss.backward()

        g_task_list = [
            p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
            for p in self.lora_params
        ]
        # Reject nonfinite loss/grads BEFORE optimizer.step() so AdamW moments stay clean
        if not (bool(torch.isfinite(task_loss).all().item()) and self._all_finite_list(g_task_list)):
            self.optimizer.zero_grad(set_to_none=False)
            if witnesses:
                old_c, old_q, _ = self._eval_all_witnesses_nograd(witnesses)
                old_ok = self._all_finite_list(old_c)
                feas_ok = bool(old_ok and float(torch.stack(old_c).max().item()) <= self.cfg.jvp_trigger_tol)
            else:
                old_c, old_q, feas_ok = [], [], True
            self.last_proj_diag = {
                "mode": self.cfg.projection_mode,
                "did_project": True,
                "proj_status": "nonfinite_grad_rollback",
                "feasible_verified": feas_ok,
                "deployed_source": "rollback_old",
                "sqp_iters": 0,
                "active_witness_backwards": 0,
                "scrubbed_opt_params": 0,
            }
            return MizpahHFStepReport(
                task_loss.detach(),
                True,
                zero_alpha,
                old_c,
                old_c,
                old_q,
                inner_proj_count=1,
                active_witness_backwards=0,
                proj_wall_sec=0.0,
                feasible_verified=feas_ok,
                proj_status="nonfinite_grad_rollback",
            )

        if not witnesses:
            self.optimizer.step()
            apply_anchored_trust_region(
                self.lora_params,
                self.stage_anchor,
                float(self.optimizer.param_groups[0]["lr"]),
                self.cfg.lambda_tr,
            )
            self._last_post_theta_flat = None
            self._last_c_post_by_witness.clear()
            return MizpahHFStepReport(task_loss.detach(), False, zero_alpha, [], [], [])

        g_task_flat = (
            flatten_tensor_list([g.float() for g in g_task_list])
            if self.cfg.projection_mode == "tangent_jvp"
            else theta_old_flat.new_empty(0)
        )

        # Step 2: Sequential O(1)-VRAM Rockafellar-Wets AL accumulation (exact inactive skip)
        cache_valid = (
            self.cfg.al_skip_inactive_backward
            and self._last_post_theta_flat is not None
            and bool(torch.equal(theta_old_flat, self._last_post_theta_flat))
        )
        g_const_list: Optional[List[torch.Tensor]] = None
        with _deterministic_probe_mode(self.model):
            for witness in witnesses:
                if cache_valid and id(witness) in self._last_c_post_by_witness:
                    c_cached = self._last_c_post_by_witness[id(witness)]
                    if float((witness.lam + witness.rho * c_cached).item()) <= 0.0:
                        continue
                self.optimizer.zero_grad(set_to_none=False)
                c_k, _ = self.evaluate_witness(witness)
                shifted = F.relu(witness.lam + witness.rho * c_k)
                if self.cfg.al_skip_inactive_backward and float(shifted.item()) <= 0.0:
                    continue
                loss_al_k = (0.5 / witness.rho) * (shifted.square() - witness.lam.square())
                loss_al_k.backward()
                step_grads = [
                    p.grad.detach() if p.grad is not None else torch.zeros_like(p)
                    for p in self.lora_params
                ]
                if g_const_list is None:
                    g_const_list = [g.clone() for g in step_grads]
                else:
                    torch._foreach_add_(g_const_list, step_grads)

        # Step 3: Vectorized Dual-Gradient Ratio Clipping + AdamW step
        with torch.no_grad():
            task_norm = torch.linalg.vector_norm(
                torch.stack(torch._foreach_norm([g.float() for g in g_task_list]))
            )
            if self.cfg.use_ema_floor:
                self.floor_buf.mul_(self.cfg.ema_decay).add_(
                    task_norm * (1.0 - self.cfg.ema_decay)
                ).clamp_(min=self.cfg.min_grad_floor)

            if g_const_list is not None and self._all_finite_list(g_const_list):
                const_norm = torch.linalg.vector_norm(
                    torch.stack(torch._foreach_norm([g.float() for g in g_const_list]))
                )
                ref_norm = torch.maximum(task_norm, self.floor_buf)
                clip_scale = torch.clamp(
                    (self.cfg.gamma_ratio * ref_norm) / (const_norm + 1e-8), max=1.0
                )
                torch._foreach_mul_(g_const_list, clip_scale)
                torch._foreach_add_(g_task_list, g_const_list)

            for p, g in zip(self.lora_params, g_task_list):
                p.grad = g

        self.optimizer.step()
        apply_anchored_trust_region(
            self.lora_params,
            self.stage_anchor,
            float(self.optimizer.param_groups[0]["lr"]),
            self.cfg.lambda_tr,
        )

        # Step 3b: Post-step feasibility projection (with optional synchronized CUDA timing)
        if self.cfg.sync_proj_timing and device.type == "cuda":
            torch.cuda.synchronize(device)
        t_proj0 = time.perf_counter()
        did_project, mom_alpha, c_prop_list, c_post_list, q_post_list = (
            self._post_step_jvp_project(
                theta_old_flat=theta_old_flat,
                g_task_flat=g_task_flat,
                witnesses=witnesses,
            )
        )
        if self.cfg.sync_proj_timing and device.type == "cuda":
            torch.cuda.synchronize(device)
        proj_wall_sec = time.perf_counter() - t_proj0

        # Step 4: c_post-driven Rockafellar-Wets multiplier updates & exact cache update
        with torch.no_grad():
            if (
                self.step_count % self.cfg.al_dual_update_every == 0
                and self._all_finite_list(c_post_list)
            ):
                for witness, c_post in zip(witnesses, c_post_list):
                    witness.lam.copy_(F.relu(witness.lam + witness.rho * c_post))
                    grow = torch.where(
                        c_post > self.cfg.jvp_trigger_tol,
                        torch.tensor(self.cfg.al_rho_growth, device=c_post.device),
                        torch.tensor(1.0, device=c_post.device),
                    )
                    witness.rho.mul_(grow).clamp_(max=self.cfg.al_rho_max)

            self._last_post_theta_flat = flatten_tensor_list(
                [p.detach().float() for p in self.lora_params]
            )
            self._last_c_post_by_witness = (
                {id(w): c.detach() for w, c in zip(witnesses, c_post_list)}
                if self._all_finite_list(c_post_list)
                else {}
            )

        diag = self.last_proj_diag
        return MizpahHFStepReport(
            loss_task=task_loss.detach(),
            did_jvp_project=did_project,
            mom_proj_alpha=mom_alpha,
            c_prop=c_prop_list,
            c_post=c_post_list,
            q_hat_post=q_post_list,
            inner_proj_count=int(did_project),
            active_witness_backwards=int(diag.get("active_witness_backwards", 0)),
            proj_wall_sec=proj_wall_sec,
            feasible_verified=bool(diag.get("feasible_verified", True)),
            proj_status=str(diag.get("proj_status", "feasible_skip")),
        )

    def step_sft(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        witnesses: Sequence[MizpahHFWitness],
    ) -> MizpahHFStepReport:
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
        epochs = self.cfg.grpo_epochs if grpo_epochs is None else int(grpo_epochs)
        if epochs <= 0:
            raise ValueError(f"grpo_epochs must be > 0, got {epochs}.")

        any_jvp = False
        total_inner_proj = 0
        total_active_bwd = 0
        total_proj_wall = 0.0
        all_feas = True
        ent_vals: List[float] = []
        max_alpha = torch.zeros((), dtype=torch.float32, device=self.lora_params[0].device)
        last_rep: Optional[MizpahHFStepReport] = None
        for _ in range(epochs):
            loss_grpo, _, mean_ent = compute_hf_grpo_surrogate_loss(
                self.probe_module, rollout, rewards, self.cfg, return_entropy=True
            )
            ent_vals.append(float(mean_ent))
            last_rep = self.step_from_loss(loss_grpo, witnesses)
            any_jvp = any_jvp or last_rep.did_jvp_project
            total_inner_proj += last_rep.inner_proj_count
            total_active_bwd += last_rep.active_witness_backwards
            total_proj_wall += last_rep.proj_wall_sec
            all_feas = all_feas and last_rep.feasible_verified
            max_alpha = torch.maximum(max_alpha, last_rep.mom_proj_alpha)

        assert last_rep is not None
        last_rep.did_jvp_project = any_jvp
        last_rep.mom_proj_alpha = max_alpha
        last_rep.inner_proj_count = total_inner_proj
        last_rep.active_witness_backwards = total_active_bwd
        last_rep.proj_wall_sec = total_proj_wall
        last_rep.feasible_verified = all_feas
        last_rep.mean_token_entropy = sum(ent_vals) / float(len(ent_vals))
        return last_rep