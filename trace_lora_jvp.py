#!/usr/bin/env python3
"""
trace_lora_jvp.py (v2) — Vectorized Universal-LoRA JVP DP-COCL for Hugging Face LLMs.
Updated for v2 zero-sync GPU-vectorized Dykstra + Y_anchor compressed DualProbeMemory.
"""

from __future__ import annotations

import argparse
import glob
import math
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, jvp, vmap

from dpcocl_core import (
    DualProbeMemory,
    StatefulDykstraProjector,
    select_probes,
    whiten_gram_svd,
)

try:
    from safetensors.torch import load_file as load_safetensors
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False

try:
    from transformers import AutoModelForCausalLM
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


def extract_universal_lora_basis_from_zoo(
    zoo_dir: str,
    target_suffixes: Tuple[str, ...] = ("q_proj", "v_proj"),
    rank_r: int = 32,
    max_adapters: int = 500,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    ckpt_paths = sorted(
        glob.glob(str(Path(zoo_dir) / "*" / "adapter_model.safetensors"))
        + glob.glob(str(Path(zoo_dir) / "*" / "adapter_model.bin"))
    )[:max_adapters]
    if not ckpt_paths:
        raise FileNotFoundError(f"No PEFT LoRA checkpoints found under {zoo_dir}/*/")

    per_adapter_deltas: List[Dict[str, torch.Tensor]] = []
    for path in ckpt_paths:
        if path.endswith(".safetensors"):
            if not HAS_SAFETENSORS:
                raise RuntimeError("Install safetensors to load .safetensors LoRA zoos.")
            sd = load_safetensors(path, device="cpu")
        else:
            sd = torch.load(path, map_location="cpu")

        pairs: Dict[str, Dict[str, torch.Tensor]] = {}
        for k, v in sd.items():
            if not any(s in k for s in target_suffixes):
                continue
            if ".lora_A." in k:
                base_k = k.replace("base_model.model.", "").split(".lora_A.")[0] + ".weight"
                pairs.setdefault(base_k, {})["A"] = v.float()
            elif ".lora_B." in k:
                base_k = k.replace("base_model.model.", "").split(".lora_B.")[0] + ".weight"
                pairs.setdefault(base_k, {})["B"] = v.float()

        deltas = {bk: (ab["B"] @ ab["A"]) for bk, ab in pairs.items() if "A" in ab and "B" in ab}
        if deltas:
            per_adapter_deltas.append(deltas)

    common_keys = sorted(set.intersection(*(set(d.keys()) for d in per_adapter_deltas)))
    shapes = {k: per_adapter_deltas[0][k].shape for k in common_keys}

    cols = [torch.cat([d[k].reshape(-1) for k in common_keys], dim=0) for d in per_adapter_deltas]
    M = torch.stack(cols, dim=1)
    mean_vec = M.mean(dim=1, keepdim=True)
    M_centered = M - mean_vec

    G = M_centered.T @ M_centered
    eigvals, eigvecs = torch.linalg.eigh(G)
    order = torch.argsort(eigvals, descending=True)
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    r_eff = min(rank_r, int((eigvals > 1e-8 * eigvals[0].clamp(min=1e-12)).sum().item()))
    U_basis = (M_centered @ eigvecs[:, :r_eff]) / torch.sqrt(eigvals[:r_eff]).unsqueeze(0)

    mu_lora: Dict[str, torch.Tensor] = {}
    basis_tangents: Dict[str, torch.Tensor] = {}
    offset = 0
    for k in common_keys:
        sz = int(math.prod(shapes[k]))
        mu_lora[k] = mean_vec[offset:offset + sz, 0].reshape(shapes[k])
        basis_tangents[k] = U_basis[offset:offset + sz, :].T.reshape(r_eff, *shapes[k]).contiguous()
        offset += sz
    return mu_lora, basis_tangents


class TRACEUniversalLoRAJVP:
    def __init__(
        self,
        model: nn.Module,
        mu_lora: Dict[str, torch.Tensor],
        basis_tangents: Dict[str, torch.Tensor],
        device: torch.device,
        max_probes_per_task: int = 32,
        slack_eps: float = 0.02,
        vmap_chunk: int = 8,
    ):
        self.model = model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        named_params = dict(self.model.named_parameters())
        with torch.no_grad():
            for k, delta_mu in mu_lora.items():
                if k in named_params:
                    named_params[k].add_(delta_mu.to(device=device, dtype=named_params[k].dtype))

        self.active_keys = [k for k in basis_tangents if k in named_params]
        if not self.active_keys:
            raise ValueError("No keys in basis_tangents match model.named_parameters().")

        self.dtype = named_params[self.active_keys[0]].dtype
        self.device = device
        self.base_active = {k: named_params[k].detach() for k in self.active_keys}
        self.base_frozen = {k: v.detach() for k, v in named_params.items() if k not in self.base_active}
        self.buffers = {k: v.detach() for k, v in self.model.named_buffers()}
        self.tangents = {k: basis_tangents[k].to(device=device, dtype=self.dtype) for k in self.active_keys}
        self.r = self.tangents[self.active_keys[0]].shape[0]
        self.vmap_chunk = max(1, min(vmap_chunk, self.r))
        self.max_probes_per_task = min(max_probes_per_task, self.r)
        self.slack_eps = slack_eps
        self.beta = 0.5

        self.c = nn.Parameter(torch.zeros(self.r, 1, device=device, dtype=torch.float32))
        self.memories: List[DualProbeMemory] = []
        self.projector = StatefulDykstraProjector(mode="ellipsoid")

    @torch.no_grad()
    def compute_answer_tangents(
        self,
        input_ids: torch.Tensor,
        answer_pos: torch.Tensor,
        candidate_token_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        input_ids = input_ids.to(self.device)
        answer_pos = answer_pos.to(self.device)
        cand_ids = candidate_token_ids.to(self.device)
        batch_idx = torch.arange(input_ids.shape[0], device=self.device)

        def forward_active(active_p: Dict[str, torch.Tensor]) -> torch.Tensor:
            full_p = {**self.base_frozen, **active_p}
            out = functional_call(self.model, (full_p, self.buffers), (input_ids,))
            logits = out.logits if hasattr(out, "logits") else out
            sel = logits[batch_idx, answer_pos, :]
            return sel.index_select(dim=-1, index=cand_ids)

        f0 = forward_active(self.base_active).float()
        psi_chunks = []
        for s in range(0, self.r, self.vmap_chunk):
            e = min(self.r, s + self.vmap_chunk)
            t_chunk = {k: v[s:e] for k, v in self.tangents.items()}

            def single_jvp(t_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
                _, out_t = jvp(forward_active, (self.base_active,), (t_dict,))
                return out_t

            chunk_out = vmap(single_jvp)(t_chunk).float()
            psi_chunks.append(chunk_out.permute(1, 2, 0))

        return f0, torch.cat(psi_chunks, dim=-1).contiguous()

    def fit_task_from_features(
        self,
        f0_tr: torch.Tensor,
        Psi_tr: torch.Tensor,
        y_tr: torch.Tensor,
        f0_val: torch.Tensor,
        Psi_val: torch.Tensor,
        y_val: torch.Tensor,
        steps: int = 80,
        lr: float = 0.2,
    ) -> Dict[str, float]:
        K = f0_tr.shape[1]
        opt = torch.optim.SGD([self.c], lr=lr)
        iters_log: List[int] = []

        for _ in range(steps):
            opt.zero_grad()
            logits = f0_tr + torch.einsum("bkr,ro->bk", Psi_tr, self.c)
            F.cross_entropy(logits, y_tr).backward()
            opt.step()
            if self.memories:
                with torch.no_grad():
                    c_proj, iters = self.projector.project(self.c.data, self.memories)
                    self.c.copy_(c_proj)
                    iters_log.append(iters)

        with torch.no_grad():
            Psi_tr_flat = Psi_tr.reshape(-1, self.r)
            Psi_val_flat = Psi_val.reshape(-1, self.r)
            n_val = Psi_val.shape[0]

            cov = (Psi_tr_flat.T @ Psi_tr_flat) / Psi_tr_flat.shape[0]
            ev, evec = torch.linalg.eigh(cov)
            order = torch.argsort(ev, descending=True)
            ev, evec = ev[order], evec[:, order]
            d_k = max(1, min(int((ev > 1e-5 * ev[0].clamp(min=1e-12)).sum().item()), self.max_probes_per_task))
            Q_k = evec[:, :d_k]

            p_idx, _, max_a = select_probes(Psi_tr_flat @ Q_k, method="maxvol", eps=0.05)
            Psi_probes = Psi_tr_flat[p_idx].clone()

            A_pr = Psi_probes @ Q_k
            A_val = Psi_val_flat @ Q_k
            try:
                Alpha_val = torch.linalg.solve(A_pr.T, A_val.T).T
            except RuntimeError:
                Alpha_val = torch.linalg.lstsq(A_pr.T, A_val.T).solution.T

            logits_val = f0_val + torch.einsum("bkr,ro->bk", Psi_val, self.c)
            grad_val = (F.softmax(logits_val, dim=-1) - F.one_hot(y_val, K).float()).reshape(-1, 1)
            g_k = (Alpha_val.T @ grad_val) / n_val
            M_k = (Alpha_val.T @ Alpha_val) / n_val
            W_k, W_pinv_g = whiten_gram_svd(M_k, g_k, eig_tol=1e-6)
            rad_sq = (float(torch.linalg.norm(W_pinv_g).item()) / self.beta) ** 2 + 2.0 * self.slack_eps / self.beta

            mem = DualProbeMemory(
                task_id=len(self.memories),
                H_probes=Psi_probes,
                g_k=g_k,
                W_k=W_k,
                W_pinv_g=W_pinv_g,
                M_k=M_k,
                Y_anchor=(Psi_probes @ self.c).detach().clone(),
                r_at_finish=self.r,
                n_dual_samples=n_val,
                beta=self.beta,
                slack_eps=self.slack_eps,
                radius=math.sqrt(max(0.0, rad_sq)),
                max_alpha=max_a,
                compressed_coords=True,
            )
            mem.build_svd_cache()
            self.memories.append(mem)
            final_val_loss = float(F.cross_entropy(logits_val, y_val).item())

        return {
            "val_loss": final_val_loss,
            "num_probes": float(d_k),
            "max_alpha": max_a,
            "mean_dykstra_iters": float(sum(iters_log) / len(iters_log)) if iters_log else 0.0,
        }


class TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 64, d_model: int = 32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        q = self.q_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, q.transpose(-2, -1)) / math.sqrt(x.shape[-1])
        L = x.shape[1]
        causal = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, -1e9)
        h = torch.matmul(F.softmax(scores, dim=-1), v) + x
        return self.lm_head(h)


def run_dry_tiny(device: torch.device) -> None:
    torch.manual_seed(0)
    model = TinyCausalLM(vocab_size=64, d_model=32)
    r = 16
    mu_lora = {"q_proj.weight": torch.zeros(32, 32), "v_proj.weight": torch.zeros(32, 32)}
    basis_tangents = {
        "q_proj.weight": torch.randn(r, 32, 32) / 32.0,
        "v_proj.weight": torch.randn(r, 32, 32) / 32.0,
    }
    engine = TRACEUniversalLoRAJVP(model, mu_lora, basis_tangents, device, max_probes_per_task=12, vmap_chunk=8)
    cand_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    for t in range(3):
        ids_tr = torch.randint(0, 64, (80, 12))
        pos_tr = torch.full((80,), 11, dtype=torch.long)
        y_tr = torch.randint(0, 4, (80,), device=device)

        ids_va = torch.randint(0, 64, (24, 12))
        pos_va = torch.full((24,), 11, dtype=torch.long)
        y_va = torch.randint(0, 4, (24,), device=device)

        f0_tr, psi_tr = engine.compute_answer_tangents(ids_tr, pos_tr, cand_ids)
        f0_va, psi_va = engine.compute_answer_tangents(ids_va, pos_va, cand_ids)
        stats = engine.fit_task_from_features(f0_tr, psi_tr, y_tr, f0_va, psi_va, y_va)
        print(f"[Dry-Run Task {t}] {stats}")


def main() -> None:
    p = argparse.ArgumentParser(description="Vectorized Universal-LoRA JVP DP-COCL for TRACE")
    p.add_argument("--dry_run_tiny", action="store_true")
    p.add_argument("--model_id", type=str, default="mistralai/Mistral-7B-Instruct-v0.2")
    p.add_argument("--lora_zoo_dir", type=str, default="./lora_zoo")
    p.add_argument("--rank_r", type=int, default=32)
    p.add_argument("--vmap_chunk", type=int, default=4)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dry_run_tiny:
        run_dry_tiny(device)
        return

    if not HAS_TRANSFORMERS:
        raise RuntimeError("Install transformers + safetensors to run on Hugging Face LLMs.")
    mu_lora, basis_tangents = extract_universal_lora_basis_from_zoo(args.lora_zoo_dir, rank_r=args.rank_r)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
    engine = TRACEUniversalLoRAJVP(model, mu_lora, basis_tangents, device, vmap_chunk=args.vmap_chunk)
    print(f"[Ready] Loaded {args.model_id} with r={engine.r} universal LoRA tangent directions.")


if __name__ == "__main__":
    main()
