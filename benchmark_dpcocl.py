#!/usr/bin/env python3
"""
benchmark_dpcocl.py (v3) — Airtight Optimizer-Parity & Leakage-Free Continual Learning Suite.

v3 Upgrades (addressing optimizer parity & baseline tuning):
  1. Strict Optimizer Parity (--optimizer {sgd, adam}): all neural baselines
     (DP-COCL-NL, SeqFT, Online-EWC*, KFAC-EWC*, GPM, FRCL, Seq-LoRA, O-LoRA, Joint MTL)
     use the exact same optimizer (plain SGD avoids Adam's moment distortion on Fisher
     and null-space methods).
  2. Post-Step Parameter-Delta GPM Projection: projects the realized parameter update
     Delta_W = W_new - W_old onto the orthogonal complement of M after opt.step().
     Guarantees strict orthogonality (A_past @ Delta_W^T == 0) under BOTH SGD and Adam.
  3. Zero-Leakage 3-Task Validation Hyperparameter Tuning (--tune_baselines): tunes
     regularization strength (ewc_lambda, kfac_lambda, kl_lambda, energy_thresh,
     ortho_lambda, al_mu) strictly on an internal 20% validation split of X_train
     from the first 3 tasks — never touching X_test.
  4. Gradient clipping (max_norm=5.0) across regularized baselines so large Fisher
     penalties remain numerically stable under plain SGD.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from dpcocl_core import (
    DPCOCLExactLearner,
    DPCOCLNonlinearALLearner,
    UniversalLoRAJVPLearner,
    bytes_of_tensors,
)

try:
    import torchvision
    import torchvision.models as tv_models
    import torchvision.transforms as T

    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False

try:
    from scipy.stats import wilcoxon as scipy_wilcoxon

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_optimizer(params, optimizer_name: str, lr: float) -> torch.optim.Optimizer:
    if optimizer_name == "sgd":
        return torch.optim.SGD(params, lr=lr)
    if optimizer_name == "adam":
        return torch.optim.Adam(params, lr=lr)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


@dataclass
class TaskSplit:
    task_id: int
    X_train: torch.Tensor
    y_train: torch.Tensor
    X_test: torch.Tensor
    y_test: torch.Tensor
    active_classes: List[int]


# =============================================================================
# 1. Shared Equal-Capacity Architecture & Compressed Iso-Memory Accountant
# =============================================================================
class LoRALinear(nn.Module):
    def __init__(
        self,
        in_f: int,
        out_f: int,
        bias: bool = True,
        lora_rank: int = 0,
        lora_alpha: float = 16.0,
    ):
        super().__init__()
        self.in_features = in_f
        self.out_features = out_f
        self.lora_rank = lora_rank
        # rsLoRA scaling (Kalajdzievski 2023): avoids vanishing updates at large rank r
        self.scaling = (4.0 / math.sqrt(lora_rank)) if lora_rank > 0 else 0.0
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.empty(out_f)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            b = 1.0 / math.sqrt(in_f)
            nn.init.uniform_(self.bias, -b, b)
        if lora_rank > 0:
            self.weight.requires_grad_(False)
            if self.bias is not None:
                self.bias.requires_grad_(False)
            self.lora_A = nn.Parameter(torch.empty(lora_rank, in_f))
            self.lora_B = nn.Parameter(torch.zeros(out_f, lora_rank))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if self.lora_rank > 0:
            out = out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return out


class SharedNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: List[int], num_classes: int, lora_rank: int = 0):
        super().__init__()
        dims = [in_dim] + hidden_dims
        self.hidden_layers = nn.ModuleList(
            [LoRALinear(dims[i], dims[i + 1], lora_rank=lora_rank) for i in range(len(hidden_dims))]
        )
        self.head = LoRALinear(dims[-1], num_classes, lora_rank=lora_rank)
        self.feat_dim = dims[-1]

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.hidden_layers:
            h = F.relu(layer(h))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x))

    def all_linear_layers(self) -> List[LoRALinear]:
        return list(self.hidden_layers) + [self.head]

    def augmented_layer_inputs(self, x: torch.Tensor) -> List[torch.Tensor]:
        outs = []
        h = x
        for layer in self.hidden_layers:
            ones = torch.ones(h.shape[0], 1, device=h.device, dtype=h.dtype)
            outs.append(torch.cat([h.detach(), ones], dim=1))
            h = F.relu(layer(h))
        ones = torch.ones(h.shape[0], 1, device=h.device, dtype=h.dtype)
        outs.append(torch.cat([h.detach(), ones], dim=1))
        return outs


class IsoMemoryAccountant:
    def __init__(self, budget_kb_per_task: float, num_tasks: int):
        self.budget_bytes_per_task = int(budget_kb_per_task * 1024)
        self.total_budget_bytes = self.budget_bytes_per_task * num_tasks
        self.num_tasks = num_tasks

    def max_dpcocl_compressed_probes(
        self, feat_dim: int, num_classes: int, max_subspace: int, online_ood_cols: int = 0
    ) -> int:
        # Budgets strictly per-task episodic probes (Psi_Z, g_k, W_k, Y_anchor) + any amortized online OOD cols
        # One-time pre-task shared prior U_aux is accounted separately (analogous to frozen ResNet-18 backbone).
        amortized_ood = (feat_dim * max(0, online_ood_cols)) // max(1, self.num_tasks)
        avail = max(32, (self.budget_bytes_per_task // 4) - amortized_ood)
        b = max_subspace + 2 * num_classes
        d_max = int((-b + math.sqrt(b * b + 4 * avail)) / 2.0)
        return max(4, min(d_max, max_subspace))

    def max_dpcocl_nonlinear_probes(self, input_dim: int, num_classes: int, max_cap: int = 64) -> int:
        avail = max(32, self.budget_bytes_per_task // 4)
        b = input_dim + 2 * num_classes
        d_max = int((-b + math.sqrt(b * b + 4 * avail)) / 2.0)
        return max(4, min(d_max, max_cap))

    def max_frcl_inducing(self, input_dim: int, num_classes: int) -> int:
        avail = max(32, self.budget_bytes_per_task // 4)
        b = input_dim + num_classes
        m_max = int((-b + math.sqrt(b * b + 4 * avail)) / 2.0)
        return max(4, m_max)

    def max_gpm_floats_per_task(self) -> int:
        return self.budget_bytes_per_task // 4

    def match_lora_rank(self, layer_shapes: List[Tuple[int, int]]) -> int:
        floats_per_rank = sum(d_in + d_out for d_in, d_out in layer_shapes)
        return max(1, min(64, (self.total_budget_bytes // 4) // max(1, floats_per_rank)))


# =============================================================================
# 2. Datasets & Domain-Incremental Stream (Ablation E)
# =============================================================================
@torch.no_grad()
def _extract_tv_features(
    dataset, backbone_name: str, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    if backbone_name == "resnet18":
        net = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        net.fc = nn.Identity()
    else:
        net = tv_models.vit_b_16(weights=tv_models.ViT_B_16_Weights.DEFAULT)
        net.heads = nn.Identity()
    net = net.to(device).eval()
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=2)
    xs, ys = [], []
    for imgs, y in loader:
        xs.append(net(imgs.to(device)).cpu())
        ys.append(y.cpu())
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def build_permuted_mnist(
    num_tasks: int,
    seed: int,
    ordering_id: int,
    data_dir: str,
    synthetic: bool,
    max_train_per_task: int,
    max_test_per_task: int,
) -> Tuple[List[TaskSplit], Optional[Tuple[torch.Tensor, torch.Tensor]], int, int]:
    rng = np.random.default_rng(seed + 1009 * ordering_id)
    in_dim, num_classes = 784, 10

    if not synthetic and HAS_TORCHVISION:
        try:
            tr_ds = torchvision.datasets.MNIST(root=data_dir, train=True, download=True, transform=T.ToTensor())
            te_ds = torchvision.datasets.MNIST(root=data_dir, train=False, download=True, transform=T.ToTensor())
            X_tr_all = tr_ds.data.float().view(-1, 784) / 255.0
            y_tr_all = tr_ds.targets.long()
            X_te_all = te_ds.data.float().view(-1, 784) / 255.0
            y_te_all = te_ds.targets.long()
        except Exception as exc:
            print(f"[Warn] Could not load MNIST ({exc}); falling back to synthetic digits.")
            synthetic = True

    if synthetic or not HAS_TORCHVISION:
        g = torch.Generator().manual_seed(seed)
        n_tr = max(4000, max_train_per_task * 2)
        n_te = max(800, max_test_per_task)
        centers = torch.randn(num_classes, 32, generator=g) * 1.9
        proj = torch.randn(32, in_dim, generator=g) / math.sqrt(32)
        y_tr_all = torch.randint(0, num_classes, (n_tr,), generator=g)
        y_te_all = torch.randint(0, num_classes, (n_te,), generator=g)
        X_tr_all = (centers[y_tr_all] + 0.65 * torch.randn(n_tr, 32, generator=g)) @ proj
        X_te_all = (centers[y_te_all] + 0.65 * torch.randn(n_te, 32, generator=g)) @ proj

    perm_tr = rng.permutation(len(X_tr_all))
    n_aux = min(len(X_tr_all) // 3, max_train_per_task)
    aux_idx = torch.tensor(perm_tr[:n_aux], dtype=torch.long)
    eval_idx = torch.tensor(perm_tr[n_aux:n_aux + max_train_per_task], dtype=torch.long)
    te_idx = torch.tensor(rng.permutation(len(X_te_all))[:max_test_per_task], dtype=torch.long)

    aux_data = (X_tr_all[aux_idx].clone(), y_tr_all[aux_idx].clone())
    X_tr_base, y_tr_base = X_tr_all[eval_idx], y_tr_all[eval_idx]
    X_te_base, y_te_base = X_te_all[te_idx], y_te_all[te_idx]

    tasks: List[TaskSplit] = []
    for t in range(num_tasks):
        perm = torch.arange(in_dim) if t == 0 else torch.tensor(rng.permutation(in_dim), dtype=torch.long)
        tasks.append(
            TaskSplit(
                task_id=t,
                X_train=X_tr_base[:, perm].clone(),
                y_train=y_tr_base.clone(),
                X_test=X_te_base[:, perm].clone(),
                y_test=y_te_base.clone(),
                active_classes=list(range(num_classes)),
            )
        )
    return tasks, aux_data, in_dim, num_classes


def build_shared_domain_stream(
    num_tasks: int = 4,
    num_aux_domains: int = 24,
    seed: int = 42,
    in_dim: int = 64,
    num_classes: int = 10,
) -> Tuple[List[TaskSplit], List[Tuple[torch.Tensor, torch.Tensor]], int, int]:
    g = torch.Generator().manual_seed(seed + 2026)
    base_centers = torch.randn(num_classes, 16, generator=g) * 2.2
    embed = torch.randn(16, in_dim, generator=g) / math.sqrt(16)
    Q_drift, _ = torch.linalg.qr(torch.randn(in_dim, 6, generator=g))

    def sample_domain(coeff: torch.Tensor, n_samples: int) -> Tuple[torch.Tensor, torch.Tensor]:
        y = torch.randint(0, num_classes, (n_samples,), generator=g)
        x_clean = (base_centers[y] + 0.75 * torch.randn(n_samples, 16, generator=g)) @ embed
        warp = torch.eye(in_dim) + 0.25 * (Q_drift @ torch.diag(coeff) @ Q_drift.T)
        shift = (Q_drift @ coeff) * 0.4
        return x_clean @ warp + shift, y

    aux_domains = [sample_domain(torch.randn(6, generator=g), 320) for _ in range(num_aux_domains)]
    tasks = []
    for t in range(num_tasks):
        c_vec = torch.randn(6, generator=g) * 1.1
        X_tr, y_tr = sample_domain(c_vec, 500)
        X_te, y_te = sample_domain(c_vec, 200)
        tasks.append(TaskSplit(t, X_tr, y_tr, X_te, y_te, list(range(num_classes))))
    return tasks, aux_domains, in_dim, num_classes


def build_split_cifar100(
    num_tasks: int,
    aux_classes: int,
    seed: int,
    ordering_id: int,
    data_dir: str,
    backbone_name: str,
    device: torch.device,
    synthetic: bool,
    max_train_per_task: int,
    max_test_per_task: int,
) -> Tuple[List[TaskSplit], Optional[Tuple[torch.Tensor, torch.Tensor]], int, int]:
    total_classes = 100
    eval_classes = total_classes - aux_classes
    if eval_classes <= 0 or eval_classes % num_tasks != 0:
        raise ValueError(f"(100 - aux_classes)={eval_classes} must be divisible by num_tasks={num_tasks}.")
    classes_per_task = eval_classes // num_tasks

    if not synthetic and HAS_TORCHVISION:
        try:
            img_size = 224 if backbone_name == "vit_b_16" else 128
            transform = T.Compose(
                [
                    T.Resize((img_size, img_size)),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
            tr_ds = torchvision.datasets.CIFAR100(root=data_dir, train=True, download=True, transform=transform)
            te_ds = torchvision.datasets.CIFAR100(root=data_dir, train=False, download=True, transform=transform)
            print(f"[Info] Extracting frozen {backbone_name} features for CIFAR-100...")
            X_tr_all, y_tr_all = _extract_tv_features(tr_ds, backbone_name, device)
            X_te_all, y_te_all = _extract_tv_features(te_ds, backbone_name, device)
            feat_dim = X_tr_all.shape[1]
        except Exception as exc:
            print(f"[Warn] Could not load CIFAR-100/{backbone_name} ({exc}); falling back to synthetic.")
            synthetic = True

    if synthetic or not HAS_TORCHVISION:
        g = torch.Generator().manual_seed(seed)
        feat_dim = 128
        intrinsic_dim = 40
        Q, _ = torch.linalg.qr(torch.randn(feat_dim, feat_dim, generator=g))
        U_shared = Q[:, :intrinsic_dim]
        U_ood = Q[:, intrinsic_dim:intrinsic_dim + 16]
        centroids_shared = torch.randn(total_classes, intrinsic_dim, generator=g) * 2.2
        centroids_ood = torch.randn(total_classes, 16, generator=g) * 0.4
        centroids_ood[int(0.8 * total_classes):] *= 3.5

        tr_x, tr_y, te_x, te_y = [], [], [], []
        per_cls_tr = max(60, max_train_per_task // classes_per_task)
        per_cls_te = max(20, max_test_per_task // classes_per_task)
        for c in range(total_classes):
            z_tr = centroids_shared[c] + 0.85 * torch.randn(per_cls_tr, intrinsic_dim, generator=g)
            z_tr_ood = centroids_ood[c] + 0.35 * torch.randn(per_cls_tr, 16, generator=g)
            tr_x.append(z_tr @ U_shared.T + z_tr_ood @ U_ood.T + 0.1 * torch.randn(per_cls_tr, feat_dim, generator=g))
            tr_y.append(torch.full((per_cls_tr,), c, dtype=torch.long))

            z_te = centroids_shared[c] + 0.85 * torch.randn(per_cls_te, intrinsic_dim, generator=g)
            z_te_ood = centroids_ood[c] + 0.35 * torch.randn(per_cls_te, 16, generator=g)
            te_x.append(z_te @ U_shared.T + z_te_ood @ U_ood.T + 0.1 * torch.randn(per_cls_te, feat_dim, generator=g))
            te_y.append(torch.full((per_cls_te,), c, dtype=torch.long))

        X_tr_all, y_tr_all = torch.cat(tr_x, dim=0), torch.cat(tr_y, dim=0)
        X_te_all, y_te_all = torch.cat(te_x, dim=0), torch.cat(te_y, dim=0)

    mean = X_tr_all.mean(dim=0, keepdim=True)
    std = X_tr_all.std(dim=0, keepdim=True).clamp(min=1e-5)
    X_tr_all = (X_tr_all - mean) / std
    X_te_all = (X_te_all - mean) / std

    rng = np.random.default_rng(seed + 1009 * ordering_id)
    class_perm = rng.permutation(total_classes).tolist()
    aux_class_ids = class_perm[:aux_classes]
    eval_class_ids = class_perm[aux_classes:]
    eval_remap = {orig_c: idx for idx, orig_c in enumerate(eval_class_ids)}

    aux_data = None
    if aux_classes > 0:
        aux_mask = torch.isin(y_tr_all, torch.tensor(aux_class_ids, dtype=torch.long))
        aux_remap = {orig_c: idx for idx, orig_c in enumerate(aux_class_ids)}
        y_aux = torch.tensor([aux_remap[int(c)] for c in y_tr_all[aux_mask]], dtype=torch.long)
        aux_data = (X_tr_all[aux_mask].clone(), y_aux)

    tasks: List[TaskSplit] = []
    for t in range(num_tasks):
        orig_cls = eval_class_ids[t * classes_per_task:(t + 1) * classes_per_task]
        mapped_cls = [eval_remap[c] for c in orig_cls]
        tr_mask = torch.isin(y_tr_all, torch.tensor(orig_cls, dtype=torch.long))
        te_mask = torch.isin(y_te_all, torch.tensor(orig_cls, dtype=torch.long))

        Xt = X_tr_all[tr_mask]
        yt = torch.tensor([eval_remap[int(c)] for c in y_tr_all[tr_mask]], dtype=torch.long)
        Xe = X_te_all[te_mask]
        ye = torch.tensor([eval_remap[int(c)] for c in y_te_all[te_mask]], dtype=torch.long)

        if len(Xt) > max_train_per_task:
            sel = torch.tensor(rng.permutation(len(Xt))[:max_train_per_task], dtype=torch.long)
            Xt, yt = Xt[sel], yt[sel]
        if len(Xe) > max_test_per_task:
            sel = torch.tensor(rng.permutation(len(Xe))[:max_test_per_task], dtype=torch.long)
            Xe, ye = Xe[sel], ye[sel]

        tasks.append(
            TaskSplit(
                task_id=t,
                X_train=Xt.clone(),
                y_train=yt.clone(),
                X_test=Xe.clone(),
                y_test=ye.clone(),
                active_classes=mapped_cls,
            )
        )
    return tasks, aux_data, feat_dim, eval_classes


# =============================================================================
# 3. Disjoint Prior Construction & Base Pretraining
# =============================================================================
def build_disjoint_canonical_prior(
    aux_data: Optional[Tuple[torch.Tensor, torch.Tensor]],
    num_observers: int,
    subspace_dim: int,
    eval_num_classes: int,
    device: torch.device,
    seed: int,
    supplement_pca: bool = True,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], int]:
    if aux_data is None or num_observers <= 0:
        return None, None, None, 0

    X_aux, y_aux = aux_data[0].to(device), aux_data[1].to(device)
    feat_dim = X_aux.shape[1]
    n_aux_cls = int(y_aux.max().item()) + 1
    rng = np.random.default_rng(seed + 777)

    # Multi-class disjoint observers (fixes binary w1=-w0 antipodal rank collapse in v3)
    cls_order = rng.permutation(n_aux_cls).tolist()
    grp_size = min(4, n_aux_cls) if n_aux_cls >= 4 else max(2, n_aux_cls)
    n_cls_groups = max(1, n_aux_cls // grp_size)
    cls_groups = [cls_order[i * grp_size:(i + 1) * grp_size] for i in range(n_cls_groups)]

    folds_per_group = max(1, math.ceil(num_observers / n_cls_groups))
    weight_vecs: List[torch.Tensor] = []
    bias_vals: List[torch.Tensor] = []
    actual_obs = 0

    for grp in cls_groups:
        grp_mask = torch.isin(y_aux, torch.tensor(grp, device=device))
        Xg, yg_raw = X_aux[grp_mask], y_aux[grp_mask]
        remap = {c: idx for idx, c in enumerate(grp)}
        yg = torch.tensor([remap[int(c)] for c in yg_raw.cpu().tolist()], device=device, dtype=torch.long)

        perm = torch.tensor(rng.permutation(len(Xg)), device=device, dtype=torch.long)
        Xg, yg = Xg[perm], yg[perm]
        fold_size = max(16, len(Xg) // folds_per_group)

        for f_idx in range(folds_per_group):
            if actual_obs >= num_observers:
                break
            start = f_idx * fold_size
            end = len(Xg) if f_idx == folds_per_group - 1 else min(len(Xg), start + fold_size)
            if end - start < 8:
                continue
            Xf, yf = Xg[start:end], yg[start:end]
            W = nn.Parameter(torch.zeros(feat_dim, len(grp), device=device))
            b = nn.Parameter(torch.zeros(len(grp), device=device))
            opt = torch.optim.SGD([W, b], lr=0.2, weight_decay=1e-3)
            for _ in range(35):
                opt.zero_grad()
                F.cross_entropy(Xf @ W + b, yf).backward()
                opt.step()
            weight_vecs.append(W.detach())
            bias_vals.append(b.detach())
            actual_obs += 1

    if not weight_vecs:
        return None, None, None, 0

    W_pop = torch.cat(weight_vecs, dim=1)
    b_pop = torch.cat(bias_vals, dim=0)
    mean_w = W_pop.mean(dim=1, keepdim=True)
    mean_b = b_pop.mean()

    W_centered = W_pop - mean_w
    U_obs, S_obs, _ = torch.linalg.svd(W_centered, full_matrices=False)
    valid_obs = int((S_obs > 1e-4 * S_obs[0].clamp(min=1e-12)).sum().item())
    r_obs = min(subspace_dim, valid_obs)
    U_prior = U_obs[:, :r_obs].clone()

    # Supplement remaining prior rank up to subspace_dim with leading PCA directions
    # of strictly disjoint auxiliary features X_aux (0 overlap with eval classes).
    if supplement_pca and r_obs < subspace_dim:
        X_c = X_aux - X_aux.mean(dim=0, keepdim=True)
        X_perp = X_c - (X_c @ U_prior) @ U_prior.T
        _, S_x, Vh_x = torch.linalg.svd(X_perp, full_matrices=False)
        valid_x = int((S_x > 1e-4 * S_x[0].clamp(min=1e-12)).sum().item())
        r_add = min(subspace_dim - r_obs, valid_x)
        if r_add > 0:
            U_extra = Vh_x[:r_add].T
            U_extra = U_extra - U_prior @ (U_prior.T @ U_extra)
            U_extra, _ = torch.linalg.qr(U_extra)
            U_prior = torch.cat([U_prior, U_extra], dim=1)

    f0_weight = mean_w.expand(feat_dim, eval_num_classes).clone()
    f0_bias = torch.full((eval_num_classes,), float(mean_b.item()), device=device)
    return U_prior.clone(), f0_weight, f0_bias, actual_obs


def pretrain_base_network(
    base_model: SharedNet,
    aux_data: Optional[Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    epochs: int = 8,
    batch_size: int = 128,
    lr: float = 1e-3,
) -> Dict[str, torch.Tensor]:
    model = copy.deepcopy(base_model).to(device)
    if len(model.hidden_layers) == 0:
        with torch.no_grad():
            model.head.weight.zero_()
            if model.head.bias is not None:
                model.head.bias.zero_()
        return copy.deepcopy(model.state_dict())

    if aux_data is None:
        return copy.deepcopy(model.state_dict())

    X_aux, y_aux = aux_data[0].to(device), aux_data[1].to(device)
    n_aux_cls = int(y_aux.max().item()) + 1
    aux_head = nn.Linear(model.feat_dim, n_aux_cls).to(device)
    loader = DataLoader(TensorDataset(X_aux, y_aux), batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(list(model.hidden_layers.parameters()) + list(aux_head.parameters()), lr=lr)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            F.cross_entropy(aux_head(model.extract_features(xb)), yb).backward()
            opt.step()

    with torch.no_grad():
        if model.head.weight.shape[0] == n_aux_cls:
            model.head.weight.copy_(aux_head.weight)
            if model.head.bias is not None:
                model.head.bias.copy_(aux_head.bias)
    return copy.deepcopy(model.state_dict())


# =============================================================================
# 4. Optimizer-Parity Baseline Learners (Post-Step Delta GPM + Grad Clipping)
# =============================================================================
class BaseNeuralLearner:
    name: str = "base"
    iso_compliant: bool = True

    def __init__(
        self, model: SharedNet, device: torch.device, optimizer_name: str = "sgd", weight_align: bool = False
    ):
        self.device = device
        self.optimizer_name = optimizer_name
        self.weight_align = weight_align
        self.model = copy.deepcopy(model).to(device)

    @torch.no_grad()
    def predict(self, X: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        X_d = X.to(self.device)
        if not self.weight_align:
            return self.model(X_d)
        h = self.model.extract_features(X_d)
        W = self.model.head.weight
        b = self.model.head.bias
        row_norms = torch.linalg.norm(W, dim=1, keepdim=True)
        active = row_norms > 1e-6
        if bool(active.any()):
            med_scale = torch.median(row_norms[active])
            W_eff = torch.where(active, W * (med_scale / row_norms.clamp(min=1e-6)), W)
            return F.linear(h, W_eff, b)
        return self.model(X_d)

    def evaluate(
        self, X: torch.Tensor, y: torch.Tensor, active_classes: Optional[List[int]] = None
    ) -> Tuple[float, float, float]:
        with torch.no_grad():
            logits = self.predict(X)
            y_d = y.to(self.device)
            loss = float(F.cross_entropy(logits, y_d).item())
            cil = float((logits.argmax(dim=-1) == y_d).float().mean().item())
            if active_classes is not None and len(active_classes) < logits.shape[1]:
                mask = torch.full_like(logits, -1e9)
                mask[:, active_classes] = logits[:, active_classes]
                til = float((mask.argmax(dim=-1) == y_d).float().mean().item())
            else:
                til = cil
        return cil, til, loss

    def fit_task(self, task: TaskSplit, epochs: int, batch_size: int, lr: float) -> Dict:
        raise NotImplementedError

    def prior_bytes(self) -> int:
        return 0

    def episodic_bytes(self) -> int:
        return self.persistent_bytes()

    def persistent_bytes(self) -> int:
        return 0


class SeqFTLearner(BaseNeuralLearner):
    name = "SeqFT"

    def fit_task(self, task: TaskSplit, epochs: int, batch_size: int, lr: float) -> Dict:
        X, y = task.X_train.to(self.device), task.y_train.to(self.device)
        loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
        opt = make_optimizer(self.model.parameters(), self.optimizer_name, lr)
        self.model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                opt.zero_grad()
                F.cross_entropy(self.model(xb), yb).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                opt.step()
        return {}


class OnlineEWCLearner(BaseNeuralLearner):
    name = "Online-EWC*"
    iso_compliant = False

    def __init__(
        self,
        model: SharedNet,
        device: torch.device,
        ewc_lambda: float = 500.0,
        gamma: float = 0.9,
        optimizer_name: str = "sgd",
    ):
        super().__init__(model, device, optimizer_name=optimizer_name)
        self.ewc_lambda = ewc_lambda
        self.gamma = gamma
        self.fisher: Dict[str, torch.Tensor] = {}
        self.anchor: Dict[str, torch.Tensor] = {}

    def fit_task(self, task: TaskSplit, epochs: int, batch_size: int, lr: float) -> Dict:
        X, y = task.X_train.to(self.device), task.y_train.to(self.device)
        loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
        opt = make_optimizer(self.model.parameters(), self.optimizer_name, lr)
        self.model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                opt.zero_grad()
                loss = F.cross_entropy(self.model(xb), yb)
                if self.fisher:
                    pen = torch.tensor(0.0, device=self.device)
                    for n, p in self.model.named_parameters():
                        pen = pen + (self.fisher[n] * ((p - self.anchor[n]) ** 2)).sum()
                    loss = loss + 0.5 * self.ewc_lambda * pen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                opt.step()

        self.model.eval()
        new_f = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}
        nb = 0
        for xb, _ in loader:
            self.model.zero_grad()
            logits = self.model(xb)
            sy = torch.distributions.Categorical(logits=logits).sample()
            F.cross_entropy(logits, sy).backward()
            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    new_f[n] += p.grad.detach() ** 2
            nb += 1
        for n, p in self.model.named_parameters():
            f_est = new_f[n] / max(1, nb)
            self.fisher[n] = (self.gamma * self.fisher[n] + f_est) if n in self.fisher else f_est
            self.anchor[n] = p.detach().clone()
        return {}

    def persistent_bytes(self) -> int:
        return bytes_of_tensors(*self.fisher.values(), *self.anchor.values())


class KFACEWCLearner(BaseNeuralLearner):
    name = "KFAC-EWC*"
    iso_compliant = False

    def __init__(
        self,
        model: SharedNet,
        device: torch.device,
        kfac_lambda: float = 10.0,
        gamma: float = 0.9,
        optimizer_name: str = "sgd",
    ):
        super().__init__(model, device, optimizer_name=optimizer_name)
        self.kfac_lambda = kfac_lambda
        self.gamma = gamma
        self.A_factors: List[Optional[torch.Tensor]] = [None for _ in self.model.all_linear_layers()]
        self.G_factors: List[Optional[torch.Tensor]] = [None for _ in self.model.all_linear_layers()]
        self.anchors: List[Optional[torch.Tensor]] = [None for _ in self.model.all_linear_layers()]

    def _homog_weight(self, layer: LoRALinear) -> torch.Tensor:
        if layer.bias is not None:
            return torch.cat([layer.weight, layer.bias.unsqueeze(1)], dim=1)
        return layer.weight

    def fit_task(self, task: TaskSplit, epochs: int, batch_size: int, lr: float) -> Dict:
        X, y = task.X_train.to(self.device), task.y_train.to(self.device)
        loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
        opt = make_optimizer(self.model.parameters(), self.optimizer_name, lr)
        layers = self.model.all_linear_layers()

        self.model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                opt.zero_grad()
                loss = F.cross_entropy(self.model(xb), yb)
                if self.anchors[0] is not None:
                    pen = torch.tensor(0.0, device=self.device)
                    for layer, A_l, G_l, W_anc in zip(layers, self.A_factors, self.G_factors, self.anchors):
                        assert A_l is not None and G_l is not None and W_anc is not None
                        dW = self._homog_weight(layer) - W_anc
                        pen = pen + (dW * (G_l @ dW @ A_l)).sum()
                    loss = loss + 0.5 * self.kfac_lambda * pen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                opt.step()

        self.model.eval()
        A_acc = [
            torch.zeros(
                l.in_features + (1 if l.bias is not None else 0),
                l.in_features + (1 if l.bias is not None else 0),
                device=self.device,
            )
            for l in layers
        ]
        G_acc = [torch.zeros(l.out_features, l.out_features, device=self.device) for l in layers]
        n_total = 0

        layer_acts: List[Tuple[int, torch.Tensor]] = []
        layer_grads: List[torch.Tensor] = [torch.empty(0) for _ in layers]
        hooks = []

        for idx, layer in enumerate(layers):
            def make_fwd_hook(i, has_bias):
                def fwd_hook(_m, inp, _out):
                    a = inp[0].detach()
                    if has_bias:
                        a = torch.cat([a, torch.ones(a.shape[0], 1, device=a.device, dtype=a.dtype)], dim=1)
                    layer_acts.append((i, a))
                return fwd_hook

            def make_bwd_hook(i):
                def bwd_hook(_m, _gi, grad_out):
                    g = grad_out[0].detach() * grad_out[0].shape[0]
                    layer_grads[i] = g
                return bwd_hook

            hooks.append(layer.register_forward_hook(make_fwd_hook(idx, layer.bias is not None)))
            hooks.append(layer.register_full_backward_hook(make_bwd_hook(idx)))

        for xb, _ in loader:
            layer_acts.clear()
            self.model.zero_grad()
            logits = self.model(xb)
            sy = torch.distributions.Categorical(logits=logits).sample()
            F.cross_entropy(logits, sy).backward()
            bs = xb.shape[0]
            n_total += bs
            for i, a in layer_acts:
                A_acc[i] += a.T @ a
                g = layer_grads[i]
                G_acc[i] += g.T @ g

        for h in hooks:
            h.remove()

        for i, layer in enumerate(layers):
            A_est = A_acc[i] / max(1, n_total)
            G_est = G_acc[i] / max(1, n_total)
            if self.A_factors[i] is None:
                self.A_factors[i] = A_est
                self.G_factors[i] = G_est
            else:
                self.A_factors[i] = self.gamma * self.A_factors[i] + A_est
                self.G_factors[i] = self.gamma * self.G_factors[i] + G_est
            self.anchors[i] = self._homog_weight(layer).detach().clone()
        return {}

    def persistent_bytes(self) -> int:
        return bytes_of_tensors(*self.A_factors, *self.G_factors, *self.anchors)


class GPMLearner(BaseNeuralLearner):
    """
    Repaired GPM (v3): projects the realized post-step parameter update
    Delta_W = W_new - W_old onto the orthogonal complement of stored activation
    subspaces M (jointly over [weight, bias]). Guarantees exact orthogonality
    (A_past @ Delta_W^T == 0) under BOTH plain SGD and Adam!
    """

    name = "GPM"

    def __init__(
        self,
        model: SharedNet,
        device: torch.device,
        max_floats_per_task: int,
        energy_thresh: float = 0.97,
        optimizer_name: str = "sgd",
        weight_align: bool = False,
        name: str = "GPM",
    ):
        super().__init__(model, device, optimizer_name=optimizer_name, weight_align=weight_align)
        self.name = name
        self.max_floats_per_task = max_floats_per_task
        self.energy_thresh = energy_thresh
        self.basis: List[Optional[torch.Tensor]] = [None for _ in self.model.all_linear_layers()]

    def fit_task(self, task: TaskSplit, epochs: int, batch_size: int, lr: float) -> Dict:
        X, y = task.X_train.to(self.device), task.y_train.to(self.device)
        loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
        opt = make_optimizer(self.model.parameters(), self.optimizer_name, lr)
        layers = self.model.all_linear_layers()
        has_basis = any(m is not None for m in self.basis)

        self.model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                if has_basis:
                    old_params = [
                        (l.weight.detach().clone(), l.bias.detach().clone() if l.bias is not None else None)
                        for l in layers
                    ]
                opt.zero_grad()
                F.cross_entropy(self.model(xb), yb).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                opt.step()

                # Post-step parameter-delta projection: strictly preserves orthogonality under SGD & Adam
                if has_basis:
                    with torch.no_grad():
                        for layer, M, (w_old, b_old) in zip(layers, self.basis, old_params):
                            if M is None:
                                continue
                            dW = layer.weight.data - w_old
                            if layer.bias is not None and b_old is not None:
                                db = (layer.bias.data - b_old).unsqueeze(1)
                                D_aug = torch.cat([dW, db], dim=1)
                                D_proj = D_aug - (D_aug @ M) @ M.T
                                layer.weight.data.copy_(w_old + D_proj[:, :-1])
                                layer.bias.data.copy_(b_old + D_proj[:, -1])
                            else:
                                D_proj = dW - (dW @ M) @ M.T
                                layer.weight.data.copy_(w_old + D_proj)

        with torch.no_grad():
            self.model.eval()
            acts = self.model.augmented_layer_inputs(X[: min(len(X), 1024)])
            total_in = sum(a.shape[1] for a in acts)
            for idx, act in enumerate(acts):
                d_aug = act.shape[1]
                layer_cap = max(d_aug, int(self.max_floats_per_task * (d_aug / total_in)))
                max_cols = max(1, layer_cap // d_aug)

                R = act.T
                M = self.basis[idx]
                R_hat = (R - M @ (M.T @ R)) if M is not None else R
                U, S, _ = torch.linalg.svd(R_hat, full_matrices=False)
                s_sq = S ** 2
                tot_e = float((R * R).sum().item()) + 1e-12
                acc_e = tot_e - float(s_sq.sum().item())
                k_add = 0
                for v in s_sq.tolist():
                    if acc_e / tot_e >= self.energy_thresh or k_add >= max_cols:
                        break
                    acc_e += v
                    k_add += 1
                if k_add > 0:
                    U_new = U[:, :k_add]
                    if M is None:
                        self.basis[idx] = U_new.clone()
                    elif M.shape[1] < d_aug:
                        k_add = min(k_add, d_aug - M.shape[1])
                        U_new = U_new[:, :k_add]
                        U_new = U_new - M @ (M.T @ U_new)
                        U_new, _ = torch.linalg.qr(U_new)
                        self.basis[idx] = torch.cat([M, U_new], dim=1)
        return {}

    def persistent_bytes(self) -> int:
        return bytes_of_tensors(*self.basis)


class FRCLLearner(BaseNeuralLearner):
    name = "FRCL"

    def __init__(
        self,
        model: SharedNet,
        device: torch.device,
        inducing_per_task: int,
        kl_lambda: float = 0.5,
        prior_jitter: float = 1e-2,
        optimizer_name: str = "sgd",
    ):
        super().__init__(model, device, optimizer_name=optimizer_name)
        self.inducing_per_task = inducing_per_task
        self.kl_lambda = kl_lambda
        self.prior_jitter = prior_jitter
        self.memories: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def fit_task(self, task: TaskSplit, epochs: int, batch_size: int, lr: float) -> Dict:
        X, y = task.X_train.to(self.device), task.y_train.to(self.device)
        loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
        opt = make_optimizer(self.model.parameters(), self.optimizer_name, lr)

        self.model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                opt.zero_grad()
                loss = F.cross_entropy(self.model(xb), yb)
                if self.memories:
                    kl_sum = torch.tensor(0.0, device=self.device)
                    for Z_k, mu_Z, Lambda_Z in self.memories:
                        diff = self.model(Z_k) - mu_Z
                        kl_sum = kl_sum + 0.5 * (diff * (Lambda_Z @ diff)).sum() / Z_k.shape[0]
                    loss = loss + self.kl_lambda * kl_sum
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                opt.step()

        with torch.no_grad():
            self.model.eval()
            H = self.model.extract_features(X)
            U_h, _, _ = torch.linalg.svd(H, full_matrices=False)
            lev = (U_h[:, : min(32, U_h.shape[1])] ** 2).sum(dim=1)
            m = min(self.inducing_per_task, len(X))
            sel = torch.topk(lev, k=m).indices
            Z_k = X[sel].clone()
            H_Z = H[sel]

            scale = max(1.0, float(H_Z.shape[1]))
            K_ZZ = (H_Z @ H_Z.T) / scale + self.prior_jitter * torch.eye(m, device=self.device)
            K_ZX = (H_Z @ H.T) / scale
            K_ZZ_inv = torch.linalg.inv(K_ZZ)

            logits = self.model(X)
            probs = F.softmax(logits, dim=-1)
            w_laplace = (probs * (1.0 - probs)).mean(dim=-1) / max(1, len(X))
            A = K_ZZ_inv @ K_ZX
            Lambda_Z = K_ZZ_inv + (A * w_laplace.unsqueeze(0)) @ A.T
            Lambda_Z = 0.5 * (Lambda_Z + Lambda_Z.T)
            mu_Z = self.model(Z_k).detach().clone()
            self.memories.append((Z_k, mu_Z, Lambda_Z))
        return {}

    def persistent_bytes(self) -> int:
        return sum(bytes_of_tensors(z, mu, lam) for z, mu, lam in self.memories)


class SequentialLoRALearner(BaseNeuralLearner):
    name = "Seq-LoRA"

    def __init__(
        self,
        base_state: Dict[str, torch.Tensor],
        in_dim: int,
        hidden_dims: List[int],
        num_classes: int,
        device: torch.device,
        lora_rank: int,
        optimizer_name: str = "sgd",
    ):
        model = SharedNet(in_dim, hidden_dims, num_classes, lora_rank=lora_rank).to(device)
        model.load_state_dict(base_state, strict=False)
        super().__init__(model, device, optimizer_name=optimizer_name)

    def fit_task(self, task: TaskSplit, epochs: int, batch_size: int, lr: float) -> Dict:
        X, y = task.X_train.to(self.device), task.y_train.to(self.device)
        loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        opt = make_optimizer(trainable, self.optimizer_name, lr)
        self.model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                opt.zero_grad()
                F.cross_entropy(self.model(xb), yb).backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=5.0)
                opt.step()
        return {}

    def persistent_bytes(self) -> int:
        return sum(bytes_of_tensors(p) for p in self.model.parameters() if p.requires_grad)


class OLoRALearner(BaseNeuralLearner):
    name = "O-LoRA"

    def __init__(
        self,
        base_state: Dict[str, torch.Tensor],
        in_dim: int,
        hidden_dims: List[int],
        num_classes: int,
        device: torch.device,
        lora_rank: int,
        ortho_lambda: float = 0.5,
        optimizer_name: str = "sgd",
    ):
        model = SharedNet(in_dim, hidden_dims, num_classes, lora_rank=lora_rank).to(device)
        model.load_state_dict(base_state, strict=False)
        super().__init__(model, device, optimizer_name=optimizer_name)
        self.ortho_lambda = ortho_lambda
        self.past_A: List[List[torch.Tensor]] = [[] for _ in self.model.all_linear_layers()]

    def fit_task(self, task: TaskSplit, epochs: int, batch_size: int, lr: float) -> Dict:
        X, y = task.X_train.to(self.device), task.y_train.to(self.device)
        loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
        layers = self.model.all_linear_layers()

        with torch.no_grad():
            for layer in layers:
                assert layer.lora_A is not None and layer.lora_B is not None
                nn.init.kaiming_uniform_(layer.lora_A, a=math.sqrt(5))
                layer.lora_B.zero_()

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        opt = make_optimizer(trainable, self.optimizer_name, lr)
        self.model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                opt.zero_grad()
                loss = F.cross_entropy(self.model(xb), yb)
                ortho_pen = torch.tensor(0.0, device=self.device)
                for l_idx, layer in enumerate(layers):
                    if self.past_A[l_idx]:
                        assert layer.lora_A is not None
                        for A_prev in self.past_A[l_idx]:
                            ortho_pen = ortho_pen + ((layer.lora_A @ A_prev.T) ** 2).sum()
                loss = loss + self.ortho_lambda * ortho_pen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=5.0)
                opt.step()

        with torch.no_grad():
            for l_idx, layer in enumerate(layers):
                assert layer.lora_A is not None and layer.lora_B is not None
                layer.weight.add_((layer.lora_B @ layer.lora_A) * layer.scaling)
                self.past_A[l_idx].append(layer.lora_A.detach().clone())
                layer.lora_B.zero_()
        return {}

    def persistent_bytes(self) -> int:
        past_bytes = sum(bytes_of_tensors(a) for group in self.past_A for a in group)
        curr_bytes = sum(bytes_of_tensors(p) for p in self.model.parameters() if p.requires_grad)
        return past_bytes + curr_bytes


# =============================================================================
# 5. Metrics, Evaluation Loop, Zero-Leakage Validation Tuner & Stats
# =============================================================================
def run_joint_mtl(
    tasks: List[TaskSplit],
    base_model: SharedNet,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    optimizer_name: str = "sgd",
) -> Tuple[List[float], List[float]]:
    model = copy.deepcopy(base_model).to(device)
    X_all = torch.cat([t.X_train for t in tasks], dim=0).to(device)
    y_all = torch.cat([t.y_train for t in tasks], dim=0).to(device)
    loader = DataLoader(TensorDataset(X_all, y_all), batch_size=batch_size, shuffle=True)
    opt = make_optimizer(model.parameters(), optimizer_name, lr)
    model.train()
    for _ in range(epochs * 2):
        for xb, yb in loader:
            opt.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
    model.eval()
    cil, til = [], []
    with torch.no_grad():
        for t in tasks:
            logits = model(t.X_test.to(device))
            yt = t.y_test.to(device)
            cil.append(float((logits.argmax(dim=-1) == yt).float().mean().item()))
            if len(t.active_classes) < logits.shape[1]:
                mask = torch.full_like(logits, -1e9)
                mask[:, t.active_classes] = logits[:, t.active_classes]
                til.append(float((mask.argmax(dim=-1) == yt).float().mean().item()))
            else:
                til.append(cil[-1])
    return cil, til


def compute_cl_metrics(R: np.ndarray, R0: np.ndarray, R_mtl: np.ndarray) -> Dict[str, float]:
    T = R.shape[0]
    acc = float(np.mean(R[T - 1, :]))
    if T > 1:
        bwt_terms = [R[T - 1, k] - R[k, k] for k in range(T - 1)]
        bwt = float(np.mean(bwt_terms))
        bwt_pos = float(np.mean([max(0.0, v) for v in bwt_terms]))
        forgetting = float(np.mean([np.max(R[k:T - 1, k]) - R[T - 1, k] for k in range(T - 1)]))
        fwt = float(np.mean([R[k - 1, k] - R0[k] for k in range(1, T)]))
    else:
        bwt = bwt_pos = forgetting = fwt = 0.0
    intransigence = float(np.mean([R_mtl[k] - R[k, k] for k in range(T)]))
    return {
        "ACC": acc,
        "BWT": bwt,
        "BWT_pos": bwt_pos,
        "Forgetting": forgetting,
        "FWT": fwt,
        "Intransigence": intransigence,
    }


def make_leakage_free_val_stream(tasks: List[TaskSplit], n_val_tasks: int = 3) -> List[TaskSplit]:
    """
    Creates an internal train/val split from X_train of the first 3 tasks.
    NEVER touches X_test, eliminating test-set leakage during hyperparameter tuning.
    """
    val_stream: List[TaskSplit] = []
    for t in tasks[: min(n_val_tasks, len(tasks))]:
        n = t.X_train.shape[0]
        vm = (torch.arange(n) % 5) == 0  # deterministic 20% internal validation slice
        val_stream.append(
            TaskSplit(
                task_id=t.task_id,
                X_train=t.X_train[~vm].clone(),
                y_train=t.y_train[~vm].clone(),
                X_test=t.X_train[vm].clone(),   # evaluated strictly on internal val slice!
                y_test=t.y_train[vm].clone(),
                active_classes=t.active_classes,
            )
        )
    return val_stream


def tune_method_on_val_stream(
    builder_fn: Callable[[Dict[str, Any]], Any],
    param_grid: List[Dict[str, Any]],
    val_stream: List[TaskSplit],
    epochs: int,
    batch_size: int,
    seed: int,
) -> Dict[str, Any]:
    if len(param_grid) <= 1:
        return param_grid[0]
    best_cfg, best_score = param_grid[0], -1.0
    tune_epochs = max(2, epochs // 2)
    for cfg in param_grid:
        set_seed(seed)
        learner = builder_fn(cfg)
        for tk in val_stream:
            learner.fit_task(tk, epochs=tune_epochs, batch_size=batch_size, lr=cfg["lr"])
        accs = [learner.evaluate(tk.X_test, tk.y_test, tk.active_classes)[0] for tk in val_stream]
        score = float(np.mean(accs))
        if score > best_score:
            best_score, best_cfg = score, cfg
    return best_cfg


def evaluate_learner(
    learner,
    tasks: List[TaskSplit],
    mtl_cil: List[float],
    mtl_til: List[float],
    epochs: int,
    batch_size: int,
    lr: float,
) -> Dict:
    T = len(tasks)
    R_cil = np.zeros((T, T), dtype=np.float64)
    R_til = np.zeros((T, T), dtype=np.float64)
    R0_cil = np.zeros(T, dtype=np.float64)
    R0_til = np.zeros(T, dtype=np.float64)

    for k, tk in enumerate(tasks):
        c0, t0, _ = learner.evaluate(tk.X_test, tk.y_test, tk.active_classes)
        R0_cil[k], R0_til[k] = c0, t0

    t0_wall = time.perf_counter()
    audits_all: List[Dict] = []
    fit_logs: List[Dict] = []

    for t, task_t in enumerate(tasks):
        log = learner.fit_task(task_t, epochs=epochs, batch_size=batch_size, lr=lr)
        fit_logs.append(log)
        for k, tk in enumerate(tasks):
            c_acc, t_acc, _ = learner.evaluate(tk.X_test, tk.y_test, tk.active_classes)
            R_cil[t, k], R_til[t, k] = c_acc, t_acc
        if t > 0 and hasattr(learner, "audit_theorem_bounds"):
            audits = learner.audit_theorem_bounds(tasks[: t + 1])
            for a in audits:
                a["after_task_T"] = t
            audits_all.extend(audits)

    elapsed = time.perf_counter() - t0_wall
    diag: Dict[str, Optional[float]] = {}
    if audits_all:
        cond_dir = [a["cond_tightness_dir"] for a in audits_all if not math.isnan(a["cond_tightness_dir"])]
        cond_val = [a["cond_tightness_val"] for a in audits_all if not math.isnan(a["cond_tightness_val"])]
        cond_pop = [a["cond_tightness_pop"] for a in audits_all if not math.isnan(a["cond_tightness_pop"])]
        diag = {
            "ellipsoid_sat_rate": float(np.mean([a["ellipsoid_satisfied"] for a in audits_all])),
            "mean_in_probe_q": float(np.mean([a["in_probe_q"] for a in audits_all])),
            "dir_bound_hold_rate": float(np.mean([a["dir_bound_holds"] for a in audits_all])),
            "mean_dir_signed_gap": float(np.mean([a["dir_signed_gap"] for a in audits_all])),
            "cond_tightness_dir": float(np.mean(cond_dir)) if cond_dir else None,
            "cond_tightness_dir_n": len(cond_dir),
            "val_bound_hold_rate": float(np.mean([a["val_bound_holds"] for a in audits_all])),
            "pop_bound_hold_rate": float(np.mean([a["pop_bound_holds"] for a in audits_all])),
            "mean_val_signed_gap": float(np.mean([a["val_signed_gap"] for a in audits_all])),
            "mean_pop_signed_gap": float(np.mean([a["pop_signed_gap"] for a in audits_all])),
            "cond_tightness_val": float(np.mean(cond_val)) if cond_val else None,
            "cond_tightness_val_n": len(cond_val),
            "cond_tightness_pop": float(np.mean(cond_pop)) if cond_pop else None,
            "cond_tightness_pop_n": len(cond_pop),
            "mean_tau_k": float(np.mean([a.get("tau_k", 0.0) for a in audits_all])),
            "max_alpha_observed": float(max(lg.get("max_alpha", 0.0) for lg in fit_logs)),
            "mean_probes_used": float(np.mean([lg.get("num_probes", 0.0) for lg in fit_logs])),
            "mean_dykstra_iters": float(np.mean([lg.get("mean_dykstra_iters", 0.0) for lg in fit_logs])),
            "stall_expansions": int(sum(lg.get("stall_expansions", 0) for lg in fit_logs)),
        }

    return {
        "method": learner.name,
        "iso_compliant": getattr(learner, "iso_compliant", True),
        "CIL": compute_cl_metrics(R_cil, R0_cil, np.array(mtl_cil)),
        "TIL": compute_cl_metrics(R_til, R0_til, np.array(mtl_til)),
        "prior_kb_once": (learner.prior_bytes() / 1024.0) if hasattr(learner, "prior_bytes") else 0.0,
        "episodic_kb_per_task": (
            (learner.episodic_bytes() / 1024.0) / T
            if hasattr(learner, "episodic_bytes")
            else (learner.persistent_bytes() / 1024.0) / T
        ),
        "persistent_kb_per_task": (learner.persistent_bytes() / 1024.0) / T,
        "wall_time_s": elapsed,
        "theorem_diagnostics": diag,
        "R_cil": R_cil.tolist(),
    }


def bootstrap_ci_95(values: List[float], n_resamples: int = 10000, seed: int = 0) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean_v = float(arr.mean())
    if len(arr) < 2:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean_v, float(lo), float(hi)


def paired_wilcoxon_pvalue(a: List[float], b: List[float]) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return 1.0
    if HAS_SCIPY:
        return float(scipy_wilcoxon(nz).pvalue)
    n = len(nz)
    ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
    obs_w = min(float(ranks[nz > 0].sum()), float(ranks[nz < 0].sum()))
    if n <= 16:
        count = 0
        total = 1 << n
        for mask in range(total):
            w_pos = sum(ranks[i] for i in range(n) if (mask >> i) & 1)
            if min(w_pos, ranks.sum() - w_pos) <= obs_w + 1e-9:
                count += 1
        return float(count / total)
    mu = n * (n + 1) / 4.0
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (obs_w - mu) / max(sigma, 1e-9)
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[name] = running_max
    return adj


# =============================================================================
# 6. Runner Modes: Main, Ablations A-E, Concept Drift, Multi-Seed Sweep
# =============================================================================
def build_suite(args: argparse.Namespace, device: torch.device, seed: int, ordering_id: int = 0):
    if args.benchmark == "permuted_mnist":
        tasks, aux_data, in_dim, num_classes = build_permuted_mnist(
            args.num_tasks, seed, ordering_id, args.data_dir, args.synthetic,
            args.max_train_per_task, args.max_test_per_task,
        )
        hidden_dims = [256, 256] if args.synthetic else [512, 512]
        use_linear_exact = False
    else:
        tasks, aux_data, in_dim, num_classes = build_split_cifar100(
            args.num_tasks, args.aux_classes, seed, ordering_id, args.data_dir,
            args.backbone, device, args.synthetic, args.max_train_per_task, args.max_test_per_task,
        )
        hidden_dims = [] if args.arch == "linear" else [256]
        use_linear_exact = args.arch == "linear"
    return tasks, aux_data, in_dim, num_classes, hidden_dims, use_linear_exact


def run_main_comparison(args: argparse.Namespace, device: torch.device, seed: int, ordering_id: int = 0) -> Dict:
    set_seed(seed)
    tasks, aux_data, in_dim, num_classes, hidden_dims, use_linear_exact = build_suite(
        args, device, seed, ordering_id
    )
    opt_name = args.optimizer
    base_lr = args.lr if args.lr is not None else (0.01 if opt_name == "sgd" else 1e-3)

    raw_net = SharedNet(in_dim, hidden_dims, num_classes).to(device)
    pretrained_state = pretrain_base_network(raw_net, aux_data, device, epochs=6, batch_size=args.batch_size)
    base_net = SharedNet(in_dim, hidden_dims, num_classes).to(device)
    base_net.load_state_dict(pretrained_state)
    layer_shapes = [(l.in_features, l.out_features) for l in base_net.all_linear_layers()]

    accountant = IsoMemoryAccountant(args.memory_budget_kb, args.num_tasks)
    max_sub = min(args.max_subspace, in_dim)
    prior_r = min(args.prior_rank, max_sub)
    ood_budget_cols = max(0, max_sub - prior_r)
    exact_probe_cap = accountant.max_dpcocl_compressed_probes(
        in_dim, num_classes, max_sub, online_ood_cols=ood_budget_cols
    )
    nl_probe_cap = accountant.max_dpcocl_nonlinear_probes(in_dim, num_classes, max_cap=64)
    frcl_cap = accountant.max_frcl_inducing(in_dim, num_classes)
    gpm_cap = accountant.max_gpm_floats_per_task()
    lora_rank = accountant.match_lora_rank(layer_shapes)
    olora_rank = max(1, lora_rank // max(1, args.num_tasks))

    mtl_cil, mtl_til = run_joint_mtl(
        tasks, base_net, device, args.epochs, args.batch_size, base_lr, optimizer_name=opt_name
    )

    U_prior, f0_w, f0_b, n_disjoint = build_disjoint_canonical_prior(
        aux_data, args.prior_observers, prior_r, num_classes, device, seed
    )

    tune = args.tune_baselines
    val_stream = make_leakage_free_val_stream(tasks, n_val_tasks=args.val_tasks) if tune else []
    is_cil = len(tasks[0].active_classes) < num_classes
    wa_modes = (
        [False, True]
        if (args.cil_calib == "both" and is_cil)
        else ([True] if (args.cil_calib == "weight_align" and is_cil) else [False])
    )

    specs: List[Tuple[str, Callable[[Dict[str, Any]], Any], List[Dict[str, Any]]]] = []
    if use_linear_exact:
        dp_grid = [{"lr": v} for v in ([0.15, 0.35, 0.6] if tune else [args.dpcocl_lr])]
        for use_wa in wa_modes:
            tag = "DP-COCL+WN" if use_wa else "DP-COCL(N>0)"
            specs.append((
                tag,
                lambda cfg, wa=use_wa, nm=tag: DPCOCLExactLearner(
                    in_dim, num_classes, device, exact_probe_cap, U_init=U_prior,
                    f0_weight=f0_w, f0_bias=f0_b, slack_eps=args.slack_eps,
                    project_every=args.project_every, max_total_subspace=max_sub,
                    weight_align=wa, name=nm,
                ),
                dp_grid,
            ))
        # Cold-start N=0 keeps online U inside strict 64 KB/task total budget
        n0_sub = min(64, in_dim)
        n0_probe_cap = accountant.max_dpcocl_compressed_probes(
            in_dim, num_classes, n0_sub, online_ood_cols=n0_sub
        )
        specs.append((
            "DP-COCL(N=0)",
            lambda cfg: DPCOCLExactLearner(
                in_dim, num_classes, device, n0_probe_cap, U_init=None,
                slack_eps=args.slack_eps, project_every=args.project_every,
                max_total_subspace=n0_sub, weight_align=False, name="DP-COCL(N=0)",
            ),
            dp_grid,
        ))
    else:
        if tune:
            if opt_name == "sgd":
                nl_grid = [
                    {"lr": base_lr, "al_mu": m, "gamma": g}
                    for m in (2.0, 5.0, 10.0)
                    for g in (2.5, 4.0, 6.0)
                ]
            else:
                nl_grid = [
                    {"lr": base_lr, "al_mu": m, "gamma": g}
                    for m in (1.0, 5.0, 10.0)
                    for g in (1.5, 3.0, 5.0)
                ]
        else:
            nl_grid = [{"lr": base_lr, "al_mu": 5.0, "gamma": 4.0 if opt_name == "sgd" else 2.5}]

        for use_wa in wa_modes:
            tag = "DP-COCL-NL+WN" if use_wa else "DP-COCL-NL"
            specs.append((
                tag,
                lambda cfg, wa=use_wa, nm=tag: DPCOCLNonlinearALLearner(
                    base_net, num_classes, device, nl_probe_cap, slack_eps=args.slack_eps,
                    al_mu=cfg["al_mu"], grad_ratio_gamma=cfg["gamma"],
                    trust_region_lambda=args.trust_region_lambda,
                    grad_floor=args.grad_floor, weight_align=wa,
                    optimizer_name=opt_name, name=nm,
                ),
                nl_grid,
            ))

    specs.extend([
        (
            "SeqFT",
            lambda cfg: SeqFTLearner(base_net, device, optimizer_name=opt_name),
            [{"lr": base_lr}],
        ),
        (
            "Online-EWC*",
            lambda cfg: OnlineEWCLearner(
                base_net, device, ewc_lambda=cfg["lam"], optimizer_name=opt_name
            ),
            [{"lr": base_lr, "lam": v} for v in ([50.0, 500.0, 5000.0] if tune else [500.0])],
        ),
        (
            "KFAC-EWC*",
            lambda cfg: KFACEWCLearner(
                base_net, device, kfac_lambda=cfg["lam"], optimizer_name=opt_name
            ),
            [{"lr": base_lr, "lam": v} for v in ([1.0, 10.0, 100.0] if tune else [10.0])],
        ),
        (
            "GPM",
            lambda cfg: GPMLearner(
                base_net, device, max_floats_per_task=gpm_cap,
                energy_thresh=cfg["eth"], optimizer_name=opt_name, weight_align=False, name="GPM",
            ),
            [{"lr": base_lr, "eth": v} for v in ([0.95, 0.97, 0.99] if tune else [0.97])],
        ),
        (
            "FRCL",
            lambda cfg: FRCLLearner(
                base_net, device, inducing_per_task=frcl_cap,
                kl_lambda=cfg["lam"], optimizer_name=opt_name,
            ),
            [{"lr": base_lr, "lam": v} for v in ([0.1, 0.5, 2.0] if tune else [0.5])],
        ),
        (
            "Seq-LoRA",
            lambda cfg: SequentialLoRALearner(
                pretrained_state, in_dim, hidden_dims, num_classes, device, lora_rank,
                optimizer_name=opt_name,
            ),
            [{"lr": base_lr}],
        ),
        (
            "O-LoRA",
            lambda cfg: OLoRALearner(
                pretrained_state, in_dim, hidden_dims, num_classes, device, olora_rank,
                ortho_lambda=cfg["lam"], optimizer_name=opt_name,
            ),
            [{"lr": base_lr, "lam": v} for v in ([0.1, 0.5, 2.0] if tune else [0.5])],
        ),
    ])

    if is_cil and (True in wa_modes):
        specs.append((
            "GPM+WN",
            lambda cfg: GPMLearner(
                base_net, device, max_floats_per_task=gpm_cap,
                energy_thresh=cfg["eth"], optimizer_name=opt_name, weight_align=True, name="GPM+WN",
            ),
            [{"lr": base_lr, "eth": v} for v in ([0.95, 0.97, 0.99] if tune else [0.97])],
        ))

    results = []
    for _name, fn, grid in specs:
        best_cfg = (
            tune_method_on_val_stream(fn, grid, val_stream, args.epochs, args.batch_size, seed)
            if tune
            else grid[0]
        )
        set_seed(seed)
        learner = fn(best_cfg)
        res = evaluate_learner(learner, tasks, mtl_cil, mtl_til, args.epochs, args.batch_size, best_cfg["lr"])
        res["selected_config"] = best_cfg
        results.append(res)

    return {
        "optimizer": opt_name,
        "base_lr": base_lr,
        "tuned_on_val": tune,
        "val_tasks": args.val_tasks if tune else 0,
        "trust_region_lambda": args.trust_region_lambda,
        "n_disjoint_prior_observers": n_disjoint,
        "iso_plan": {
            "exact_probe_cap": exact_probe_cap,
            "nl_probe_cap": nl_probe_cap,
            "frcl_cap": frcl_cap,
            "gpm_cap": gpm_cap,
            "lora_rank": lora_rank,
            "olora_rank": olora_rank,
        },
        "joint_mtl": {"cil_acc": float(np.mean(mtl_cil)), "til_acc": float(np.mean(mtl_til))},
        "results": results,
    }


def run_ablations(args: argparse.Namespace, device: torch.device) -> Dict:
    set_seed(args.seed)
    tasks, aux_data, in_dim, num_classes = build_split_cifar100(
        args.num_tasks, args.aux_classes, args.seed, 0, args.data_dir,
        args.backbone, device, args.synthetic, args.max_train_per_task, args.max_test_per_task,
    )
    linear_base = SharedNet(in_dim, [], num_classes).to(device)
    mtl_cil, mtl_til = run_joint_mtl(tasks, linear_base, device, args.epochs, args.batch_size, 1e-3, "adam")
    accountant = IsoMemoryAccountant(args.memory_budget_kb, args.num_tasks)
    max_sub = min(64, in_dim)
    probe_cap = accountant.max_dpcocl_compressed_probes(in_dim, num_classes, max_sub)
    U_prior, f0_w, f0_b, _ = build_disjoint_canonical_prior(
        aux_data, args.prior_observers, min(32, probe_cap), num_classes, device, args.seed
    )

    out: Dict = {"A_probes": [], "B_geometry": [], "C_expansion": [], "D_scaling": {}, "E_kernel_drift": []}

    for pm in ("maxvol", "random", "kmeans", "leverage"):
        set_seed(args.seed)
        l = DPCOCLExactLearner(
            in_dim, num_classes, device, probe_cap, U_init=U_prior,
            f0_weight=f0_w, f0_bias=f0_b, slack_eps=args.slack_eps,
            probe_method=pm, project_every=args.project_every,
            max_total_subspace=max_sub, name=f"probe:{pm}",
        )
        out["A_probes"].append(evaluate_learner(l, tasks, mtl_cil, mtl_til, args.epochs, args.batch_size, args.dpcocl_lr))

    for cm, eps in (("ellipsoid", args.slack_eps), ("equality", 0.0), ("l2_penalty", 0.0)):
        set_seed(args.seed)
        l = DPCOCLExactLearner(
            in_dim, num_classes, device, probe_cap, U_init=U_prior,
            f0_weight=f0_w, f0_bias=f0_b, slack_eps=eps,
            constraint_mode=cm, project_every=args.project_every,
            max_total_subspace=max_sub, name=f"geom:{cm}",
        )
        out["B_geometry"].append(evaluate_learner(l, tasks, mtl_cil, mtl_til, args.epochs, args.batch_size, args.dpcocl_lr))

    for exp_flag in (True, False):
        set_seed(args.seed)
        l = DPCOCLExactLearner(
            in_dim, num_classes, device, probe_cap, U_init=U_prior,
            f0_weight=f0_w, f0_bias=f0_b, slack_eps=args.slack_eps,
            allow_expansion=exp_flag, project_every=args.project_every,
            max_total_subspace=max_sub, name=f"expand:{exp_flag}",
        )
        out["C_expansion"].append(evaluate_learner(l, tasks, mtl_cil, mtl_til, args.epochs, args.batch_size, args.dpcocl_lr))

    # Ablation D: Disjoint N-observer concentration curve
    eval_obs_vecs = []
    for tk in tasks:
        W = nn.Parameter(torch.zeros(in_dim, num_classes, device=device))
        opt = torch.optim.SGD([W], lr=0.2, weight_decay=1e-3)
        Xt, yt = tk.X_train.to(device), tk.y_train.to(device)
        for _ in range(30):
            opt.zero_grad()
            F.cross_entropy(Xt @ W, yt).backward()
            opt.step()
        eval_obs_vecs.append(W.detach()[:, tk.active_classes])
    W_eval = torch.cat(eval_obs_vecs, dim=1)

    n_grid = [2, 4, 6, 8, 10]
    residuals = []
    for n_obs in n_grid:
        U_n, f0_n, _, actual_n = build_disjoint_canonical_prior(
            aux_data, n_obs, 16, num_classes, device, args.seed, supplement_pca=False
        )
        if U_n is None or f0_n is None:
            continue
        centered = W_eval - f0_n[:, :1]
        proj = U_n @ (U_n.T @ centered)
        res_energy = float(((centered - proj) ** 2).sum(dim=0).mean().item())
        residuals.append({"N_requested": n_obs, "N_actual": actual_n, "ood_residual_energy": res_energy})

    if len(residuals) >= 3:
        xs = np.log([r["N_actual"] for r in residuals])
        tail_est = min(r["ood_residual_energy"] for r in residuals) * 0.95
        ys = np.log([max(1e-6, r["ood_residual_energy"] - tail_est) for r in residuals])
        slope = float(np.polyfit(xs, ys, 1)[0])
    else:
        slope = float("nan")
    out["D_scaling"] = {"points": residuals, "empirical_loglog_slope": slope}

    # Ablation E: Tangent-JVP vs Nonlinear Rockafellar-Wets AL on shared-label domain stream
    dom_tasks, aux_domains, d_in_e, c_e = build_shared_domain_stream(num_tasks=4, num_aux_domains=24, seed=args.seed)
    mlp_base = SharedNet(d_in_e, [64], c_e).to(device)
    X_pre = torch.cat([d[0] for d in aux_domains[:8]], dim=0).to(device)
    y_pre = torch.cat([d[1] for d in aux_domains[:8]], dim=0).to(device)
    pre_loader = DataLoader(TensorDataset(X_pre, y_pre), batch_size=128, shuffle=True)
    opt_pre = torch.optim.Adam(mlp_base.parameters(), lr=3e-3)
    mlp_base.train()
    for _ in range(8):
        for xb, yb in pre_loader:
            opt_pre.zero_grad()
            F.cross_entropy(mlp_base(xb), yb).backward()
            opt_pre.step()

    mtl_e_cil, mtl_e_til = run_joint_mtl(dom_tasks, mlp_base, device, args.epochs, args.batch_size, 3e-3, "adam")

    p_names = [n for n, _ in mlp_base.named_parameters()]
    p_shapes = [p.shape for _, p in mlp_base.named_parameters()]
    flat_deltas = []
    for Xa, ya in aux_domains[8:]:
        m_copy = copy.deepcopy(mlp_base).to(device)
        opt_d = torch.optim.SGD(m_copy.parameters(), lr=5e-2)
        Xa_d, ya_d = Xa.to(device), ya.to(device)
        for _ in range(15):
            opt_d.zero_grad()
            F.cross_entropy(m_copy(Xa_d), ya_d).backward()
            opt_d.step()
        delta = torch.cat(
            [(p.detach() - p0.detach()).reshape(-1) for p, p0 in zip(m_copy.parameters(), mlp_base.parameters())]
        )
        flat_deltas.append(delta)

    D_mat = torch.stack(flat_deltas, dim=1)
    U_tan, _, _ = torch.linalg.svd(D_mat, full_matrices=False)
    r_eff = U_tan.shape[1]
    basis_tangents: Dict[str, torch.Tensor] = {}
    offset = 0
    for name, shape in zip(p_names, p_shapes):
        sz = int(np.prod(shape))
        basis_tangents[name] = U_tan[offset:offset + sz, :r_eff].T.reshape(r_eff, *shape).contiguous()
        offset += sz

    set_seed(args.seed)
    jvp_learner = UniversalLoRAJVPLearner(
        mlp_base, basis_tangents, c_e, device, max_probes_per_task=r_eff, slack_eps=args.slack_eps
    )
    out["E_kernel_drift"].append(
        evaluate_learner(jvp_learner, dom_tasks, mtl_e_cil, mtl_e_til, args.epochs, args.batch_size, 0.25)
    )

    set_seed(args.seed)
    nl_learner = DPCOCLNonlinearALLearner(
        mlp_base, c_e, device, max_probes_per_task=16, slack_eps=args.slack_eps, optimizer_name="adam"
    )
    out["E_kernel_drift"].append(
        evaluate_learner(nl_learner, dom_tasks, mtl_e_cil, mtl_e_til, args.epochs, args.batch_size, 2e-3)
    )
    return out


def run_concept_drift_test(args: argparse.Namespace, device: torch.device) -> Dict:
    set_seed(args.seed)
    tasks, aux_data, in_dim, num_classes = build_split_cifar100(
        4, args.aux_classes, args.seed, 0, args.data_dir,
        args.backbone, device, args.synthetic, args.max_train_per_task, args.max_test_per_task,
    )
    t0 = tasks[0]
    y_flip_tr = t0.y_train.clone()
    y_flip_te = t0.y_test.clone()
    cls = t0.active_classes
    n_swap_cls = max(2, int(round(0.30 * len(cls))))
    swap_cls = cls[:n_swap_cls]
    drift_map = {swap_cls[i]: swap_cls[(i + 1) % n_swap_cls] for i in range(n_swap_cls)}
    for y_vec in (y_flip_tr, y_flip_te):
        for i in range(len(y_vec)):
            c_val = int(y_vec[i])
            if c_val in drift_map:
                y_vec[i] = drift_map[c_val]

    drift_tasks = [
        t0,
        TaskSplit(1, t0.X_train.clone(), y_flip_tr, t0.X_test.clone(), y_flip_te, t0.active_classes),
    ]
    accountant = IsoMemoryAccountant(args.memory_budget_kb, 2)
    max_sub = min(64, in_dim)
    probe_cap = accountant.max_dpcocl_compressed_probes(in_dim, num_classes, max_sub)
    U_prior, f0_w, f0_b, _ = build_disjoint_canonical_prior(
        aux_data, args.prior_observers, min(32, probe_cap), num_classes, device, args.seed
    )

    sweep = []
    for eps_k in (0.0, 0.05, 0.2, 0.5, 1.5, 4.0):
        set_seed(args.seed)
        l = DPCOCLExactLearner(
            in_dim, num_classes, device, probe_cap, U_init=U_prior,
            f0_weight=f0_w, f0_bias=f0_b, slack_eps=eps_k,
            project_every=args.project_every, max_total_subspace=max_sub, name=f"eps={eps_k}",
        )
        l.fit_task(drift_tasks[0], args.epochs, args.batch_size, args.dpcocl_lr)
        t0_before, _, _ = l.evaluate(drift_tasks[0].X_test, drift_tasks[0].y_test, drift_tasks[0].active_classes)
        l.fit_task(drift_tasks[1], args.epochs, args.batch_size, args.dpcocl_lr)
        t0_after, _, _ = l.evaluate(drift_tasks[0].X_test, drift_tasks[0].y_test, drift_tasks[0].active_classes)
        t1_after, _, _ = l.evaluate(drift_tasks[1].X_test, drift_tasks[1].y_test, drift_tasks[1].active_classes)
        sweep.append({
            "slack_eps": eps_k,
            "task0_before": t0_before,
            "task0_after": t0_after,
            "task1_after_30pct_flip": t1_after,
            "stability_drop": t0_before - t0_after,
        })
    return {"concept_drift_sweep": sweep}


def run_statistical_sweep(args: argparse.Namespace, device: torch.device) -> Dict:
    per_method_acc: Dict[str, List[float]] = {}
    per_method_bwt: Dict[str, List[float]] = {}

    for o_id in range(args.num_orderings):
        for s_idx in range(args.num_seeds):
            run_seed = args.seed + 100 * o_id + s_idx
            run_out = run_main_comparison(args, device, seed=run_seed, ordering_id=o_id)
            for res in run_out["results"]:
                m = res["method"]
                per_method_acc.setdefault(m, []).append(res["CIL"]["ACC"])
                per_method_bwt.setdefault(m, []).append(res["CIL"]["BWT"])

    ref_name = next((m for m in per_method_acc if m.startswith("DP-COCL")), list(per_method_acc.keys())[0])
    raw_p = {
        m: paired_wilcoxon_pvalue(per_method_acc[ref_name], vals)
        for m, vals in per_method_acc.items()
        if m != ref_name
    }
    adj_p = holm_bonferroni(raw_p)

    summary = {}
    for m, accs in per_method_acc.items():
        am, alo, ahi = bootstrap_ci_95(accs, n_resamples=10000, seed=args.seed)
        bm, blo, bhi = bootstrap_ci_95(per_method_bwt[m], n_resamples=10000, seed=args.seed)
        summary[m] = {
            "n_runs": len(accs),
            "ACC_mean_ci95": [am, alo, ahi],
            "BWT_mean_ci95": [bm, blo, bhi],
            "wilcoxon_p_holm_vs_dpcocl": adj_p.get(m, None),
        }
    return {"reference_method": ref_name, "statistical_summary": summary}


# =============================================================================
# 7. CLI Entry Point & Decomposed Reporting
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v3 Optimizer-Parity Iso-Memory Benchmark Suite for DP-COCL")
    p.add_argument("--mode", type=str, default="main", choices=["main", "ablations", "concept_drift", "sweep"])
    p.add_argument("--benchmark", type=str, default="split_cifar100", choices=["permuted_mnist", "split_cifar100"])
    p.add_argument("--arch", type=str, default="linear", choices=["linear", "mlp"])
    p.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adam"])
    p.add_argument("--num_tasks", type=int, default=8)
    p.add_argument("--aux_classes", type=int, default=20)
    p.add_argument("--prior_observers", type=int, default=10)
    p.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "vit_b_16"])
    p.add_argument("--memory_budget_kb", type=float, default=64.0)
    p.add_argument("--max_subspace", type=int, default=54)
    p.add_argument("--prior_rank", type=int, default=44)
    p.add_argument("--cil_calib", type=str, default="both", choices=["none", "weight_align", "both"])
    p.add_argument("--val_tasks", type=int, default=4, help="Symmetric internal val-tuning horizon across all methods")
    p.add_argument("--trust_region_lambda", type=float, default=1e-3, help="Backbone trust-region weight for DP-COCL-NL")
    p.add_argument("--grad_floor", type=float, default=0.5, help="Converged-CE floor for dual-gradient ratio clipping")
    p.add_argument("--slack_eps", type=float, default=0.02)
    p.add_argument("--project_every", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=None, help="Defaults to 0.01 (sgd) or 1e-3 (adam)")
    p.add_argument("--dpcocl_lr", type=float, default=0.35)
    p.add_argument("--tune_baselines", action="store_true", help="Zero-leakage 3-task internal val lambda tuning")
    p.add_argument("--num_orderings", type=int, default=3)
    p.add_argument("--num_seeds", type=int, default=3)
    p.add_argument("--max_train_per_task", type=int, default=4000)
    p.add_argument("--max_test_per_task", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_dir", type=str, default="./data")
    p.add_argument("--output_json", type=str, default="benchmark_results_v4_2.json")
    p.add_argument("--synthetic", action="store_true")
    return p.parse_args()


def print_main_table(payload: Dict, benchmark: str, arch: str, budget_kb: float) -> None:
    print("\n" + "=" * 136)
    print(
        f"BENCHMARK: {benchmark.upper()} (v4.2 | arch={arch} | opt={payload['optimizer']} | lr={payload['base_lr']} | "
        f"val_tasks={payload.get('val_tasks', 0)} | tr_lam={payload.get('trust_region_lambda', 0):.0e}) | ISO CAP: {budget_kb:.1f} KB/task"
    )
    print(f"Iso-Plan: {payload['iso_plan']} | Joint MTL: CIL ACC={payload['joint_mtl']['cil_acc']:.4f} | TIL ACC={payload['joint_mtl']['til_acc']:.4f}")
    print("=" * 136)
    print(
        f"{'Method':<14} | {'CIL ACC':>7} | {'TIL ACC':>7} | {'BWT':>7} | {'BWT+':>6} | "
        f"{'Forget':>6} | {'Intrans':>7} | {'Epis KB':>7} | {'Prior1x':>7} | {'Time(s)':>7} | {'Selected Config'}"
    )
    print("-" * 136)
    for r in payload["results"]:
        m = r["CIL"]
        cfg = r.get("selected_config", {}); cfg_s = ",".join(f"{k}={v}" for k, v in cfg.items() if (k != "lr" or len(cfg) == 1)) or "default"
        print(
            f"{r['method']:<14} | {m['ACC']:7.4f} | {r['TIL']['ACC']:7.4f} | {m['BWT']:+7.4f} | "
            f"{m['BWT_pos']:6.4f} | {m['Forgetting']:6.4f} | "
            f"{m['Intransigence']:+7.4f} | {r['episodic_kb_per_task']:7.2f} | {r['prior_kb_once']:7.1f} | {r['wall_time_s']:7.2f} | {cfg_s}"
        )
    print("=" * 136)
    for r in payload["results"]:
        d = r.get("theorem_diagnostics")
        if d:
            print(f"\n[{r['method']} Decomposed Theorem Diagnostics]")
            print(f"  1. In-Probe Ellipsoid (q_hat <= eps)   : Sat={d['ellipsoid_sat_rate']*100:.1f}% | Mean q_hat={d['mean_in_probe_q']:+.5f} | Probes/Task={d['mean_probes_used']:.1f} | Mean tau_k={d['mean_tau_k']:.4f}")
            cd = f"{d['cond_tightness_dir']:.4f} (n={d['cond_tightness_dir_n']})" if d["cond_tightness_dir"] is not None else "N/A (no F_val>0)"
            print(f"  2. Tight Directional Bound (F<=U_dir)  : Hold={d['dir_bound_hold_rate']*100:.1f}% | Signed Gap={d['mean_dir_signed_gap']:+.5f} | Cond Tightness={cd}")
            cv = f"{d['cond_tightness_val']:.4f} (n={d['cond_tightness_val_n']})" if d["cond_tightness_val"] is not None else "N/A"
            cp = f"{d['cond_tightness_pop']:.4f} (n={d['cond_tightness_pop_n']})" if d["cond_tightness_pop"] is not None else "N/A"
            print(f"  3. Worst-Case Analytical (U_val/U_pop) : Val={d['val_bound_hold_rate']*100:.1f}% (Gap {d['mean_val_signed_gap']:+.2f}, Tight={cv}) | Pop={d['pop_bound_hold_rate']*100:.1f}% (Gap {d['mean_pop_signed_gap']:+.2f}, Tight={cp})")
            print(f"  4. Solver Stats                        : MaxVol |alpha|_max={d['max_alpha_observed']:.4f} | Mean Dykstra Iters={d['mean_dykstra_iters']:.2f} | Stall Expansions={d['stall_expansions']}")


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] Mode={args.mode} | Benchmark={args.benchmark} | Arch={args.arch} | Opt={args.optimizer} | Device={device}")

    if args.mode == "main":
        payload = run_main_comparison(args, device, args.seed, ordering_id=0)
        print_main_table(payload, args.benchmark, args.arch, args.memory_budget_kb)
    elif args.mode == "ablations":
        payload = run_ablations(args, device)
        print(json.dumps({
            "D_scaling_slope": payload["D_scaling"]["empirical_loglog_slope"],
            "A_probes_ACC": {r["method"]: round(r["CIL"]["ACC"], 4) for r in payload["A_probes"]},
            "B_geom_BWT": {r["method"]: round(r["CIL"]["BWT"], 4) for r in payload["B_geometry"]},
            "C_expand_Intrans": {r["method"]: round(r["CIL"]["Intransigence"], 4) for r in payload["C_expansion"]},
            "E_shared_domain_ACC": {r["method"]: round(r["CIL"]["ACC"], 4) for r in payload["E_kernel_drift"]},
            "E_shared_domain_BWT": {r["method"]: round(r["CIL"]["BWT"], 4) for r in payload["E_kernel_drift"]},
        }, indent=2))
    elif args.mode == "concept_drift":
        payload = run_concept_drift_test(args, device)
        print(json.dumps(payload, indent=2))
    else:
        payload = run_statistical_sweep(args, device)
        print(json.dumps(payload, indent=2))

    out_path = Path(args.output_json)
    out_path.write_text(json.dumps({"config": vars(args), "output": payload}, indent=2))
    print(f"[Saved] Results written to {out_path.resolve()}")


if __name__ == "__main__":
    main()
