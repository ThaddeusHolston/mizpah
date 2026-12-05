#!/usr/bin/env python3
"""
Deterministic Theorem & Fairness Invariant Unit Tests for DP-COCL.

Run via:
    pytest -v tests/test_invariants.py
or:
    python tests/test_invariants.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Ensure repository root is on sys.path when invoked directly
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_dpcocl import GPMLearner, SharedNet, TaskSplit
from dpcocl_core import (
    DPCOCLExactLearner,
    DualProbeMemory,
    StatefulDykstraProjector,
    select_probes,
    whiten_gram_svd,
)


def test_1_softmax_ce_lipschitz_and_smoothness() -> None:
    """Theorem Part 1a: Softmax CE satisfies L <= sqrt(2) and beta <= 0.5 across C=2..50."""
    torch.manual_seed(0)
    for C in (2, 5, 10, 50):
        logits = torch.randn(200, C) * 3.0
        probs = F.softmax(logits, dim=-1)
        y = torch.randint(0, C, (200,))
        grad = probs - F.one_hot(y, C).float()
        max_grad_norm = float(torch.linalg.norm(grad, dim=-1).max().item())
        assert max_grad_norm <= math.sqrt(2.0) + 1e-5, f"Lipschitz violated: {max_grad_norm}"

        H = torch.diag_embed(probs) - torch.einsum("bi,bj->bij", probs, probs)
        max_eig = float(torch.linalg.eigvalsh(H).max().item())
        assert max_eig <= 0.5 + 1e-5, f"Smoothness beta=0.5 violated: {max_eig}"


def test_2_maxvol_stability_and_reconstruction() -> None:
    """Theorem Part 1b: MaxVol satisfies |alpha_j(x)| <= 1 + eps with exact reconstruction."""
    torch.manual_seed(0)
    A = torch.randn(300, 12)
    idx, Alpha, max_a = select_probes(A, method="maxvol", eps=0.05)
    assert max_a <= 1.05 + 1e-4, f"MaxVol bound violated: {max_a}"
    assert torch.allclose(Alpha @ A[idx], A, atol=1e-4), "MaxVol reconstruction mismatch"


def test_3_svd_whitening_handles_singular_gram() -> None:
    """Truncated SVD whitening recovers exact rank-4 factor of a singular 10x10 Gram matrix."""
    torch.manual_seed(0)
    B_sing = torch.randn(10, 4)
    M_sing = B_sing @ B_sing.T
    g_sing = B_sing @ torch.randn(4, 3)
    W_k, _ = whiten_gram_svd(M_sing, g_sing, eig_tol=1e-6)
    assert W_k.shape[0] == 4
    assert torch.allclose(W_k.T @ W_k, M_sing, atol=1e-4)


def test_4_zero_sync_dykstra_warm_matches_cold() -> None:
    """Zero-sync vectorized warm-started Dykstra matches cold-start Dykstra to < 1e-4."""
    torch.manual_seed(0)
    r, C_out = 10, 3
    mems = []
    for k in range(3):
        Psi_p = torch.randn(4, r)
        g_k = torch.randn(4, C_out) * 0.1
        M_k = torch.eye(4)
        W_k, W_pinv_g = whiten_gram_svd(M_k, g_k)
        Y_anc = torch.zeros(4, C_out)
        rad = math.sqrt((float(torch.linalg.norm(W_pinv_g).item()) / 0.5) ** 2 + 2.0 * 0.05 / 0.5)
        m = DualProbeMemory(
            k, Psi_p, g_k, W_k, W_pinv_g, M_k, Y_anc, r, 100, 0.5, 0.05, rad, 1.0, compressed_coords=True
        )
        m.build_svd_cache()
        mems.append(m)

    warm_proj = StatefulDykstraProjector(mode="ellipsoid", max_iters=400, tol=1e-7, check_every=1)
    cold_proj = StatefulDykstraProjector(mode="ellipsoid", max_iters=400, tol=1e-7, check_every=1)

    x1, _ = warm_proj.project(torch.randn(r, C_out) * 2.0, mems)
    C_step2 = x1 + 0.05 * torch.randn(r, C_out)
    x_warm, _ = warm_proj.project(C_step2, mems)
    cold_proj.reset()
    x_cold, _ = cold_proj.project(C_step2, mems)
    diff_wc = float((x_warm - x_cold).norm().item())
    assert diff_wc < 1e-4, f"Warm vs cold Dykstra diff too large: {diff_wc}"


def test_5_exact_zero_forgetting_invariant() -> None:
    """Theorem Part 2a: Exact zero forgetting on unseen test inputs when tau_k=0, E_kT=0."""
    torch.manual_seed(0)
    U0, _ = torch.linalg.qr(torch.randn(16, 8))
    X0_tr, y0_tr = torch.randn(120, 8) @ U0.T, torch.randint(0, 4, (120,))
    X0_te, y0_te = torch.randn(40, 8) @ U0.T, torch.randint(0, 4, (40,))
    X1_tr, y1_tr = torch.randn(120, 8) @ U0.T, torch.randint(0, 4, (120,))

    learner = DPCOCLExactLearner(
        in_dim=16,
        num_classes=4,
        device=torch.device("cpu"),
        max_probes_per_task=8,
        U_init=U0,
        slack_eps=0.0,
        constraint_mode="equality",
        allow_expansion=False,
        val_fraction=0.0,
        project_every=1,
    )
    learner.fit_task(TaskSplit(0, X0_tr, y0_tr, X0_te, y0_te, [0, 1, 2, 3]), epochs=5, batch_size=32, lr=0.2)
    logits_before = learner.predict(X0_te).clone()
    learner.fit_task(TaskSplit(1, X1_tr, y1_tr, X0_te, y0_te, [0, 1, 2, 3]), epochs=5, batch_size=32, lr=0.2)
    max_drift = float((learner.predict(X0_te) - logits_before).abs().max().item())
    assert max_drift < 1e-4, f"Zero-forgetting invariant violated: max_drift={max_drift}"


def test_6_gpm_post_step_delta_orthogonality_sgd_and_adam() -> None:
    """Baseline Integrity: Post-step delta GPM maintains strict orthogonality under SGD and Adam."""
    torch.manual_seed(0)
    for opt_name, lr in [("sgd", 0.05), ("adam", 1e-2)]:
        net = SharedNet(16, [12], 4)
        gpm = GPMLearner(
            net, torch.device("cpu"), max_floats_per_task=4096, energy_thresh=0.9999, optimizer_name=opt_name
        )
        X_a, y_a = torch.randn(64, 16), torch.randint(0, 4, (64,))
        X_b, y_b = torch.randn(64, 16), torch.randint(0, 4, (64,))
        gpm.fit_task(TaskSplit(0, X_a, y_a, X_a, y_a, [0, 1, 2, 3]), epochs=2, batch_size=32, lr=lr)
        M0 = gpm.basis[0].clone()
        w_before = torch.cat(
            [
                gpm.model.hidden_layers[0].weight.detach().clone(),
                gpm.model.hidden_layers[0].bias.detach().unsqueeze(1).clone(),
            ],
            dim=1,
        )
        gpm.fit_task(TaskSplit(1, X_b, y_b, X_b, y_b, [0, 1, 2, 3]), epochs=2, batch_size=32, lr=lr)
        w_after = torch.cat(
            [
                gpm.model.hidden_layers[0].weight.detach().clone(),
                gpm.model.hidden_layers[0].bias.detach().unsqueeze(1).clone(),
            ],
            dim=1,
        )
        ortho_err = float(((w_after - w_before) @ M0).abs().max().item())
        assert ortho_err < 1e-5, f"GPM orthogonality broken under {opt_name}: {ortho_err}"


def test_7_weight_normalized_readout_invariance_and_byte_accounting() -> None:
    """+WN readout leaves constrained C untouched inside ellipsoid & separates Prior1x vs Episodic bytes."""
    torch.manual_seed(0)
    U0, _ = torch.linalg.qr(torch.randn(16, 8))
    X0_tr, y0_tr = torch.randn(120, 8) @ U0.T, torch.randint(0, 4, (120,))
    X0_te, y0_te = torch.randn(40, 8) @ U0.T, torch.randint(0, 4, (40,))
    X1_tr, y1_tr = torch.randn(120, 8) @ U0.T, torch.randint(0, 4, (120,))

    wn_learner = DPCOCLExactLearner(
        in_dim=16,
        num_classes=4,
        device=torch.device("cpu"),
        max_probes_per_task=8,
        U_init=U0,
        slack_eps=0.0,
        constraint_mode="equality",
        allow_expansion=False,
        val_fraction=0.0,
        project_every=1,
        weight_align=True,
    )
    wn_learner.fit_task(TaskSplit(0, X0_tr, y0_tr, X0_te, y0_te, [0, 1, 2, 3]), epochs=5, batch_size=32, lr=0.2)
    raw_before = wn_learner.predict(X0_te, raw=True).clone()
    wn_learner.fit_task(TaskSplit(1, X1_tr, y1_tr, X0_te, y0_te, [0, 1, 2, 3]), epochs=5, batch_size=32, lr=0.2)
    raw_after = wn_learner.predict(X0_te, raw=True).clone()
    assert float((raw_after - raw_before).abs().max().item()) < 1e-4
    assert wn_learner.prior_bytes() == 16 * 8 * 4


if __name__ == "__main__":
    tests = [
        test_1_softmax_ce_lipschitz_and_smoothness,
        test_2_maxvol_stability_and_reconstruction,
        test_3_svd_whitening_handles_singular_gram,
        test_4_zero_sync_dykstra_warm_matches_cold,
        test_5_exact_zero_forgetting_invariant,
        test_6_gpm_post_step_delta_orthogonality_sgd_and_adam,
        test_7_weight_normalized_readout_invariance_and_byte_accounting,
    ]
    for i, fn in enumerate(tests, 1):
        fn()
        print(f"[PASS] {i}/{len(tests)} {fn.__name__}")