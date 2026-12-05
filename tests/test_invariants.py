#!/usr/bin/env python3
"""
Deterministic Theorem & Fairness Invariant Unit Tests for DP-COCL / MIZPAH.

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
    compute_discarded_spectrum_terms,
    select_probes,
    summarize_audit_metrics,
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
    """Raw readout C stays invariant inside ellipsoid under +WN & separates Prior1x vs Episodic bytes."""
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


def test_8_prop1_tighter_residual_and_discarded_spectrum() -> None:
    """Proposition 1: +L*eta residual bound and discarded-spectrum correction on truncated whitening."""
    beta, L_ce = 0.5, math.sqrt(2.0)
    gen = torch.Generator().manual_seed(2026)

    for _ in range(200):
        A = torch.randn((30, 6), generator=gen, dtype=torch.float64)
        A[:, -2:] *= 0.05  # small positive eigenvalues eligible for truncation
        Z0 = torch.randn((30, 5), generator=gen, dtype=torch.float64)
        y = torch.randint(0, 5, (30,), generator=gen, dtype=torch.long)
        Delta = 0.25 * torch.randn((6, 5), generator=gen, dtype=torch.float64)
        E = 0.05 * torch.randn((30, 5), generator=gen, dtype=torch.float64)

        F_obs = float((F.cross_entropy(Z0 + A @ Delta + E, y) - F.cross_entropy(Z0, y)).item())
        grad0 = F.softmax(Z0, dim=-1) - F.one_hot(y, num_classes=5).double()
        g = (A.T @ grad0) / 30.0
        M = (A.T @ A) / 30.0
        eta = float(torch.linalg.vector_norm(E, dim=-1).mean().item())

        eig_tol = 0.05
        W_k, W_pinv_g = whiten_gram_svd(M, g, eig_tol=eig_tol)
        _, disc_quad, disc_lin = compute_discarded_spectrum_terms(
            M, g, Delta, eig_tol=eig_tol, beta=beta
        )

        # Full-g evaluation needs only disc_quad; projected-g completed-square needs disc_lin + disc_quad
        quad_ret = float(((W_k @ Delta) ** 2).sum().item())
        bound_full_g = float((g * Delta).sum().item()) + 0.5 * beta * quad_ret + disc_quad + L_ce * eta
        bound_proj_g = (
            0.5 * beta * float(((W_k @ Delta + W_pinv_g / beta) ** 2).sum().item())
            - (0.5 / beta) * float((W_pinv_g ** 2).sum().item())
            + disc_lin
            + disc_quad
            + L_ce * eta
        )
        assert F_obs <= bound_full_g + 1e-12
        assert F_obs <= bound_proj_g + 1e-12

    # Adversarial discarded-eigenspace drift: uncorrected truncated bound fails, corrected holds
    A_adv = torch.tensor([[1.0, 0.02], [1.0, -0.02]], dtype=torch.float64)
    Z0_adv = torch.zeros((2, 2), dtype=torch.float64)
    y_adv = torch.tensor([0, 1], dtype=torch.long)
    M_adv = (A_adv.T @ A_adv) / 2.0
    g_adv = (A_adv.T @ (F.softmax(Z0_adv, dim=-1) - F.one_hot(y_adv, 2).double())) / 2.0

    eig_tol_adv = 1e-2  # drops eigenvalue 0.0004 < 0.01 * 1.0
    W_adv, W_pinv_g_adv = whiten_gram_svd(M_adv, g_adv, eig_tol=eig_tol_adv)
    Delta_drop = torch.tensor([[0.0, 0.0], [10.0, -10.0]], dtype=torch.float64)
    # Orient strictly along +g_adv in the discarded direction to increase loss
    if float((g_adv * Delta_drop).sum().item()) < 0.0:
        Delta_drop = -Delta_drop

    F_adv = float((F.cross_entropy(Z0_adv + A_adv @ Delta_drop, y_adv) - F.cross_entropy(Z0_adv, y_adv)).item())
    uncorrected_proj = (
        0.5 * beta * float(((W_adv @ Delta_drop + W_pinv_g_adv / beta) ** 2).sum().item())
        - (0.5 / beta) * float((W_pinv_g_adv ** 2).sum().item())
    )
    lam_star, disc_q, disc_l = compute_discarded_spectrum_terms(
        M_adv, g_adv, Delta_drop, eig_tol=eig_tol_adv, beta=beta
    )
    assert lam_star > 0.0
    assert F_adv > uncorrected_proj + 1e-3
    assert F_adv <= uncorrected_proj + disc_l + disc_q + 1e-12


def test_9_wn_counterexample_raw_vs_deployed_certificate() -> None:
    """Exact 2-class +WN counterexample directly on DPCOCLExactLearner(weight_align=True)."""
    learner = DPCOCLExactLearner(
        in_dim=2,
        num_classes=2,
        device=torch.device("cpu"),
        max_probes_per_task=2,
        U_init=torch.eye(2, dtype=torch.float64),
        slack_eps=0.0,
        allow_expansion=False,
        weight_align=True,
    )
    x = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    y = torch.tensor([0], dtype=torch.long)

    with torch.no_grad():
        learner.C = torch.nn.Parameter(
            torch.tensor([[2.0, 1.0], [0.0, math.sqrt(3.0)]], dtype=torch.float64)
        )
        raw_old = learner.predict(x, raw=True)
        dep_old = learner.predict(x, raw=False)
        loss_dep_old = float(F.cross_entropy(dep_old, y).item())

        # Perturb column 0 strictly along orthogonal row [0, 1]: raw logits stay (2, 1)
        learner.C.copy_(
            torch.tensor([[2.0, 1.0], [math.sqrt(60.0), math.sqrt(3.0)]], dtype=torch.float64)
        )
        raw_new = learner.predict(x, raw=True)
        dep_new = learner.predict(x, raw=False)
        loss_dep_new = float(F.cross_entropy(dep_new, y).item())

    # Raw logits are unchanged while deployed +WN flips argmax (0 -> 1) and raises loss 0.3133 -> 0.9741
    assert torch.allclose(raw_old, raw_new, atol=1e-12)
    assert int(dep_old.argmax(dim=-1).item()) == 0
    assert int(dep_new.argmax(dim=-1).item()) == 1
    assert abs(loss_dep_old - 0.313262) < 1e-5
    assert abs(loss_dep_new - 0.974077) < 1e-5

    # Deployed-logit quadratic certificate bounds the actual deployed jump
    wn_shift = dep_new - dep_old
    grad_dep = F.softmax(dep_old, dim=-1) - F.one_hot(y, num_classes=2).double()
    q_deployed = float((grad_dep * wn_shift).sum().item() + 0.25 * wn_shift.square().sum().item())
    assert q_deployed >= (loss_dep_new - loss_dep_old) > 0.65


def test_10_unconditional_audit_summary_and_memory_breakdown() -> None:
    """Verifies unconditional pass rates/signed gaps and separated memory accounting."""
    torch.manual_seed(0)
    U0, _ = torch.linalg.qr(torch.randn(16, 8))
    t0 = TaskSplit(0, torch.randn(80, 8) @ U0.T, torch.randint(0, 4, (80,)), torch.randn(32, 8) @ U0.T, torch.randint(0, 4, (32,)), [0, 1, 2, 3])
    t1 = TaskSplit(1, torch.randn(80, 8) @ U0.T, torch.randint(0, 4, (80,)), torch.randn(32, 8) @ U0.T, torch.randint(0, 4, (32,)), [0, 1, 2, 3])

    learner = DPCOCLExactLearner(
        in_dim=16,
        num_classes=4,
        device=torch.device("cpu"),
        max_probes_per_task=8,
        U_init=U0,
        slack_eps=0.05,
        allow_expansion=False,
        project_every=1,
    )
    learner.fit_task(t0, epochs=3, batch_size=32, lr=0.1)
    learner.fit_task(t1, epochs=3, batch_size=32, lr=0.1)

    audits = learner.audit_theorem_bounds([t0, t1])
    assert len(audits) == 1
    assert audits[0]["certificate_scope"] == "raw_readout"
    assert audits[0]["val_bound_holds"] is True

    summary = summarize_audit_metrics(audits)
    assert summary["count"] == 1
    assert summary["pass_rate_val"] == 1.0
    assert summary["min_signed_gap_val"] >= -1e-4

    mem_stats = learner.memory_breakdown()
    assert mem_stats["prior_bytes"] == learner.prior_bytes()
    assert mem_stats["episodic_bytes"] == learner.episodic_bytes()
    assert mem_stats["persistent_bytes"] == mem_stats["prior_bytes"] + mem_stats["episodic_bytes"]
    assert mem_stats["live_cache_bytes"] > 0
    assert mem_stats["audit_only_bytes"] > 0


if __name__ == "__main__":
    tests = [
        test_1_softmax_ce_lipschitz_and_smoothness,
        test_2_maxvol_stability_and_reconstruction,
        test_3_svd_whitening_handles_singular_gram,
        test_4_zero_sync_dykstra_warm_matches_cold,
        test_5_exact_zero_forgetting_invariant,
        test_6_gpm_post_step_delta_orthogonality_sgd_and_adam,
        test_7_weight_normalized_readout_invariance_and_byte_accounting,
        test_8_prop1_tighter_residual_and_discarded_spectrum,
        test_9_wn_counterexample_raw_vs_deployed_certificate,
        test_10_unconditional_audit_summary_and_memory_breakdown,
    ]
    for i, fn in enumerate(tests, 1):
        fn()
        print(f"[PASS] {i}/{len(tests)} {fn.__name__}")