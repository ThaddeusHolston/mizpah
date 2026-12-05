"""
test_newton_dykstra_regression.py — Regression tests for v1.2 Newton-Dykstra safeguard & QP KKT.

Verifies the exact anisotropic linear-residual regression case:
    r(theta) = (theta_1, 10 * theta_2), R = 1, theta_old = (0, 0), theta_prop = (1, 0.1)
    - 1 linearization @ target 0.98 -> actual radius 1.068432665857 (perp energy 0.18114836,
      radial linearization error 0), bisection recovers radius <= 1 at fraction 0.935950417800.
    - 2 linearizations (default A100 setting) -> re-linearizes at rotated normal and achieves
      strict feasibility (~0.997246 < 1.0) without invoking bisection.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from mizpah_hf_peft import (
    MizpahHFConfig,
    MizpahHFPeftTrainer,
    MizpahHFWitness,
    compute_halfspace_qp_kkt,
    project_halfspaces_dykstra,
)


class _AnisotropicBackbone(nn.Module):
    """Exact isometry embedding r(theta) = (theta_1, 10 * theta_2) into P_perp logits."""

    def __init__(self, theta_init: tuple[float, float]) -> None:
        super().__init__()
        self.theta = nn.Parameter(torch.tensor(theta_init, dtype=torch.float32))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        inv_s2 = 1.0 / math.sqrt(2.0)
        z0 = torch.stack([self.theta[0] * inv_s2, -self.theta[0] * inv_s2, self.theta.new_zeros(())])
        z1 = torch.stack(
            [10.0 * self.theta[1] * inv_s2, -10.0 * self.theta[1] * inv_s2, self.theta.new_zeros(())]
        )
        # input_ids is [[0], [1]] -> shape (2, 1, 3)
        rows = torch.stack([z0, z1], dim=0).unsqueeze(1)
        return SimpleNamespace(last_hidden_state=rows)


class _IdentityHead(nn.Module):
    out_features: int = 3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _AnisotropicDummyModel(nn.Module):
    def __init__(self, theta_init: tuple[float, float]) -> None:
        super().__init__()
        self.model = _AnisotropicBackbone(theta_init)
        self.lm_head = _IdentityHead()


def _make_unit_radius_witness() -> MizpahHFWitness:
    return MizpahHFWitness(
        task_id=0,
        task_name="anisotropic_regression",
        vocab_size=3,
        probe_token_ids=torch.tensor([[0], [1]], dtype=torch.int32),
        probe_eval_pos=torch.tensor([0, 0], dtype=torch.int16),
        verbalizer_ids=torch.tensor([0, 1], dtype=torch.int32),
        W_k=torch.eye(2, dtype=torch.float32),
        B_k=torch.zeros((2, 3), dtype=torch.float32),
        xi_dual=torch.zeros((2, 3), dtype=torch.float32),
        R_k=torch.tensor(1.0, dtype=torch.float32),
        center_energy=torch.tensor(0.0, dtype=torch.float32),
        lam=torch.tensor(0.0, dtype=torch.float32),
        rho=torch.tensor(10.0, dtype=torch.float32),
        mu_dual=torch.tensor(0.0, dtype=torch.float32),
        eps_k=0.01,
        maxvol_bound=1.0,
    )


def test_anisotropic_1iter_bisection_safeguard_and_diagnostics() -> None:
    model = _AnisotropicDummyModel((1.0, 0.1))
    cfg = MizpahHFConfig(
        projection_mode="newton_dykstra",
        max_jvp_iters=1,
        proj_interior_margin=0.02,
        proj_backtrack_steps=20,
        jvp_trigger_tol=1e-4,
        project_adamw_momentum=False,
    )
    trainer = MizpahHFPeftTrainer(model, cfg, pad_token_id=None)
    witness = _make_unit_radius_witness()
    theta_old = torch.tensor([0.0, 0.0], dtype=torch.float32)

    did_proj, _, c_prop, c_post, _ = trainer._post_step_jvp_project(
        theta_old_flat=theta_old,
        g_task_flat=torch.zeros(2),
        witnesses=[witness],
    )
    diag = trainer.last_proj_diag

    assert did_proj is True
    assert float(c_prop[0].item()) == pytest.approx(math.sqrt(2.0) - 1.0, abs=1e-5)
    assert diag["pre_bisect_max_c"] == pytest.approx(0.068432665857, abs=1e-5)
    assert diag["max_perp_energy"] == pytest.approx(0.18114836, abs=1e-5)
    assert diag["max_abs_radial_lin_err"] == pytest.approx(0.0, abs=1e-6)
    assert diag["used_bisection"] is True
    assert diag["bisect_frac"] == pytest.approx(0.935950417800, abs=1e-4)
    assert float(c_post[0].item()) <= cfg.jvp_trigger_tol
    assert diag["qp_primal_feas_res"] < 1e-10
    assert diag["qp_dual_nonneg_res"] == 0.0
    assert diag["qp_comp_res"] < 1e-10


def test_anisotropic_2iter_sqp_converges_without_bisection() -> None:
    model = _AnisotropicDummyModel((1.0, 0.1))
    cfg = MizpahHFConfig(
        projection_mode="newton_dykstra",
        max_jvp_iters=2,
        proj_interior_margin=0.02,
        proj_backtrack_steps=6,
        jvp_trigger_tol=1e-4,
        project_adamw_momentum=False,
    )
    trainer = MizpahHFPeftTrainer(model, cfg, pad_token_id=None)
    witness = _make_unit_radius_witness()
    theta_old = torch.tensor([0.0, 0.0], dtype=torch.float32)

    did_proj, _, _, c_post, _ = trainer._post_step_jvp_project(
        theta_old_flat=theta_old,
        g_task_flat=torch.zeros(2),
        witnesses=[witness],
    )
    diag = trainer.last_proj_diag

    assert did_proj is True
    assert diag["sqp_iters"] == 2
    assert diag["used_bisection"] is False
    assert diag["bisect_frac"] == 1.0
    assert float(c_post[0].item()) < 0.0
    assert (1.0 + float(c_post[0].item())) == pytest.approx(0.997246, abs=1e-4)


def test_coupled_halfspace_qp_kkt_residuals() -> None:
    G = torch.tensor([[1.0, 0.4, -0.2], [0.5, 1.2, 0.3], [-0.1, 0.2, 0.9]], dtype=torch.float64)
    gram = G @ G.T
    rhs = torch.tensor([0.35, 0.60, -0.10], dtype=torch.float64)
    alpha = project_halfspaces_dykstra(gram, rhs, num_sweeps=256, tol=1e-13)
    kkt = compute_halfspace_qp_kkt(gram, rhs, alpha)

    assert kkt["primal_feas_res"] < 1e-11
    assert kkt["dual_nonneg_res"] == 0.0
    assert kkt["comp_res"] < 1e-11
    assert float(alpha[2].item()) == 0.0  # Inactive constraint stays zero