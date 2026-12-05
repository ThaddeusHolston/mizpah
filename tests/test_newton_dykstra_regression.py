"""
tests/test_newton_dykstra_regression.py — Preflight regression tests for v1.2 projector,
GRPO objective fixes, exact rational crossing analyzer, nonfinite rollback recovery,
and NaN-safe token-level entropy regularization (beta_ent >= 0).

Covers:
1. Anisotropic linear-residual regression case r(theta) = (theta_1, 10*theta_2), R = 1.
2. Nearly-opposite feasible 2-constraint half-space QP, infeasible rejection, and 3-constraint KKT.
3. Nonfinite proposal rollback AND optimizer-state scrub followed by a clean finite step.
4. GRPO tied group of G=8 copies of float32 0.1: exact zero advantages & zero gradient
   when beta_ent=0 (both pure tied batch and mixed tied + contrast batch).
5. GRPO first-epoch importance ratio closeness to 1.0 with lora_dropout=0.05 under both
   top_p=1.0 and top_p=0.8.
6. Exact rational crossing & inclusive tolerance boundaries via Fraction(9*C+V, 10*N),
   Fraction("0.55"), Fraction("0.60"), and Fraction("0.03").
7. GRPO token-level entropy bonus (beta_ent > 0): exact loss shift -beta_ent * H,
   nonzero recovery gradient on collapsed/tied groups, and NaN safety under top_p < 1.
"""

from __future__ import annotations

from fractions import Fraction
import math
from types import SimpleNamespace

from peft import LoraConfig, get_peft_model
import pytest
import torch
import torch.nn as nn
from transformers import LlamaConfig, LlamaForCausalLM

from bench_hf_sft_then_grpo import (
    analyze_reward_target_exact,
    exact_boolq_reward_fraction,
)
from mizpah_hf_peft import (
    MizpahHFConfig,
    MizpahHFPeftTrainer,
    MizpahHFWitness,
    _compute_policy_log_probs,
    _deterministic_probe_mode,
    compute_halfspace_qp_kkt,
    compute_hf_grpo_surrogate_loss,
    solve_halfspace_qp,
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


def _build_tiny_peft_llama(seed: int = 0, lora_dropout: float = 0.05) -> nn.Module:
    torch.manual_seed(seed)
    base_cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
    )
    base = LlamaForCausalLM(base_cfg)
    lcfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(base, lcfg)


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
    assert diag["feasible_verified"] is True
    assert diag["proj_status"] == "bisection_feasible"
    assert float(c_prop[0].item()) == pytest.approx(math.sqrt(2.0) - 1.0, abs=1e-5)
    assert diag["pre_bisect_max_c"] == pytest.approx(0.068432665857, abs=1e-5)
    assert diag["max_perp_energy"] == pytest.approx(0.18114836, abs=1e-5)
    assert diag["max_abs_radial_lin_err"] == pytest.approx(0.0, abs=1e-6)
    assert diag["used_bisection"] is True
    assert diag["bisect_frac"] == pytest.approx(0.935950417800, abs=1e-4)
    assert float(c_post[0].item()) <= cfg.jvp_trigger_tol
    assert diag["qp_converged"] is True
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
    assert diag["feasible_verified"] is True
    assert diag["sqp_iters"] == 2
    assert diag["used_bisection"] is False
    assert diag["bisect_frac"] == 1.0
    assert float(c_post[0].item()) < 0.0
    assert (1.0 + float(c_post[0].item())) == pytest.approx(0.997246, abs=1e-4)


def test_nearly_opposite_and_infeasible_halfspace_qp_solves() -> None:
    G = torch.tensor([[1.0, 0.0], [-1.0, 0.01]], dtype=torch.float64)
    b = torch.tensor([1.0, 1.0], dtype=torch.float64)
    alpha, kkt = solve_halfspace_qp(G @ G.T, b)
    d = -(alpha @ G)

    assert kkt["qp_converged"] is True
    assert kkt["qp_status"] == "exact_active_set"
    assert kkt["primal_feas_res"] < 1e-10
    assert kkt["dual_nonneg_res"] == 0.0
    assert kkt["comp_res"] < 1e-8
    assert float(d[0].item()) == pytest.approx(-1.0, abs=1e-9)
    assert float(d[1].item()) == pytest.approx(-200.0, abs=1e-7)

    G_bad = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float64)
    _, kkt_bad = solve_halfspace_qp(G_bad @ G_bad.T, b)
    assert kkt_bad["qp_converged"] is False
    assert kkt_bad["qp_status"] == "infeasible_or_singular"


def test_coupled_3_constraint_halfspace_qp_kkt_residuals() -> None:
    G = torch.tensor([[1.0, 0.4, -0.2], [0.5, 1.2, 0.3], [-0.1, 0.2, 0.9]], dtype=torch.float64)
    gram = G @ G.T
    rhs = torch.tensor([0.35, 0.60, -0.10], dtype=torch.float64)
    alpha, kkt = solve_halfspace_qp(gram, rhs, num_sweeps=512, tol=1e-13)
    kkt_check = compute_halfspace_qp_kkt(gram, rhs, alpha)

    assert kkt["qp_converged"] is True
    assert kkt_check["primal_feas_res"] < 1e-11
    assert kkt_check["dual_nonneg_res"] == 0.0
    assert kkt_check["comp_res"] < 1e-11
    assert float(alpha[2].item()) == 0.0


def test_nan_proposal_rollback_and_next_step_optimizer_recovery() -> None:
    model = _AnisotropicDummyModel((0.2, 0.02))
    cfg = MizpahHFConfig(
        lr=1e-2,
        projection_mode="newton_dykstra",
        jvp_trigger_tol=1e-4,
        project_adamw_momentum=True,
    )
    trainer = MizpahHFPeftTrainer(model, cfg, pad_token_id=None)
    witness = _make_unit_radius_witness()

    loss0 = (model.model.theta - torch.tensor([0.3, 0.03])).square().sum()
    rep0 = trainer.step_from_loss(loss0, [witness])
    assert rep0.feasible_verified is True

    theta_safe = model.model.theta.detach().clone()

    with torch.no_grad():
        model.model.theta[0] = float("nan")
        trainer.optimizer.state[model.model.theta]["exp_avg"].fill_(float("nan"))

    did_proj, _, _, c_post, _ = trainer._post_step_jvp_project(
        theta_old_flat=theta_safe,
        g_task_flat=torch.zeros(2),
        witnesses=[witness],
    )
    diag = trainer.last_proj_diag
    assert did_proj is True
    assert diag["proj_status"] == "nonfinite_proposal_rollback_feasible"
    assert diag["feasible_verified"] is True
    assert diag["scrubbed_opt_params"] == 1
    assert bool(torch.isfinite(model.model.theta).all().item())
    assert torch.allclose(model.model.theta, theta_safe)
    assert float(c_post[0].item()) <= cfg.jvp_trigger_tol

    nan_loss = model.model.theta.sum() * float("nan")
    rep_nan = trainer.step_from_loss(nan_loss, [witness])
    assert rep_nan.proj_status == "nonfinite_grad_rollback"
    assert rep_nan.feasible_verified is True
    assert torch.allclose(model.model.theta, theta_safe)

    loss_next = (model.model.theta - torch.tensor([0.4, 0.04])).square().sum()
    rep_next = trainer.step_from_loss(loss_next, [witness])
    assert rep_next.feasible_verified is True
    assert bool(torch.isfinite(model.model.theta).all().item())
    st = trainer.optimizer.state[model.model.theta]
    assert bool(torch.isfinite(st["exp_avg"]).all().item())
    assert bool(torch.isfinite(st["exp_avg_sq"]).all().item())
    assert not torch.allclose(model.model.theta, theta_safe)


def test_grpo_tied_group_g8_0p1_zero_advantage_and_zero_grad() -> None:
    model = _build_tiny_peft_llama(seed=7, lora_dropout=0.05)
    cfg = MizpahHFConfig(lr=1e-3, grpo_epochs=1, beta_ent=0.0)
    trainer = MizpahHFPeftTrainer(model, cfg, pad_token_id=0)

    prompts = torch.randint(3, 64, (4, 8))
    rollout = trainer.sample_rollouts(prompts, gen_len=3, group_size=8, temperature=1.0)

    tied_rewards = torch.full((4, 8), 0.1, dtype=torch.float32)
    trainer.optimizer.zero_grad(set_to_none=False)
    loss_tied, adv_tied = compute_hf_grpo_surrogate_loss(
        trainer.probe_module, rollout, tied_rewards, cfg
    )
    loss_tied.backward()
    grad_norm_tied = math.sqrt(
        sum(float(p.grad.detach().double().square().sum().item()) for p in trainer.lora_params if p.grad is not None)
    )
    assert bool((adv_tied == 0.0).all().item())
    assert float(loss_tied.item()) == 0.0
    assert grad_norm_tied == 0.0

    mixed_rewards = tied_rewards.clone()
    mixed_rewards[3, :4] = 1.0
    trainer.optimizer.zero_grad(set_to_none=False)
    loss_mix, adv_mix = compute_hf_grpo_surrogate_loss(
        trainer.probe_module, rollout, mixed_rewards, cfg
    )
    loss_mix.backward()
    adv_mix_2d = adv_mix.view(4, 8)
    assert bool((adv_mix_2d[:3] == 0.0).all().item())
    assert float(adv_mix_2d[3].abs().max().item()) > 0.5
    grad_norm_mix = math.sqrt(
        sum(float(p.grad.detach().double().square().sum().item()) for p in trainer.lora_params if p.grad is not None)
    )
    assert grad_norm_mix > 0.0


@pytest.mark.parametrize("top_p", [1.0, 0.8])
def test_grpo_first_epoch_ratio_matches_rollout_under_dropout(top_p: float) -> None:
    model = _build_tiny_peft_llama(seed=11, lora_dropout=0.05)
    cfg = MizpahHFConfig(lr=1e-3, grpo_epochs=1, beta_ent=0.0)
    trainer = MizpahHFPeftTrainer(model, cfg, pad_token_id=0)

    model.train()
    prompts = torch.randint(3, 64, (2, 10))
    rollout = trainer.sample_rollouts(
        prompts, gen_len=4, group_size=4, eos_token_id=2, temperature=1.1, top_p=top_p
    )
    assert rollout.token_entropies is not None
    assert bool(torch.isfinite(rollout.token_entropies).all().item())

    in_ids = rollout.seq_ids[:, :-1]
    in_mask = rollout.attention_mask[:, :-1]
    in_pos = (in_mask.cumsum(dim=-1) - 1).clamp_min(0)
    with _deterministic_probe_mode(trainer.probe_module):
        out = trainer.probe_module.backbone(
            input_ids=in_ids, attention_mask=in_mask, position_ids=in_pos, use_cache=False, return_dict=True
        )
        comp_logits = trainer.probe_module.lm_head(out.last_hidden_state[:, rollout.prompt_len - 1 :, :]).float()
    curr_lp = _compute_policy_log_probs(
        comp_logits, temperature=rollout.temperature, top_p=rollout.top_p
    ).gather(-1, rollout.completion_ids.unsqueeze(-1)).squeeze(-1)

    active = rollout.completion_mask > 0.0
    max_lp_diff = float((curr_lp[active] - rollout.old_token_logps[active]).abs().max().item())
    ratios = torch.exp(curr_lp[active] - rollout.old_token_logps[active])
    max_ratio_err = float((ratios - 1.0).abs().max().item())

    assert max_lp_diff < 1e-4
    assert max_ratio_err < 1e-4

    rewards = torch.tensor([[1.0, 0.1, 0.0, 1.0], [0.0, 1.0, 0.1, 0.0]], dtype=torch.float32)
    before = [p.detach().clone() for p in trainer.lora_params]
    rep = trainer.step_grpo(rollout, rewards, witnesses=[])
    assert bool(torch.isfinite(rep.loss_task).item())
    assert rep.mean_token_entropy is not None and rep.mean_token_entropy > 0.0
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.lora_params))


@pytest.mark.parametrize("top_p", [1.0, 0.8])
def test_grpo_beta_ent_exact_shift_and_nan_safe_under_top_p(top_p: float) -> None:
    model = _build_tiny_peft_llama(seed=19, lora_dropout=0.05)
    cfg_zero = MizpahHFConfig(lr=1e-3, grpo_epochs=1, beta_ent=0.0)
    cfg_ent = MizpahHFConfig(lr=1e-3, grpo_epochs=1, beta_ent=0.01)
    trainer = MizpahHFPeftTrainer(model, cfg_ent, pad_token_id=0)

    prompts = torch.randint(3, 64, (2, 8))
    rollout = trainer.sample_rollouts(
        prompts, gen_len=3, group_size=4, eos_token_id=2, temperature=1.0, top_p=top_p
    )
    rewards = torch.tensor([[1.0, 0.1, 0.0, 1.0], [0.1, 0.1, 0.1, 0.1]], dtype=torch.float32)

    loss0, adv0, ent0 = compute_hf_grpo_surrogate_loss(
        trainer.probe_module, rollout, rewards, cfg_zero, return_entropy=True
    )
    trainer.optimizer.zero_grad(set_to_none=False)
    loss_e, adv_e, ent_e = compute_hf_grpo_surrogate_loss(
        trainer.probe_module, rollout, rewards, cfg_ent, return_entropy=True
    )
    loss_e.backward()

    assert torch.equal(adv0, adv_e)
    assert ent0 == pytest.approx(ent_e, abs=1e-6)
    assert ent_e > 0.0 and math.isfinite(ent_e)
    assert float(loss_e.item()) == pytest.approx(
        float(loss0.item()) - 0.01 * ent_e, abs=1e-6
    )
    assert all(
        p.grad is not None and bool(torch.isfinite(p.grad).all().item())
        for p in trainer.lora_params
    )

    # On a completely tied (collapsed) batch, beta_ent > 0 still yields a finite recovery gradient
    tied_rewards = torch.full((2, 4), 0.1, dtype=torch.float32)
    trainer.optimizer.zero_grad(set_to_none=False)
    loss_tied_e, adv_tied_e, ent_tied = compute_hf_grpo_surrogate_loss(
        trainer.probe_module, rollout, tied_rewards, cfg_ent, return_entropy=True
    )
    loss_tied_e.backward()
    grad_norm = math.sqrt(
        sum(float(p.grad.detach().double().square().sum().item()) for p in trainer.lora_params if p.grad is not None)
    )
    assert bool((adv_tied_e == 0.0).all().item())
    assert float(loss_tied_e.item()) == pytest.approx(-0.01 * ent_tied, abs=1e-6)
    assert grad_norm > 0.0 and math.isfinite(grad_norm)


def test_exact_fraction_crossings_and_inclusive_gap_boundary() -> None:
    def _ckpt(step: int, c: int, v: int, n: int = 200, ce: float = 0.0) -> dict:
        r_frac = exact_boolq_reward_fraction(c, v, n)
        return {
            "step": step,
            "boolq_reward": float(r_frac),
            "boolq_eval_n_correct": c,
            "boolq_eval_n_valid": v,
            "boolq_eval_n": n,
            "avg_ce_delta": ce,
            "avg_vnll_delta": ce,
            "avg_tail_comp_delta": 0.0,
        }

    assert exact_boolq_reward_fraction(100, 200, 200) == Fraction(1100, 2000)
    assert exact_boolq_reward_fraction(100, 200, 200) >= Fraction("0.55")
    assert Fraction(60, 2000) <= Fraction("0.03")

    unc_by_seed = {
        1: {"baseline_step0": _ckpt(0, 0, 0), "checkpoints": [_ckpt(10, 100, 200, ce=1.0)]},
        2: {"baseline_step0": _ckpt(0, 0, 0), "checkpoints": [_ckpt(10, 100, 200, ce=1.0)]},
        3: {"baseline_step0": _ckpt(0, 0, 0), "checkpoints": [_ckpt(10, 111, 200, ce=1.0)]},
    }
    ell_by_seed = {
        1: {"baseline_step0": _ckpt(0, 0, 0), "checkpoints": [_ckpt(10, 107, 197, ce=0.1)]},
        2: {"baseline_step0": _ckpt(0, 0, 0), "checkpoints": [_ckpt(10, 107, 198, ce=0.1)]},
        3: {"baseline_step0": _ckpt(0, 0, 0), "checkpoints": [_ckpt(10, 112, 192, ce=0.1)]},
    }

    res_055 = analyze_reward_target_exact([1, 2, 3], unc_by_seed, ell_by_seed, "0.55", "0.03")
    by_s55 = {r["seed"]: r for r in res_055["per_seed"]}
    assert by_s55[1]["status"] == "reward_matched"
    assert by_s55[1]["abs_reward_gap_exact"] == "3/100"
    assert by_s55[2]["status"] == "dual_crossing_outside_tol"
    assert by_s55[2]["abs_reward_gap_exact"] == "61/2000"
    assert by_s55[3]["status"] == "reward_matched"

    res_060 = analyze_reward_target_exact([1, 2, 3], unc_by_seed, ell_by_seed, "0.60", "0.03")
    by_s60 = {r["seed"]: r for r in res_060["per_seed"]}
    assert by_s60[3]["status"] == "ellipsoid_only"
    assert by_s60[3]["unconstrained"] is None
    assert by_s60[3]["ellipsoid"]["step"] == 10