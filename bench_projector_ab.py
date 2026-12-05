"""
bench_projector_ab.py — Synchronized Same-Input Projector A/B Benchmark (v1.1 vs v1.2).

Compares MIZPAH's two feasibility projectors on identical saved LoRA updates and
identical sealed witnesses (SST-2 + AG News), with causal probe trimming and
index_fill tail evaluation held fixed across both arms to isolate the projector:
  1. tangent_jvp    (v1.1: vmap(jvp) + SDPBackend.MATH + tangent Boyle-Dykstra)
  2. newton_dykstra (v1.2: native fused-SDPA reverse-mode Newton-Dykstra + bisection)

Records on identical tentative updates:
  - Trigger-decision agreement at jvp_trigger_tol = 1e-4
  - Worst actual witness violation before and after bisection safeguard
  - Accepted bisection fraction & preserved proposed-step fraction
  - Forward-only perpendicular curvature energy ||h_perp||_F^2 & radial lin. error
  - Half-space QP KKT residuals (primal feasibility, dual nonneg, complementarity, stationarity)
  - Synchronized A100 CUDA wall time (ms) and peak GPU memory (MB), split by
    untriggered checks vs. triggered projections

Usage:
    python bench_projector_ab.py --model Qwen/Qwen2.5-0.5B --seed 42 --max-len 192
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
from typing import Any, Dict, List, Sequence, Tuple

from peft import LoraConfig, get_peft_model
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_hf_sft_then_grpo import (
    _configure_cuda_precision,
    _resolve_base_dtype,
    load_sft_and_grpo_tasks,
)
from mizpah_hf_peft import (
    ISO_MEMORY_CAP_BYTES,
    MizpahHFConfig,
    MizpahHFPeftTrainer,
    MizpahHFWitness,
    calibrate_hf_peft_witness,
    flatten_tensor_list,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _run_single_mode_case(
    trainer: MizpahHFPeftTrainer,
    theta_old_flat: torch.Tensor,
    theta_prop_flat: torch.Tensor,
    g_task_flat: torch.Tensor,
    witnesses_bytes: Sequence[Tuple[str, bytes]],
    device: torch.device,
) -> Dict[str, Any]:
    active_w = [
        MizpahHFWitness.from_bytes(raw, device=device, task_name=name)
        for name, raw in witnesses_bytes
    ]
    trainer.step_history.clear()
    trainer.optimizer.state.clear()
    trainer._load_flat_lora(theta_prop_flat)

    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    did_proj, _, c_prop_list, c_post_list, _ = trainer._post_step_jvp_project(
        theta_old_flat=theta_old_flat,
        g_task_flat=g_task_flat,
        witnesses=active_w,
    )

    _sync(device)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    with torch.no_grad():
        theta_post_flat = flatten_tensor_list([p.detach().float() for p in trainer.lora_params])
        step_from_old = theta_post_flat - theta_old_flat
        step_from_prop = theta_post_flat - theta_prop_flat

    c_prop_vals = [float(c.item()) for c in c_prop_list]
    c_post_vals = [float(c.item()) for c in c_post_list]
    diag = dict(trainer.last_proj_diag)
    return {
        "did_project": bool(did_proj),
        "c_prop": c_prop_vals,
        "c_post": c_post_vals,
        "max_c_prop": max(c_prop_vals),
        "max_c_post": max(c_post_vals),
        "feasible_at_tol": max(c_post_vals) <= trainer.cfg.jvp_trigger_tol,
        "step_norm_from_old": float(torch.linalg.vector_norm(step_from_old).item()),
        "proj_shift_norm": float(torch.linalg.vector_norm(step_from_prop).item()),
        "wall_ms": wall_ms,
        "peak_mem_mb": peak_mem_mb,
        "diag": diag,
        "theta_post_flat": theta_post_flat,
    }


def _make_trainer(
    peft_model: nn.Module,
    pad_token_id: int,
    projection_mode: str,
    args: argparse.Namespace,
) -> MizpahHFPeftTrainer:
    cfg = MizpahHFConfig(
        lr=args.sft_lr,
        weight_decay=0.0,
        lambda_tr=1e-3,
        enable_post_step_jvp=True,
        projection_mode=projection_mode,
        project_adamw_momentum=False,  # Isolate pure projection operator
        jvp_trigger_tol=args.jvp_trigger_tol,
        tangent_rank=args.tangent_rank,
        dykstra_sweeps=16,
        max_jvp_iters=args.max_jvp_iters,
    )
    return MizpahHFPeftTrainer(peft_model, cfg, pad_token_id=pad_token_id)


def main() -> None:
    is_cpu = not torch.cuda.is_available()
    parser = argparse.ArgumentParser(
        description="Synchronized same-input A/B test of tangent_jvp (v1.1) vs newton_dykstra (v1.2)"
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--base-dtype", type=str, choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--no-tf32", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-steps", type=int, default=10 if is_cpu else 30)
    parser.add_argument("--batch-size", type=int, default=4 if is_cpu else 8)
    parser.add_argument("--sft-lr", type=float, default=3e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=64 if is_cpu else 192)
    parser.add_argument("--n-train", type=int, default=500)
    parser.add_argument("--n-val", type=int, default=64 if is_cpu else 128)
    parser.add_argument("--n-test", type=int, default=64 if is_cpu else 200)
    parser.add_argument("--d-k", type=int, default=8 if is_cpu else 16)
    parser.add_argument("--eps-k", type=float, default=0.35)
    parser.add_argument("--al-rho", type=float, default=10.0)
    parser.add_argument("--tangent-rank", type=int, default=8 if is_cpu else 12)
    parser.add_argument("--max-jvp-iters", type=int, default=1 if is_cpu else 2)
    parser.add_argument("--jvp-trigger-tol", type=float, default=1e-4)
    parser.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=[1e-5, 2e-5, 5e-5, 1e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 8e-3, 1.2e-2, 1.8e-2],
        help="Unit-RMS BoolQ step scales spanning untriggered checks and multi-ellipsoid violations.",
    )
    parser.add_argument("--out-json", type=str, default="results/projector_ab_qwen25_05b.json")
    parser.add_argument("--out-md", type=str, default="results/projector_ab_qwen25_05b.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf32_active = _configure_cuda_precision(device, enable_tf32=not args.no_tf32)
    base_dtype, resolved_dtype = _resolve_base_dtype(args.base_dtype, device)
    print(
        f"[Projector A/B] Device={device} | Model={args.model} | base_dtype={resolved_dtype} "
        f"| tf32={tf32_active} | seed={args.seed} | max_len={args.max_len} | scales={args.scales}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    tasks = load_sft_and_grpo_tasks(
        tokenizer=tokenizer,
        pad_token_id=pad_id,
        max_len=args.max_len,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        seed=args.seed,
    )
    sst_task, ag_task, bq_task = tasks

    torch.manual_seed(args.seed)
    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=base_dtype).to(device)
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg).to(device)
    for param in peft_model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()

    setup_trainer = _make_trainer(peft_model, pad_id, "newton_dykstra", args)
    gen_sft = torch.Generator().manual_seed(args.seed + 1000)
    witnesses_bytes: List[Tuple[str, bytes]] = []
    witnesses: List[MizpahHFWitness] = []

    for task in (sst_task, ag_task):
        setup_trainer.snapshot_stage_anchor(reset_optimizer=True)
        n_tr = int(task.train.input_ids.size(0))
        for _ in range(args.sft_steps):
            perm = torch.randint(0, n_tr, (args.batch_size,), generator=gen_sft)
            setup_trainer.step_sft(
                task.train.input_ids[perm].to(device),
                task.train.attention_mask[perm].to(device),
                task.train.labels[perm].to(device),
                witnesses,
            )
        w = calibrate_hf_peft_witness(
            model=peft_model,
            train_ids=task.train.input_ids,
            train_eval_pos=task.train.eval_pos,
            val_ids=task.val.input_ids,
            val_eval_pos=task.val.eval_pos,
            val_targets=task.val.target_ids,
            task_id=task.task_id,
            task_name=task.name,
            pad_token_id=pad_id,
            d_k=args.d_k,
            max_verbalizer=None,
            eps_k=args.eps_k,
            rho_init=args.al_rho,
        )
        raw = w.to_bytes(enforce_cap=True, max_bytes=ISO_MEMORY_CAP_BYTES)
        witnesses_bytes.append((w.task_name, raw))
        witnesses.append(MizpahHFWitness.from_bytes(raw, device=device, task_name=w.task_name))
        print(
            f"  [Sealed {w.task_name}] shape={tuple(w.probe_token_ids.shape)} "
            f"| wire={len(raw):,} B ({len(raw)/1024:.2f} KB) | R_k={float(w.R_k.item()):.3f}",
            flush=True,
        )

    with torch.no_grad():
        theta_old_flat = flatten_tensor_list([p.detach().float() for p in setup_trainer.lora_params])

    trainer_jvp = _make_trainer(peft_model, pad_id, "tangent_jvp", args)
    trainer_nd = _make_trainer(peft_model, pad_id, "newton_dykstra", args)
    trainer_jvp.snapshot_stage_anchor(reset_optimizer=True)
    trainer_nd.snapshot_stage_anchor(reset_optimizer=True)

    gen_bq = torch.Generator().manual_seed(args.seed + 50_000)
    n_bq = int(bq_task.train.input_ids.size(0))
    saved_cases: List[Dict[str, Any]] = []

    for case_idx, scale in enumerate(args.scales):
        setup_trainer._load_flat_lora(theta_old_flat)
        perm = torch.randint(0, n_bq, (args.batch_size,), generator=gen_bq)
        peft_model.train()
        setup_trainer.optimizer.zero_grad(set_to_none=False)
        out = peft_model(
            input_ids=bq_task.train.input_ids[perm].to(device),
            attention_mask=bq_task.train.attention_mask[perm].to(device),
            labels=bq_task.train.labels[perm].to(device),
            use_cache=False,
        )
        out.loss.backward()
        with torch.no_grad():
            g_flat = flatten_tensor_list([
                p.grad.detach().float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)
                for p in setup_trainer.lora_params
            ])
            rms = g_flat.square().mean().sqrt().clamp_min(1e-8)
            step_vec = -float(scale) * (g_flat / rms)
            theta_prop_flat = theta_old_flat + step_vec
        saved_cases.append(
            {
                "case_idx": case_idx,
                "scale": float(scale),
                "g_task_flat": g_flat,
                "theta_prop_flat": theta_prop_flat,
                "prop_step_norm": float(torch.linalg.vector_norm(step_vec).item()),
            }
        )

    print("[Projector A/B] Running CUDA warm-up for tangent_jvp and newton_dykstra...", flush=True)
    for warm_case in (saved_cases[0], saved_cases[-1]):
        _ = _run_single_mode_case(
            trainer_jvp, theta_old_flat, warm_case["theta_prop_flat"], warm_case["g_task_flat"], witnesses_bytes, device
        )
        _ = _run_single_mode_case(
            trainer_nd, theta_old_flat, warm_case["theta_prop_flat"], warm_case["g_task_flat"], witnesses_bytes, device
        )

    rows: List[Dict[str, Any]] = []
    for case in saved_cases:
        res_jvp = _run_single_mode_case(
            trainer_jvp, theta_old_flat, case["theta_prop_flat"], case["g_task_flat"], witnesses_bytes, device
        )
        res_nd = _run_single_mode_case(
            trainer_nd, theta_old_flat, case["theta_prop_flat"], case["g_task_flat"], witnesses_bytes, device
        )

        with torch.no_grad():
            d_jvp = res_jvp["theta_post_flat"] - theta_old_flat
            d_nd = res_nd["theta_post_flat"] - theta_old_flat
            param_l2_diff = float(torch.linalg.vector_norm(d_nd - d_jvp).item())
            denom_cos = (
                float(torch.linalg.vector_norm(d_jvp).item())
                * float(torch.linalg.vector_norm(d_nd).item())
            )
            cos_sim = (
                float(torch.dot(d_jvp, d_nd).item()) / denom_cos
                if denom_cos > 1e-16
                else 1.0
            )
            rel_diff = param_l2_diff / max(float(torch.linalg.vector_norm(d_jvp).item()), 1e-12)

        dj = res_jvp["diag"]
        dn = res_nd["diag"]
        row = {
            "case_idx": case["case_idx"],
            "scale": case["scale"],
            "prop_step_norm": case["prop_step_norm"],
            "max_c_prop": res_jvp["max_c_prop"],
            "max_c_prop_diff_abs": abs(res_nd["max_c_prop"] - res_jvp["max_c_prop"]),
            "jvp_did_project": res_jvp["did_project"],
            "nd_did_project": res_nd["did_project"],
            "trigger_agree": res_jvp["did_project"] == res_nd["did_project"],
            "jvp_max_c_post": res_jvp["max_c_post"],
            "nd_pre_bisect_max_c": dn["pre_bisect_max_c"],
            "nd_used_bisection": dn["used_bisection"],
            "nd_bisect_frac": dn["bisect_frac"],
            "nd_max_c_post": res_nd["max_c_post"],
            "nd_sqp_iters": dn["sqp_iters"],
            "jvp_feasible": res_jvp["feasible_at_tol"],
            "nd_feasible": res_nd["feasible_at_tol"],
            "jvp_preserved_prop_frac": dj["preserved_prop_frac"],
            "nd_preserved_prop_frac": dn["preserved_prop_frac"],
            "jvp_delta_from_prop": dj["delta_from_prop_norm"],
            "nd_delta_from_prop": dn["delta_from_prop_norm"],
            "nd_max_perp_energy": dn["max_perp_energy"],
            "nd_max_abs_radial_lin_err": dn["max_abs_radial_lin_err"],
            "nd_qp_primal_feas_res": dn["qp_primal_feas_res"],
            "nd_qp_dual_nonneg_res": dn["qp_dual_nonneg_res"],
            "nd_qp_comp_res": dn["qp_comp_res"],
            "nd_qp_stationarity_res": dn["qp_stationarity_res"],
            "param_l2_diff": param_l2_diff,
            "rel_step_diff": rel_diff,
            "step_cosine_sim": cos_sim,
            "jvp_wall_ms": res_jvp["wall_ms"],
            "nd_wall_ms": res_nd["wall_ms"],
            "speedup_x": res_jvp["wall_ms"] / max(res_nd["wall_ms"], 1e-6),
            "jvp_peak_mem_mb": res_jvp["peak_mem_mb"],
            "nd_peak_mem_mb": res_nd["peak_mem_mb"],
        }
        rows.append(row)
        tag = "TRIG" if row["jvp_did_project"] else "SKIP"
        bt_str = f"BT({row['nd_bisect_frac']:.3f})" if row["nd_used_bisection"] else "noBT"
        print(
            f"  [Case {row['case_idx']:02d} | {tag} | scale={row['scale']:.1e}] "
            f"c_prop={row['max_c_prop']:+.4f} | preBT={row['nd_pre_bisect_max_c']:+.5f} ({bt_str}) "
            f"| c_post JVP={row['jvp_max_c_post']:+.5f} ND={row['nd_max_c_post']:+.5f} "
            f"| pres JVP={row['jvp_preserved_prop_frac']:.3f} ND={row['nd_preserved_prop_frac']:.3f} "
            f"| time JVP={row['jvp_wall_ms']:.1f}ms ND={row['nd_wall_ms']:.1f}ms ({row['speedup_x']:.1f}x)",
            flush=True,
        )

    untrig = [r for r in rows if not r["jvp_did_project"]]
    trig = [r for r in rows if r["jvp_did_project"]]

    def _agg(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not subset:
            return {"count": 0}
        j_ms = statistics.mean([r["jvp_wall_ms"] for r in subset])
        n_ms = statistics.mean([r["nd_wall_ms"] for r in subset])
        kkt_feas = [r["nd_qp_primal_feas_res"] for r in subset if r["nd_qp_primal_feas_res"] is not None]
        kkt_comp = [r["nd_qp_comp_res"] for r in subset if r["nd_qp_comp_res"] is not None]
        kkt_stat = [r["nd_qp_stationarity_res"] for r in subset if r["nd_qp_stationarity_res"] is not None]
        return {
            "count": len(subset),
            "trigger_agree_count": sum(int(r["trigger_agree"]) for r in subset),
            "jvp_feasible_count": sum(int(r["jvp_feasible"]) for r in subset),
            "nd_feasible_count": sum(int(r["nd_feasible"]) for r in subset),
            "nd_bisection_count": sum(int(r["nd_used_bisection"]) for r in subset),
            "mean_jvp_wall_ms": j_ms,
            "mean_nd_wall_ms": n_ms,
            "mean_speedup_x": j_ms / max(n_ms, 1e-6),
            "max_jvp_peak_mem_mb": max(r["jvp_peak_mem_mb"] for r in subset),
            "max_nd_peak_mem_mb": max(r["nd_peak_mem_mb"] for r in subset),
            "mean_step_cosine_sim": statistics.mean([r["step_cosine_sim"] for r in subset]),
            "mean_jvp_preserved_prop_frac": statistics.mean([r["jvp_preserved_prop_frac"] for r in subset]),
            "mean_nd_preserved_prop_frac": statistics.mean([r["nd_preserved_prop_frac"] for r in subset]),
            "max_nd_qp_primal_feas_res": max(kkt_feas) if kkt_feas else None,
            "max_nd_qp_comp_res": max(kkt_comp) if kkt_comp else None,
            "max_nd_qp_stationarity_res": max(kkt_stat) if kkt_stat else None,
        }

    summary = {
        "all_cases": _agg(rows),
        "untriggered": _agg(untrig),
        "triggered": _agg(trig),
    }

    md_lines = [
        f"# Same-Input Projector A/B: `tangent_jvp` (v1.1) vs. `newton_dykstra` (v1.2) ({args.model})",
        "",
        f"- **Device:** `{device}` | **Precision:** `base_dtype={resolved_dtype}`, `tf32={tf32_active}` | **Seed:** `{args.seed}` | **Trigger Tol:** `{args.jvp_trigger_tol}`",
        f"- **Witnesses:** " + ", ".join(f"`{name}` ({len(raw):,} B)" for name, raw in witnesses_bytes),
        f"- **Isolation:** Pure `_post_step_jvp_project` on identical saved BoolQ proposed updates (`project_adamw_momentum=False`, fresh duals per case, synchronized CUDA timing after warm-up). Causal probe trimming and `index_fill` tail evaluation are active in BOTH arms so timing isolates the projector.",
        "",
        "## 1. Aggregate Timing, Memory, Feasibility & Preserved-Step Summary",
        "",
        "| Regime | Count | Trig Agree | JVP Feas | ND Feas | ND Bisect | JVP Time | ND Time | Speedup | JVP VRAM | ND VRAM | Preserved Frac (J/N) | Step Cos |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (("Untriggered", "untriggered"), ("Triggered", "triggered"), ("All Cases", "all_cases")):
        a = summary[key]
        if a["count"] == 0:
            md_lines.append(f"| **{label}** | 0 | — | — | — | — | — | — | — | — | — | — | — |")
        else:
            md_lines.append(
                f"| **{label}** | {a['count']} | {a['trigger_agree_count']}/{a['count']} | "
                f"{a['jvp_feasible_count']}/{a['count']} | {a['nd_feasible_count']}/{a['count']} | "
                f"{a['nd_bisection_count']}/{a['count']} | "
                f"{a['mean_jvp_wall_ms']:.1f} ms | {a['mean_nd_wall_ms']:.1f} ms | "
                f"**{a['mean_speedup_x']:.1f}×** | "
                f"{a['max_jvp_peak_mem_mb']:.0f} MB | {a['max_nd_peak_mem_mb']:.0f} MB | "
                f"{a['mean_jvp_preserved_prop_frac']:.3f} / {a['mean_nd_preserved_prop_frac']:.3f} | "
                f"{a['mean_step_cosine_sim']:.4f} |"
            )

    t_agg = summary["triggered"]
    if t_agg["count"] > 0 and t_agg["max_nd_qp_primal_feas_res"] is not None:
        md_lines.extend(
            [
                "",
                f"- **Max Half-Space QP KKT Residuals (triggered cases):** "
                f"primal feasibility `{t_agg['max_nd_qp_primal_feas_res']:.2e}`, "
                f"complementarity `{t_agg['max_nd_qp_comp_res']:.2e}`, "
                f"primal stationarity (float32 cast) `{t_agg['max_nd_qp_stationarity_res']:.2e}`.",
            ]
        )

    md_lines.extend(
        [
            "",
            "## 2. Per-Update Breakdown (Safeguard, Curvature & Timing)",
            "",
            "| Case | Scale | `c_prop` | ND Pre-BT `c` | BT Frac | `c_post` (J/N) | Preserved Frac (J/N) | `||h_perp||^2` | `|rad_err|` | Time JVP / ND | Speedup |",
            "|---:|---:|---:|---:|---:|---|---|---:|---:|---|---:|",
        ]
    )
    for r in rows:
        perp_s = f"{r['nd_max_perp_energy']:.2e}" if r["nd_max_perp_energy"] is not None else "—"
        rad_s = f"{r['nd_max_abs_radial_lin_err']:.2e}" if r["nd_max_abs_radial_lin_err"] is not None else "—"
        bt_s = f"{r['nd_bisect_frac']:.3f}*" if r["nd_used_bisection"] else "1.000"
        md_lines.append(
            f"| {r['case_idx']:02d} | {r['scale']:.1e} | {r['max_c_prop']:+.4f} | "
            f"{r['nd_pre_bisect_max_c']:+.5f} | {bt_s} | "
            f"{r['jvp_max_c_post']:+.5f} / {r['nd_max_c_post']:+.5f} | "
            f"{r['jvp_preserved_prop_frac']:.3f} / {r['nd_preserved_prop_frac']:.3f} | "
            f"{perp_s} | {rad_s} | {r['jvp_wall_ms']:.1f} / {r['nd_wall_ms']:.1f} ms | "
            f"**{r['speedup_x']:.1f}×** |"
        )

    md_text = "\n".join(md_lines) + "\n"
    print("\n" + md_text, flush=True)

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "config": vars(args),
                "device": str(device),
                "resolved_base_dtype": resolved_dtype,
                "tf32_active": tf32_active,
                "witness_bytes": {name: len(raw) for name, raw in witnesses_bytes},
                "summary": summary,
                "cases": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    out_md.write_text(md_text, encoding="utf-8")
    print(f"Saved JSON -> {out_json}\nSaved Markdown -> {out_md}", flush=True)


if __name__ == "__main__":
    main()