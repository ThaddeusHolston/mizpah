"""
bench_projector_ab.py — Synchronized Same-Input Projector A/B Benchmark (v1.1 vs v1.2).

Compares MIZPAH's two feasibility projectors on identical saved LoRA updates and
identical sealed witnesses (SST-2 + AG News), with causal probe trimming and
index_fill pre/post checks held fixed in both arms:
  1. tangent_jvp    (v1.1: vmap(jvp) + tail_ids.index_select + SDPBackend.MATH)
  2. newton_dykstra (v1.2: native fused-SDPA scalar reverse-mode Newton-Dykstra)

Measurement hygiene:
  - All saved inputs and output vectors are staged on CPU outside timed blocks.
  - Cold witness deserialization / cache initialization is timed separately from
    persistent-cache steady-state projection timing.
  - Both untriggered and triggered regimes are warmed up in both arms before timing.
  - Arm execution order alternates across repeats/cases; baseline VRAM, absolute
    peak VRAM, and delta peak VRAM (peak - baseline) are logged per call.
  - Evaluates BOTH:
      (a) Synthetic scaled-gradient stress sweep (reporting tangent candidate count
          and numerical rank), and
      (b) Real multi-step AdamW/GRPO update replays (with genuine AdamW momentum,
          moved stage anchor, and non-collinear step history).

Usage:
    python bench_projector_ab.py --model Qwen/Qwen2.5-0.5B --seed 42 --max-len 192
"""

from __future__ import annotations

import argparse
import gc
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
    extract_prompt_batch,
    load_sft_and_grpo_tasks,
    score_boolq_completions_detailed,
)
from mizpah_hf_peft import (
    ISO_MEMORY_CAP_BYTES,
    MizpahHFConfig,
    MizpahHFPeftTrainer,
    MizpahHFWitness,
    calibrate_hf_peft_witness,
    compute_hf_grpo_surrogate_loss,
    flatten_tensor_list,
    unflatten_to_shapes,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _sdpa_backend_info(device: torch.device) -> Dict[str, Any]:
    if device.type != "cuda":
        return {"device_type": "cpu"}
    return {
        "device_type": "cuda",
        "device_name": torch.cuda.get_device_name(device),
        "flash_sdp_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
        "mem_efficient_sdp_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        "math_sdp_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
        "cudnn_sdp_enabled": (
            bool(torch.backends.cuda.cudnn_sdp_enabled())
            if hasattr(torch.backends.cuda, "cudnn_sdp_enabled")
            else False
        ),
    }


def _prepare_persistent_witnesses(
    witnesses_bytes: Sequence[Tuple[str, bytes]],
    pad_token_id: int,
    device: torch.device,
    warm_tail_ids: bool,
) -> Tuple[List[MizpahHFWitness], float]:
    """Deserializes witnesses and pre-warms probe/tail caches; returns (witnesses, cold_ms)."""
    _sync(device)
    t0 = time.perf_counter()
    loaded: List[MizpahHFWitness] = []
    for name, raw in witnesses_bytes:
        w = MizpahHFWitness.from_bytes(raw, device=device, task_name=name)
        _ = w.prepared_probes(pad_token_id)
        if warm_tail_ids:
            _ = w.tail_ids(device)
        loaded.append(w)
    _sync(device)
    return loaded, (time.perf_counter() - t0) * 1000.0


def _reset_witness_duals(witnesses: Sequence[MizpahHFWitness]) -> None:
    with torch.no_grad():
        for w in witnesses:
            w.xi_dual.zero_()
            w.mu_dual.zero_()


def _run_single_mode_trial(
    trainer: MizpahHFPeftTrainer,
    case: Dict[str, Any],
    persistent_witnesses: Sequence[MizpahHFWitness],
    device: torch.device,
    need_post_vector: bool = True,
) -> Dict[str, Any]:
    """Runs one isolated, CUDA-synchronized projection call with CPU-staged I/O."""
    _reset_witness_duals(persistent_witnesses)
    trainer.optimizer.state.clear()
    trainer.step_history.clear()

    with torch.no_grad():
        for anc_dst, anc_src in zip(
            trainer.stage_anchor, unflatten_to_shapes(case["anchor_cpu"], trainer.lora_shapes)
        ):
            anc_dst.copy_(anc_src.to(device=anc_dst.device, dtype=anc_dst.dtype))
        for hist_vec in case["history_cpu"]:
            trainer.step_history.append(hist_vec.to(device=device, dtype=torch.float32))
        trainer._load_flat_lora(case["theta_prop_cpu"].to(device=device, dtype=torch.float32))
        theta_old_dev = case["theta_old_cpu"].to(device=device, dtype=torch.float32)
        g_task_dev = case["g_task_cpu"].to(device=device, dtype=torch.float32)

    _sync(device)
    if device.type == "cuda":
        baseline_mem_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        baseline_mem_mb = 0.0

    t0 = time.perf_counter()
    did_proj, _, c_prop_list, c_post_list, _ = trainer._post_step_jvp_project(
        theta_old_flat=theta_old_dev,
        g_task_flat=g_task_dev,
        witnesses=persistent_witnesses,
    )
    _sync(device)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    if device.type == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        delta_peak_mem_mb = max(0.0, peak_mem_mb - baseline_mem_mb)
    else:
        peak_mem_mb = 0.0
        delta_peak_mem_mb = 0.0

    c_prop_vals = [float(c.item()) for c in c_prop_list]
    c_post_vals = [float(c.item()) for c in c_post_list]
    diag = dict(trainer.last_proj_diag)

    theta_post_cpu = None
    if need_post_vector:
        with torch.no_grad():
            theta_post_cpu = flatten_tensor_list(
                [p.detach().float().cpu() for p in trainer.lora_params]
            )

    # Release per-trial GPU temporaries immediately so the opposite arm sees equal baseline VRAM
    trainer.step_history.clear()
    del theta_old_dev, g_task_dev, c_prop_list, c_post_list
    if device.type == "cuda":
        _sync(device)

    return {
        "did_project": bool(did_proj),
        "c_prop": c_prop_vals,
        "c_post": c_post_vals,
        "max_c_prop": max(c_prop_vals),
        "max_c_post": max(c_post_vals),
        "feasible_at_tol": max(c_post_vals) <= trainer.cfg.jvp_trigger_tol,
        "wall_ms": wall_ms,
        "baseline_mem_mb": baseline_mem_mb,
        "peak_mem_mb": peak_mem_mb,
        "delta_peak_mem_mb": delta_peak_mem_mb,
        "diag": diag,
        "theta_post_cpu": theta_post_cpu,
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


def _capture_real_grpo_adamw_cases(
    peft_model: nn.Module,
    post_sft_flat_cpu: torch.Tensor,
    witnesses_bytes: Sequence[Tuple[str, bytes]],
    bq_task: Any,
    tokenizer: Any,
    pad_id: int,
    eos_id: int | None,
    args: argparse.Namespace,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """
    Runs a short real BoolQ GRPO + AdamW trajectory from post_sft_flat_cpu and
    captures genuine optimizer proposals (with real AdamW moments, moved stage
    anchor, and non-collinear step history) on CPU for paired A/B replay.
    """
    rl_cfg = MizpahHFConfig(
        lr=args.rl_lr,
        weight_decay=0.0,
        clip_eps=0.2,
        grpo_epochs=1,
        lambda_tr=1e-3,
        enable_post_step_jvp=True,
        projection_mode="newton_dykstra",
        project_adamw_momentum=True,
        jvp_trigger_tol=args.jvp_trigger_tol,
        tangent_rank=args.tangent_rank,
        dykstra_sweeps=16,
        max_jvp_iters=args.max_jvp_iters,
    )
    cap_trainer = MizpahHFPeftTrainer(peft_model, rl_cfg, pad_token_id=pad_id)
    cap_trainer._load_flat_lora(post_sft_flat_cpu.to(device))
    cap_trainer.snapshot_stage_anchor(reset_optimizer=True)
    cap_witnesses = [
        MizpahHFWitness.from_bytes(raw, device=device, task_name=name)
        for name, raw in witnesses_bytes
    ]

    anchor_cpu = post_sft_flat_cpu.clone()
    gen_rl = torch.Generator().manual_seed(args.seed + 77_000)
    n_bq = int(bq_task.train.input_ids.size(0))
    captured: List[Dict[str, Any]] = []

    for step_idx in range(args.real_grpo_cases):
        perm = torch.randint(0, n_bq, (args.rl_batch_size,), generator=gen_rl)
        p_ids, p_mask, cls_y = extract_prompt_batch(bq_task.train, perm, pad_id)
        rollout = cap_trainer.sample_rollouts(
            prompt_ids=p_ids,
            gen_len=4,
            group_size=args.group_size,
            prompt_attention_mask=p_mask,
            eos_token_id=eos_id,
            temperature=1.15,
        )
        rewards, counts = score_boolq_completions_detailed(
            tokenizer, rollout.completion_ids, cls_y, group_size=args.group_size
        )
        # If cold start yields zero contrast on a capture batch, inject deterministic
        # group-contrast tie-breaker so the replay suite exercises live AdamW GRPO steps.
        if counts["n_contrast_groups"] == 0:
            r_fallback = (
                (rollout.completion_ids[:, 0] % 2).float().view(-1, args.group_size)
            )
            if bool((r_fallback.max(dim=1).values == r_fallback.min(dim=1).values).all().item()):
                r_fallback[:, 0] = 1.0
                r_fallback[:, 1:] = 0.0
            rewards = r_fallback.to(device)

        with torch.no_grad():
            theta_old_cpu = flatten_tensor_list(
                [p.detach().float().cpu() for p in cap_trainer.lora_params]
            )
            history_cpu = [h.detach().float().cpu().clone() for h in cap_trainer.step_history]

        cap_trainer.optimizer.zero_grad(set_to_none=False)
        loss_grpo, _ = compute_hf_grpo_surrogate_loss(
            cap_trainer.probe_module, rollout, rewards, rl_cfg
        )
        loss_grpo.backward()
        with torch.no_grad():
            g_task_cpu = flatten_tensor_list([
                p.grad.detach().float().cpu() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32, device="cpu")
                for p in cap_trainer.lora_params
            ])

        cap_trainer.optimizer.step()
        with torch.no_grad():
            theta_prop_cpu = flatten_tensor_list(
                [p.detach().float().cpu() for p in cap_trainer.lora_params]
            )
            prop_norm = float(torch.linalg.vector_norm(theta_prop_cpu - theta_old_cpu).item())

        captured.append(
            {
                "case_id": f"real_grpo_{step_idx:02d}",
                "suite": "real_grpo_adamw",
                "scale": float(args.rl_lr),
                "theta_old_cpu": theta_old_cpu,
                "theta_prop_cpu": theta_prop_cpu,
                "g_task_cpu": g_task_cpu,
                "anchor_cpu": anchor_cpu,
                "history_cpu": history_cpu,
                "prop_step_norm": prop_norm,
            }
        )

        # Advance the capture trajectory inside the feasible set for the next step's history
        _ = cap_trainer._post_step_jvp_project(
            theta_old_flat=theta_old_cpu.to(device),
            g_task_flat=g_task_cpu.to(device),
            witnesses=cap_witnesses,
        )

    del cap_trainer, cap_witnesses
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return captured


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
    parser.add_argument("--rl-batch-size", type=int, default=2 if is_cpu else 4)
    parser.add_argument("--group-size", type=int, default=4 if is_cpu else 8)
    parser.add_argument("--sft-lr", type=float, default=3e-4)
    parser.add_argument("--rl-lr", type=float, default=5e-4)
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
    parser.add_argument("--repeats", type=int, default=2 if is_cpu else 3)
    parser.add_argument("--real-grpo-cases", type=int, default=4 if is_cpu else 6)
    parser.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=[1e-5, 5e-5, 1e-4, 1e-3, 3e-3, 8e-3, 1.5e-2],
        help="Unit-RMS BoolQ synthetic stress scales spanning untriggered and multi-ellipsoid violations.",
    )
    parser.add_argument("--out-json", type=str, default="results/projector_ab_qwen25_05b.json")
    parser.add_argument("--out-md", type=str, default="results/projector_ab_qwen25_05b.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf32_active = _configure_cuda_precision(device, enable_tf32=not args.no_tf32)
    base_dtype, resolved_dtype = _resolve_base_dtype(args.base_dtype, device)
    sdpa_info = _sdpa_backend_info(device)
    print(
        f"[Projector A/B] Device={device} | Model={args.model} | base_dtype={resolved_dtype} "
        f"| tf32={tf32_active} | seed={args.seed} | repeats={args.repeats} | sdpa={sdpa_info}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None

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
    witnesses_tmp: List[MizpahHFWitness] = []

    for task in (sst_task, ag_task):
        setup_trainer.snapshot_stage_anchor(reset_optimizer=True)
        n_tr = int(task.train.input_ids.size(0))
        for _ in range(args.sft_steps):
            perm = torch.randint(0, n_tr, (args.batch_size,), generator=gen_sft)
            setup_trainer.step_sft(
                task.train.input_ids[perm].to(device),
                task.train.attention_mask[perm].to(device),
                task.train.labels[perm].to(device),
                witnesses_tmp,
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
        witnesses_tmp.append(MizpahHFWitness.from_bytes(raw, device=device, task_name=w.task_name))
        print(
            f"  [Sealed {w.task_name}] probes={tuple(w.probe_token_ids.shape)} "
            f"| wire={len(raw):,} B ({len(raw)/1024:.2f} KB) | R_k={float(w.R_k.item()):.3f}",
            flush=True,
        )

    with torch.no_grad():
        post_sft_flat_cpu = flatten_tensor_list(
            [p.detach().float().cpu() for p in setup_trainer.lora_params]
        )

    # Suite A: Synthetic scaled-gradient stress cases (CPU-staged)
    gen_bq = torch.Generator().manual_seed(args.seed + 50_000)
    n_bq = int(bq_task.train.input_ids.size(0))
    synthetic_cases: List[Dict[str, Any]] = []
    for idx, scale in enumerate(args.scales):
        setup_trainer._load_flat_lora(post_sft_flat_cpu.to(device))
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
            g_cpu = flatten_tensor_list([
                p.grad.detach().float().cpu() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32, device="cpu")
                for p in setup_trainer.lora_params
            ])
            rms = g_cpu.square().mean().sqrt().clamp_min(1e-8)
            step_vec = -float(scale) * (g_cpu / rms)
            theta_prop_cpu = post_sft_flat_cpu + step_vec
        synthetic_cases.append(
            {
                "case_id": f"synth_{idx:02d}",
                "suite": "synthetic_sweep",
                "scale": float(scale),
                "theta_old_cpu": post_sft_flat_cpu.clone(),
                "theta_prop_cpu": theta_prop_cpu,
                "g_task_cpu": g_cpu,
                "anchor_cpu": post_sft_flat_cpu.clone(),
                "history_cpu": [],
                "prop_step_norm": float(torch.linalg.vector_norm(step_vec).item()),
            }
        )

    del setup_trainer, witnesses_tmp
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Suite B: Real multi-step AdamW/GRPO optimizer replays (CPU-staged)
    real_cases = _capture_real_grpo_adamw_cases(
        peft_model=peft_model,
        post_sft_flat_cpu=post_sft_flat_cpu,
        witnesses_bytes=witnesses_bytes,
        bq_task=bq_task,
        tokenizer=tokenizer,
        pad_id=pad_id,
        eos_id=eos_id,
        args=args,
        device=device,
    )
    all_cases = synthetic_cases + real_cases

    # Persistent trainers + separate cold witness cache setup timings
    trainer_jvp = _make_trainer(peft_model, pad_id, "tangent_jvp", args)
    trainer_nd = _make_trainer(peft_model, pad_id, "newton_dykstra", args)
    w_jvp, cold_setup_jvp_ms = _prepare_persistent_witnesses(
        witnesses_bytes, pad_id, device, warm_tail_ids=True
    )
    w_nd, cold_setup_nd_ms = _prepare_persistent_witnesses(
        witnesses_bytes, pad_id, device, warm_tail_ids=False
    )
    print(
        f"[Projector A/B] Cold witness setup: tangent_jvp={cold_setup_jvp_ms:.2f}ms "
        f"(with tail_ids), newton_dykstra={cold_setup_nd_ms:.2f}ms",
        flush=True,
    )

    # Warm up BOTH trigger regimes (untriggered + triggered) in BOTH arms before timing
    warm_untrig = None
    warm_trig = None
    for c in all_cases:
        probe = _run_single_mode_trial(trainer_nd, c, w_nd, device, need_post_vector=False)
        if not probe["did_project"] and warm_untrig is None:
            warm_untrig = c
        elif probe["did_project"] and warm_trig is None:
            warm_trig = c
        if warm_untrig is not None and warm_trig is not None:
            break

    print(
        f"[Projector A/B] Warmup regimes found: untriggered={warm_untrig is not None}, "
        f"triggered={warm_trig is not None}",
        flush=True,
    )
    for wc in [c for c in (warm_untrig, warm_trig) if c is not None]:
        _ = _run_single_mode_trial(trainer_jvp, wc, w_jvp, device, need_post_vector=False)
        _ = _run_single_mode_trial(trainer_nd, wc, w_nd, device, need_post_vector=False)

    # Timed A/B sweep with alternating arm order and repeated steady-state measurements
    rows: List[Dict[str, Any]] = []
    for case_idx, case in enumerate(all_cases):
        jvp_times: List[float] = []
        nd_times: List[float] = []
        jvp_base_mems: List[float] = []
        nd_base_mems: List[float] = []
        jvp_peaks: List[float] = []
        nd_peaks: List[float] = []
        jvp_deltas: List[float] = []
        nd_deltas: List[float] = []
        ref_jvp: Dict[str, Any] = {}
        ref_nd: Dict[str, Any] = {}

        for rep in range(args.repeats):
            jvp_first = ((case_idx + rep) % 2) == 0
            need_vec = (rep == 0)
            if jvp_first:
                r_j = _run_single_mode_trial(trainer_jvp, case, w_jvp, device, need_post_vector=need_vec)
                r_n = _run_single_mode_trial(trainer_nd, case, w_nd, device, need_post_vector=need_vec)
            else:
                r_n = _run_single_mode_trial(trainer_nd, case, w_nd, device, need_post_vector=need_vec)
                r_j = _run_single_mode_trial(trainer_jvp, case, w_jvp, device, need_post_vector=need_vec)

            jvp_times.append(r_j["wall_ms"])
            nd_times.append(r_n["wall_ms"])
            jvp_base_mems.append(r_j["baseline_mem_mb"])
            nd_base_mems.append(r_n["baseline_mem_mb"])
            jvp_peaks.append(r_j["peak_mem_mb"])
            nd_peaks.append(r_n["peak_mem_mb"])
            jvp_deltas.append(r_j["delta_peak_mem_mb"])
            nd_deltas.append(r_n["delta_peak_mem_mb"])
            if rep == 0:
                ref_jvp = r_j
                ref_nd = r_n

        d_jvp = ref_jvp["theta_post_cpu"] - case["theta_old_cpu"]
        d_nd = ref_nd["theta_post_cpu"] - case["theta_old_cpu"]
        param_l2_diff = float(torch.linalg.vector_norm(d_nd - d_jvp).item())
        denom_cos = (
            float(torch.linalg.vector_norm(d_jvp).item())
            * float(torch.linalg.vector_norm(d_nd).item())
        )
        cos_sim = (
            float(torch.dot(d_jvp, d_nd).item()) / denom_cos if denom_cos > 1e-16 else 1.0
        )
        rel_diff = param_l2_diff / max(float(torch.linalg.vector_norm(d_jvp).item()), 1e-12)

        dj = ref_jvp["diag"]
        dn = ref_nd["diag"]
        mean_j_ms = statistics.mean(jvp_times)
        mean_n_ms = statistics.mean(nd_times)
        row = {
            "case_id": case["case_id"],
            "suite": case["suite"],
            "scale": case["scale"],
            "prop_step_norm": case["prop_step_norm"],
            "max_c_prop": ref_jvp["max_c_prop"],
            "max_c_prop_diff_abs": abs(ref_nd["max_c_prop"] - ref_jvp["max_c_prop"]),
            "jvp_did_project": ref_jvp["did_project"],
            "nd_did_project": ref_nd["did_project"],
            "trigger_agree": ref_jvp["did_project"] == ref_nd["did_project"],
            "jvp_max_c_post": ref_jvp["max_c_post"],
            "nd_pre_bisect_max_c": dn["pre_bisect_max_c"],
            "nd_used_bisection": dn["used_bisection"],
            "nd_bisect_frac": dn["bisect_frac"],
            "nd_max_c_post": ref_nd["max_c_post"],
            "nd_proj_status": dn["proj_status"],
            "nd_feasible_verified": dn["feasible_verified"],
            "nd_sqp_iters": dn["sqp_iters"],
            "nd_active_witness_backwards": dn["active_witness_backwards"],
            "nd_diag_iter": dn["diag_iter"],
            "nd_diag_witness_indices": dn["diag_witness_indices"],
            "jvp_tangent_candidate_count": dj.get("tangent_candidate_count"),
            "jvp_tangent_numerical_rank": dj.get("tangent_numerical_rank"),
            "jvp_feasible": ref_jvp["feasible_at_tol"],
            "nd_feasible": ref_nd["feasible_at_tol"],
            "jvp_preserved_prop_frac": dj["preserved_prop_frac"],
            "nd_preserved_prop_frac": dn["preserved_prop_frac"],
            "jvp_delta_from_prop": dj["delta_from_prop_norm"],
            "nd_delta_from_prop": dn["delta_from_prop_norm"],
            "nd_max_perp_energy": dn["max_perp_energy"],
            "nd_max_abs_radial_lin_err": dn["max_abs_radial_lin_err"],
            "nd_qp_converged": dn["qp_converged"],
            "nd_qp_status": dn["qp_status"],
            "nd_qp_primal_feas_res": dn["qp_primal_feas_res"],
            "nd_qp_dual_nonneg_res": dn["qp_dual_nonneg_res"],
            "nd_qp_comp_res": dn["qp_comp_res"],
            "nd_qp_stationarity_res": dn["qp_stationarity_res"],
            "param_l2_diff": param_l2_diff,
            "rel_step_diff": rel_diff,
            "step_cosine_sim": cos_sim,
            "jvp_wall_ms_mean": mean_j_ms,
            "jvp_wall_ms_median": statistics.median(jvp_times),
            "nd_wall_ms_mean": mean_n_ms,
            "nd_wall_ms_median": statistics.median(nd_times),
            "speedup_x": mean_j_ms / max(mean_n_ms, 1e-6),
            "jvp_baseline_mem_mb": statistics.mean(jvp_base_mems),
            "nd_baseline_mem_mb": statistics.mean(nd_base_mems),
            "jvp_peak_mem_mb": max(jvp_peaks),
            "nd_peak_mem_mb": max(nd_peaks),
            "jvp_delta_peak_mem_mb": max(jvp_deltas),
            "nd_delta_peak_mem_mb": max(nd_deltas),
        }
        rows.append(row)
        tag = "TRIG" if row["jvp_did_project"] else "SKIP"
        bt_s = f"BT({row['nd_bisect_frac']:.3f})" if row["nd_used_bisection"] else "noBT"
        rank_s = (
            f"rk={row['jvp_tangent_numerical_rank']}/{row['jvp_tangent_candidate_count']}"
            if row["jvp_tangent_candidate_count"] is not None
            else "rk=—"
        )
        print(
            f"  [{row['case_id']:<12} | {tag} | {rank_s}] c_prop={row['max_c_prop']:+.4f} "
            f"| preBT={row['nd_pre_bisect_max_c']:+.5f} ({bt_s}) | c_post J={row['jvp_max_c_post']:+.5f} "
            f"N={row['nd_max_c_post']:+.5f} | pres J={row['jvp_preserved_prop_frac']:.3f} "
            f"N={row['nd_preserved_prop_frac']:.3f} | t J={mean_j_ms:.1f}ms N={mean_n_ms:.1f}ms "
            f"({row['speedup_x']:.1f}x) | dVRAM J={row['jvp_delta_peak_mem_mb']:.0f}MB "
            f"N={row['nd_delta_peak_mem_mb']:.0f}MB",
            flush=True,
        )

    def _agg(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not subset:
            return {"count": 0}
        j_ms = statistics.mean([r["jvp_wall_ms_mean"] for r in subset])
        n_ms = statistics.mean([r["nd_wall_ms_mean"] for r in subset])
        kkt_feas = [r["nd_qp_primal_feas_res"] for r in subset if r["nd_qp_primal_feas_res"] is not None]
        kkt_comp = [r["nd_qp_comp_res"] for r in subset if r["nd_qp_comp_res"] is not None]
        kkt_stat = [r["nd_qp_stationarity_res"] for r in subset if r["nd_qp_stationarity_res"] is not None]
        return {
            "count": len(subset),
            "trigger_agree_count": sum(int(r["trigger_agree"]) for r in subset),
            "jvp_feasible_count": sum(int(r["jvp_feasible"]) for r in subset),
            "nd_feasible_count": sum(int(r["nd_feasible"]) for r in subset),
            "nd_bisection_count": sum(int(r["nd_used_bisection"]) for r in subset),
            "nd_qp_converged_count": sum(int(r["nd_qp_converged"]) for r in subset),
            "mean_jvp_wall_ms": j_ms,
            "mean_nd_wall_ms": n_ms,
            "mean_speedup_x": j_ms / max(n_ms, 1e-6),
            "max_jvp_baseline_mem_mb": max(r["jvp_baseline_mem_mb"] for r in subset),
            "max_nd_baseline_mem_mb": max(r["nd_baseline_mem_mb"] for r in subset),
            "max_jvp_peak_mem_mb": max(r["jvp_peak_mem_mb"] for r in subset),
            "max_nd_peak_mem_mb": max(r["nd_peak_mem_mb"] for r in subset),
            "max_jvp_delta_peak_mem_mb": max(r["jvp_delta_peak_mem_mb"] for r in subset),
            "max_nd_delta_peak_mem_mb": max(r["nd_delta_peak_mem_mb"] for r in subset),
            "mean_step_cosine_sim": statistics.mean([r["step_cosine_sim"] for r in subset]),
            "mean_jvp_preserved_prop_frac": statistics.mean([r["jvp_preserved_prop_frac"] for r in subset]),
            "mean_nd_preserved_prop_frac": statistics.mean([r["nd_preserved_prop_frac"] for r in subset]),
            "max_nd_qp_primal_feas_res": max(kkt_feas) if kkt_feas else None,
            "max_nd_qp_comp_res": max(kkt_comp) if kkt_comp else None,
            "max_nd_qp_stationarity_res": max(kkt_stat) if kkt_stat else None,
        }

    summary = {
        "cold_setup_jvp_ms": cold_setup_jvp_ms,
        "cold_setup_nd_ms": cold_setup_nd_ms,
        "untriggered_all": _agg([r for r in rows if not r["jvp_did_project"]]),
        "triggered_synthetic": _agg([r for r in rows if r["suite"] == "synthetic_sweep" and r["jvp_did_project"]]),
        "triggered_real_grpo": _agg([r for r in rows if r["suite"] == "real_grpo_adamw" and r["jvp_did_project"]]),
        "triggered_all": _agg([r for r in rows if r["jvp_did_project"]]),
        "all_cases": _agg(rows),
    }

    md_lines = [
        f"# Same-Input Projector A/B: `tangent_jvp` (v1.1) vs. `newton_dykstra` (v1.2) ({args.model})",
        "",
        f"- **Device / SDPA:** `{sdpa_info}` | **Precision:** `base_dtype={resolved_dtype}`, `tf32={tf32_active}` | **Seed:** `{args.seed}` | **Repeats:** `{args.repeats}` (alternating arm order)",
        f"- **Witnesses:** " + ", ".join(f"`{name}` ({len(raw):,} B)" for name, raw in witnesses_bytes),
        f"- **Cold Witness Setup (excluded from steady-state timings):** `tangent_jvp={cold_setup_jvp_ms:.2f} ms` (includes `tail_ids`), `newton_dykstra={cold_setup_nd_ms:.2f} ms`",
        f"- **Tail Path Documentation:** Both arms share causal-trimmed probes and `|V_k|`-column `index_fill` for pre/post checks; only legacy `tangent_jvp`'s `vmap(jvp)` closure retains `tail_ids.index_select` under `SDPBackend.MATH`.",
        "",
        "## 1. Steady-State Timing, Delta VRAM, Feasibility & Preserved-Step Summary",
        "",
        "| Regime | N | Trig Agree | JVP/ND Feas | ND Bisect | JVP Time | ND Time | Speedup | JVP/ND ΔVRAM (Peak) | Preserved Frac (J/N) | Cos |",
        "|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for label, key in (
        ("Untriggered (All)", "untriggered_all"),
        ("Triggered (Synthetic)", "triggered_synthetic"),
        ("Triggered (Real GRPO/AdamW)", "triggered_real_grpo"),
        ("Triggered (All)", "triggered_all"),
    ):
        a = summary[key]
        if a["count"] == 0:
            md_lines.append(f"| **{label}** | 0 | — | — | — | — | — | — | — | — | — |")
        else:
            md_lines.append(
                f"| **{label}** | {a['count']} | {a['trigger_agree_count']}/{a['count']} | "
                f"{a['jvp_feasible_count']}/{a['nd_feasible_count']} of {a['count']} | "
                f"{a['nd_bisection_count']}/{a['count']} | "
                f"{a['mean_jvp_wall_ms']:.1f} ms | {a['mean_nd_wall_ms']:.1f} ms | "
                f"**{a['mean_speedup_x']:.1f}×** | "
                f"{a['max_jvp_delta_peak_mem_mb']:.0f} ({a['max_jvp_peak_mem_mb']:.0f}) / "
                f"{a['max_nd_delta_peak_mem_mb']:.0f} ({a['max_nd_peak_mem_mb']:.0f}) MB | "
                f"{a['mean_jvp_preserved_prop_frac']:.3f} / {a['mean_nd_preserved_prop_frac']:.3f} | "
                f"{a['mean_step_cosine_sim']:.4f} |"
            )

    t_agg = summary["triggered_all"]
    if t_agg["count"] > 0 and t_agg["max_nd_qp_primal_feas_res"] is not None:
        md_lines.extend(
            [
                "",
                f"- **Half-Space QP Convergence & Max KKT Residuals (triggered):** "
                f"`{t_agg['nd_qp_converged_count']}/{t_agg['count']}` converged; "
                f"primal feas `{t_agg['max_nd_qp_primal_feas_res']:.2e}`, "
                f"comp `{t_agg['max_nd_qp_comp_res']:.2e}`, "
                f"stationarity (fp32 cast) `{t_agg['max_nd_qp_stationarity_res']:.2e}`.",
            ]
        )

    md_lines.extend(
        [
            "",
            "## 2. Per-Update Breakdown (Safeguard, Rank, Curvature & Timing)",
            "",
            "| Case | Suite | `c_prop` | JVP Rank | ND Pre-BT `c` | BT Frac | `c_post` (J/N) | Preserved (J/N) | `||h_perp||^2` | Time JVP / ND | Speedup |",
            "|---|---|---:|---|---:|---:|---|---|---:|---|---:|",
        ]
    )
    for r in rows:
        perp_s = f"{r['nd_max_perp_energy']:.2e}" if r["nd_max_perp_energy"] is not None else "—"
        bt_s = f"{r['nd_bisect_frac']:.3f}*" if r["nd_used_bisection"] else "1.000"
        rk_s = (
            f"{r['jvp_tangent_numerical_rank']}/{r['jvp_tangent_candidate_count']}"
            if r["jvp_tangent_candidate_count"] is not None
            else "—"
        )
        md_lines.append(
            f"| {r['case_id']} | {r['suite']} | {r['max_c_prop']:+.4f} | {rk_s} | "
            f"{r['nd_pre_bisect_max_c']:+.5f} | {bt_s} | "
            f"{r['jvp_max_c_post']:+.5f} / {r['nd_max_c_post']:+.5f} | "
            f"{r['jvp_preserved_prop_frac']:.3f} / {r['nd_preserved_prop_frac']:.3f} | "
            f"{perp_s} | {r['jvp_wall_ms_mean']:.1f} / {r['nd_wall_ms_mean']:.1f} ms | "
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
                "sdpa_info": sdpa_info,
                "resolved_base_dtype": resolved_dtype,
                "tf32_active": tf32_active,
                "tail_paths": {
                    "pre_post_checks": "index_fill(|V_k|)",
                    "newton_dykstra_backward": "index_fill(|V_k|)",
                    "tangent_jvp_closure": "tail_ids.index_select(V - |V_k|) under SDPBackend.MATH",
                },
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