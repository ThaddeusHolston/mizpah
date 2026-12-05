"""
bench_hf_sft_then_grpo.py — Continual SFT -> Reference-Free Ellipsoid-GRPO Benchmark.

Runs continual SFT on SST-2 (Stage 0) and AG News (Stage 1) using MIZPAH-NL-LORA,
sealing <= 64 KB/task witnesses for both skills. From that exact post-Stage-1
checkpoint, compares two Stage 2 RL arms on BoolQ:
  1. Unconstrained GRPO (beta_KL = 0, no prior-task constraints)
  2. Ellipsoid-GRPO     (beta_KL = 0, constrained by the sealed SST-2 + AG News witnesses)

Measures new-task BoolQ reward/accuracy and prior-task retention (SST-2, AG News),
including the exact CE decomposition:
    CE_full(z, y) = Verb_NLL(z, y) + softplus(z_tail - z_{V_k})
exporting JSON and Markdown summary tables.

Usage:
    python bench_hf_sft_then_grpo.py
    python bench_hf_sft_then_grpo.py --model Qwen/Qwen2.5-0.5B --base-dtype bf16 --seeds 42 43 44
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from datasets import load_dataset
from peft import LoraConfig, get_peft_model
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from mizpah_hf_peft import (
    ISO_MEMORY_CAP_BYTES,
    MizpahHFConfig,
    MizpahHFPeftTrainer,
    MizpahHFWitness,
    _PreHeadProbeModule,
    _deterministic_probe_mode,
    _make_attention_mask,
    calibrate_hf_peft_witness,
    resolve_hf_backbone_and_head,
)


# ---------------------------------------------------------------------------
# 0. Precision Helpers (TF32 & Optional bf16 Base Model)
# ---------------------------------------------------------------------------


def _configure_cuda_precision(device: torch.device, enable_tf32: bool) -> bool:
    if device.type != "cuda":
        return False
    torch.backends.cuda.matmul.allow_tf32 = bool(enable_tf32)
    torch.backends.cudnn.allow_tf32 = bool(enable_tf32)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high" if enable_tf32 else "highest")
    return bool(enable_tf32)


def _resolve_base_dtype(base_dtype_name: str, device: torch.device) -> Tuple[torch.dtype, str]:
    if base_dtype_name == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            print(
                "[Warn] Current CUDA GPU does not natively support bf16; falling back to fp32.",
                flush=True,
            )
            return torch.float32, "fp32"
        return torch.bfloat16, "bf16"
    return torch.float32, "fp32"


# ---------------------------------------------------------------------------
# 1. Dataset Loading (SST-2, AG News for SFT; BoolQ for GRPO)
# ---------------------------------------------------------------------------


@dataclass
class TaskSplit:
    input_ids: torch.Tensor       # (N, L) int64 — prompt + target token
    attention_mask: torch.Tensor  # (N, L) int64
    labels: torch.Tensor          # (N, L) int64 — -100 except at target position
    eval_pos: torch.Tensor        # (N,)   int64 — position predicting target token
    target_ids: torch.Tensor      # (N,)   int64 — vocab ID of target token
    class_indices: torch.Tensor   # (N,)   int64 — 0..C-1 class index


@dataclass
class ContinualTask:
    task_id: int
    name: str
    verbalizer_ids: List[int]
    train: TaskSplit
    val: TaskSplit
    test: TaskSplit


@dataclass
class EvalMetrics:
    ce: float         # Full-vocabulary cross-entropy
    vnll: float       # Within-verbalizer NLL: z_{V_k} - z_y
    tail_comp: float  # Tail competition loss: softplus(z_tail - z_{V_k}) = -log p(V_k | x)
    acc: float        # Verbalizer accuracy


def _resolve_single_token_id(tokenizer, candidates: Sequence[str]) -> int:
    for text in candidates:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    raise ValueError(
        f"None of {list(candidates)!r} tokenized to a single token under {type(tokenizer).__name__}."
    )


def _stratified_sample(
    records: Sequence[Tuple[Any, int]],
    n_samples: int,
    seed: int,
) -> List[Tuple[Any, int]]:
    rng = random.Random(seed)
    by_class: Dict[int, List[Tuple[Any, int]]] = defaultdict(list)
    for item, cls in records:
        by_class[int(cls)].append((item, int(cls)))

    classes = sorted(by_class.keys())
    for c in classes:
        rng.shuffle(by_class[c])

    per_class = n_samples // len(classes)
    rem = n_samples % len(classes)
    out: List[Tuple[Any, int]] = []
    for idx, c in enumerate(classes):
        take = per_class + (1 if idx < rem else 0)
        if len(by_class[c]) < take:
            raise ValueError(f"Class {c} has only {len(by_class[c])} examples, need {take}.")
        out.extend(by_class[c][:take])
    rng.shuffle(out)
    return out


def _encode_budgeted_pairs(
    tokenizer,
    records: Sequence[Tuple[Tuple[str, str, str], int]],
    verbalizer_ids: Sequence[int],
    max_len: int,
    pad_token_id: int,
) -> TaskSplit:
    """Truncates only `body` so prefix, '\\nAnswer:' suffix, and target token are preserved."""
    n = len(records)
    input_ids = torch.full((n, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((n, max_len), dtype=torch.long)
    labels = torch.full((n, max_len), -100, dtype=torch.long)
    eval_pos = torch.zeros((n,), dtype=torch.long)
    target_ids = torch.zeros((n,), dtype=torch.long)
    class_indices = torch.zeros((n,), dtype=torch.long)

    bos_ids = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []

    for i, ((prefix, body, suffix), cls_idx) in enumerate(records):
        pre_ids = tokenizer.encode(prefix, add_special_tokens=False)
        body_ids = tokenizer.encode(body, add_special_tokens=False)
        suf_ids = tokenizer.encode(suffix, add_special_tokens=False)
        t_id = int(verbalizer_ids[cls_idx])

        body_budget = max(1, max_len - 1 - len(bos_ids) - len(pre_ids) - len(suf_ids))
        p_ids = bos_ids + pre_ids + body_ids[:body_budget] + suf_ids
        if len(p_ids) + 1 > max_len:
            p_ids = p_ids[-(max_len - 1) :]

        full = p_ids + [t_id]
        seq_l = len(full)
        input_ids[i, :seq_l] = torch.tensor(full, dtype=torch.long)
        attention_mask[i, :seq_l] = 1
        eval_pos[i] = len(p_ids) - 1
        labels[i, len(p_ids)] = t_id
        target_ids[i] = t_id
        class_indices[i] = int(cls_idx)

    return TaskSplit(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        eval_pos=eval_pos,
        target_ids=target_ids,
        class_indices=class_indices,
    )


def load_sft_and_grpo_tasks(
    tokenizer,
    pad_token_id: int,
    max_len: int = 96,
    n_train: int = 500,
    n_val: int = 128,
    n_test: int = 200,
    seed: int = 42,
) -> List[ContinualTask]:
    print(
        f"[Data] Loading sst2, ag_news, boolq (train={n_train}, val={n_val}, "
        f"test={n_test}, max_len={max_len})...",
        flush=True,
    )
    tasks: List[ContinualTask] = []

    # Stage 0: SST-2
    sst_verb = [
        _resolve_single_token_id(tokenizer, [" negative", " Negative", "negative"]),
        _resolve_single_token_id(tokenizer, [" positive", " Positive", "positive"]),
    ]
    ds_sst = load_dataset("nyu-mll/glue", "sst2")
    sst_tr_pool = [(("Review: ", str(r["sentence"]).strip(), "\nAnswer:"), int(r["label"])) for r in ds_sst["train"]]
    sst_te_pool = [(("Review: ", str(r["sentence"]).strip(), "\nAnswer:"), int(r["label"])) for r in ds_sst["validation"]]
    sst_tr_va = _stratified_sample(sst_tr_pool, n_train + n_val, seed=seed + 10)
    sst_te = _stratified_sample(sst_te_pool, n_test, seed=seed + 11)
    tasks.append(
        ContinualTask(
            task_id=0,
            name="sst2",
            verbalizer_ids=sst_verb,
            train=_encode_budgeted_pairs(tokenizer, sst_tr_va[:n_train], sst_verb, max_len, pad_token_id),
            val=_encode_budgeted_pairs(tokenizer, sst_tr_va[n_train:], sst_verb, max_len, pad_token_id),
            test=_encode_budgeted_pairs(tokenizer, sst_te, sst_verb, max_len, pad_token_id),
        )
    )

    # Stage 1: AG News
    ag_verb = [
        _resolve_single_token_id(tokenizer, [" world", " World", "world"]),
        _resolve_single_token_id(tokenizer, [" sports", " Sports", "sports"]),
        _resolve_single_token_id(tokenizer, [" business", " Business", "business"]),
        _resolve_single_token_id(tokenizer, [" tech", " science", " Tech", "tech"]),
    ]
    ds_ag = load_dataset("fancyzhx/ag_news")
    ag_tr_pool = [(("News: ", str(r["text"]).strip(), "\nAnswer:"), int(r["label"])) for r in ds_ag["train"]]
    ag_te_pool = [(("News: ", str(r["text"]).strip(), "\nAnswer:"), int(r["label"])) for r in ds_ag["test"]]
    ag_tr_va = _stratified_sample(ag_tr_pool, n_train + n_val, seed=seed + 20)
    ag_te = _stratified_sample(ag_te_pool, n_test, seed=seed + 21)
    tasks.append(
        ContinualTask(
            task_id=1,
            name="ag_news",
            verbalizer_ids=ag_verb,
            train=_encode_budgeted_pairs(tokenizer, ag_tr_va[:n_train], ag_verb, max_len, pad_token_id),
            val=_encode_budgeted_pairs(tokenizer, ag_tr_va[n_train:], ag_verb, max_len, pad_token_id),
            test=_encode_budgeted_pairs(tokenizer, ag_te, ag_verb, max_len, pad_token_id),
        )
    )

    # Stage 2: BoolQ (RL / GRPO)
    bq_verb = [
        _resolve_single_token_id(tokenizer, [" no", " No", "no"]),
        _resolve_single_token_id(tokenizer, [" yes", " Yes", "yes"]),
    ]
    ds_bq = load_dataset("google/boolq")
    bq_tr_pool = [
        (
            ("Passage: ", str(r["passage"]).strip(), f"\nQuestion: {str(r['question']).strip()}\nAnswer:"),
            1 if bool(r["answer"]) else 0,
        )
        for r in ds_bq["train"]
    ]
    bq_te_pool = [
        (
            ("Passage: ", str(r["passage"]).strip(), f"\nQuestion: {str(r['question']).strip()}\nAnswer:"),
            1 if bool(r["answer"]) else 0,
        )
        for r in ds_bq["validation"]
    ]
    bq_tr_va = _stratified_sample(bq_tr_pool, n_train + n_val, seed=seed + 30)
    bq_te = _stratified_sample(bq_te_pool, n_test, seed=seed + 31)
    tasks.append(
        ContinualTask(
            task_id=2,
            name="boolq",
            verbalizer_ids=bq_verb,
            train=_encode_budgeted_pairs(tokenizer, bq_tr_va[:n_train], bq_verb, max_len, pad_token_id),
            val=_encode_budgeted_pairs(tokenizer, bq_tr_va[n_train:], bq_verb, max_len, pad_token_id),
            test=_encode_budgeted_pairs(tokenizer, bq_te, bq_verb, max_len, pad_token_id),
        )
    )

    return tasks


# ---------------------------------------------------------------------------
# 2. Prompt Slicing, BoolQ Verifiable Reward & Evaluation
# ---------------------------------------------------------------------------


def extract_prompt_batch(
    split: TaskSplit,
    indices: torch.Tensor,
    pad_token_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Slices out the prompt-only prefix (ending at eval_pos, excluding the ground-truth
    answer token) so sample_rollouts generates completions from '\\nAnswer:'.
    Returns (prompt_ids, prompt_mask, class_indices).
    """
    bsz = int(indices.numel())
    rows: List[torch.Tensor] = []
    for idx in indices.tolist():
        p_len = int(split.eval_pos[idx].item()) + 1
        rows.append(split.input_ids[idx, :p_len])

    max_p = max(int(r.numel()) for r in rows)
    p_ids = torch.full((bsz, max_p), pad_token_id, dtype=torch.long)
    p_mask = torch.zeros((bsz, max_p), dtype=torch.long)
    for i, r in enumerate(rows):
        n_tok = int(r.numel())
        p_ids[i, :n_tok] = r
        p_mask[i, :n_tok] = 1

    cls_y = split.class_indices[indices].clone()
    return p_ids, p_mask, cls_y


def score_boolq_completions(
    tokenizer,
    completion_ids: torch.Tensor,
    class_indices: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """
    Verifiable reward for BoolQ completions:
      +1.0 if the first generated word matches ground truth ('yes' or 'no')
      +0.1 format bonus if it starts with the opposite valid yes/no label
       0.0 otherwise (off-format / unrelated tokens)
    Returns (B, G) float32 tensor on completion_ids.device.
    """
    bsz = int(class_indices.numel())
    comp_cpu = completion_ids.detach().cpu().tolist()
    y_cpu = class_indices.detach().cpu().tolist()

    rewards: List[float] = []
    for i in range(bsz):
        target_word = "yes" if y_cpu[i] == 1 else "no"
        for g in range(group_size):
            toks = comp_cpu[i * group_size + g]
            text = tokenizer.decode(toks, skip_special_tokens=True).strip().lower()
            first_word = text.split()[0].strip(".,!?:;\"'") if text else ""
            if first_word == target_word:
                rewards.append(1.0)
            elif first_word in ("yes", "no"):
                rewards.append(0.1)
            else:
                rewards.append(0.0)

    return torch.tensor(rewards, dtype=torch.float32, device=completion_ids.device).view(
        bsz, group_size
    )


@torch.no_grad()
def evaluate_peft_split(
    model: nn.Module,
    split: TaskSplit,
    verbalizer_ids: Sequence[int],
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> EvalMetrics:
    """
    Computes exact CE decomposition on the target verbalizer set V_k:
      CE_full = Verb_NLL + softplus(z_tail - z_{V_k})
    where z_{V_k} = logsumexp_{v in V_k} z_v and z_tail = logsumexp_{v not in V_k} z_v.
    """
    backbone, lm_head, vocab_size = resolve_hf_backbone_and_head(model)
    probe_mod = _PreHeadProbeModule(backbone, lm_head)
    verb_t = torch.tensor(verbalizer_ids, dtype=torch.long, device=device)
    verb_mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    verb_mask[verb_t] = True

    total_ce = 0.0
    total_vnll = 0.0
    total_tail_comp = 0.0
    correct = 0
    total = int(split.input_ids.size(0))

    with _deterministic_probe_mode(model):
        for s in range(0, total, batch_size):
            b_ids = split.input_ids[s : s + batch_size].to(device)
            b_pos = split.eval_pos[s : s + batch_size].to(device)
            b_tgt = split.target_ids[s : s + batch_size].to(device)
            b_cls = split.class_indices[s : s + batch_size].to(device)
            b_mask = _make_attention_mask(b_ids, pad_token_id)

            logits = probe_mod(b_ids, b_mask, b_pos).float()
            total_ce += float(F.cross_entropy(logits, b_tgt, reduction="sum").item())

            v_logits = logits.index_select(-1, verb_t)
            total_vnll += float(F.cross_entropy(v_logits, b_cls, reduction="sum").item())

            z_vk = torch.logsumexp(v_logits, dim=-1)
            z_tail = torch.logsumexp(logits.masked_fill(verb_mask, float("-inf")), dim=-1)
            total_tail_comp += float(F.softplus(z_tail - z_vk).sum().item())

            pred_cls = v_logits.argmax(dim=-1)
            correct += int((pred_cls == b_cls).sum().item())

    inv_n = 1.0 / float(total)
    return EvalMetrics(
        ce=total_ce * inv_n,
        vnll=total_vnll * inv_n,
        tail_comp=total_tail_comp * inv_n,
        acc=correct * inv_n,
    )


@torch.no_grad()
def evaluate_boolq_reward(
    trainer: MizpahHFPeftTrainer,
    tokenizer,
    split: TaskSplit,
    pad_token_id: int,
    eos_token_id: Optional[int],
    gen_len: int,
    eval_samples: int = 64,
    batch_size: int = 16,
    temperature: float = 0.7,
) -> float:
    """Measures mean verifiable BoolQ rollout reward on held-out test prompts."""
    n = min(eval_samples, int(split.input_ids.size(0)))
    total_r = 0.0
    for s in range(0, n, batch_size):
        idx = torch.arange(s, min(s + batch_size, n), dtype=torch.long)
        p_ids, p_mask, cls_y = extract_prompt_batch(split, idx, pad_token_id)
        rollout = trainer.sample_rollouts(
            prompt_ids=p_ids,
            gen_len=gen_len,
            group_size=1,
            prompt_attention_mask=p_mask,
            eos_token_id=eos_token_id,
            temperature=temperature,
        )
        r = score_boolq_completions(tokenizer, rollout.completion_ids, cls_y, group_size=1)
        total_r += float(r.sum().item())
    return total_r / float(n)


# ---------------------------------------------------------------------------
# 3. Single-Seed SFT (SST-2 -> AG News) + Branched GRPO (BoolQ) Runner
# ---------------------------------------------------------------------------


def _snapshot_lora_weights(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


@torch.no_grad()
def _restore_lora_weights(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    for name, param in model.named_parameters():
        if name in state:
            param.copy_(state[name].to(device=param.device, dtype=param.dtype))


def run_seed(
    seed: int,
    tokenizer,
    pad_token_id: int,
    eos_token_id: Optional[int],
    base_dtype: torch.dtype,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    print(f"\n==================== SEED {seed} ====================", flush=True)
    tasks = load_sft_and_grpo_tasks(
        tokenizer=tokenizer,
        pad_token_id=pad_token_id,
        max_len=args.max_len,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        seed=seed,
    )
    sst_task, ag_task, bq_task = tasks

    torch.manual_seed(seed)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=base_dtype
    ).to(device)
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg).to(device)
    # Keep trainable LoRA adapters in FP32 for exact AdamW updates, Boyle-Dykstra, and vmap(jvp)
    for param in peft_model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()

    sft_cfg = MizpahHFConfig(
        lr=args.sft_lr,
        weight_decay=0.0,
        lambda_tr=1e-3,
        enable_post_step_jvp=True,
        project_adamw_momentum=True,
        momentum_proj_tol=0.05,
        momentum_damping=0.5,
        jvp_trigger_tol=1e-4,
        tangent_rank=args.tangent_rank,
        dykstra_sweeps=16,
        max_jvp_iters=args.max_jvp_iters,
    )
    trainer = MizpahHFPeftTrainer(peft_model, sft_cfg, pad_token_id=pad_token_id)

    # --- Shared Phase: Continual SFT on SST-2 (Stage 0) -> AG News (Stage 1) ---
    gen_sft = torch.Generator().manual_seed(seed + 1000)
    witnesses_bytes: List[Tuple[str, bytes]] = []
    witnesses: List[MizpahHFWitness] = []
    pre_rl_metrics: Dict[str, EvalMetrics] = {}

    for stage_idx, task in enumerate((sst_task, ag_task)):
        trainer.snapshot_stage_anchor(reset_optimizer=True)
        n_tr = int(task.train.input_ids.size(0))
        jvp_hits = 0
        for _ in range(args.sft_steps):
            perm = torch.randint(0, n_tr, (args.batch_size,), generator=gen_sft)
            b_ids = task.train.input_ids[perm].to(device)
            b_mask = task.train.attention_mask[perm].to(device)
            b_lbl = task.train.labels[perm].to(device)
            rep = trainer.step_sft(b_ids, b_mask, b_lbl, witnesses)
            jvp_hits += int(rep.did_jvp_project)

        w = calibrate_hf_peft_witness(
            model=peft_model,
            train_ids=task.train.input_ids,
            train_eval_pos=task.train.eval_pos,
            val_ids=task.val.input_ids,
            val_eval_pos=task.val.eval_pos,
            val_targets=task.val.target_ids,
            task_id=task.task_id,
            task_name=task.name,
            pad_token_id=pad_token_id,
            d_k=args.d_k,
            max_verbalizer=None,
            eps_k=args.eps_k,
            rho_init=args.al_rho,
        )
        raw = w.to_bytes(enforce_cap=True, max_bytes=ISO_MEMORY_CAP_BYTES)
        witnesses_bytes.append((w.task_name, raw))
        witnesses.append(MizpahHFWitness.from_bytes(raw, device=device, task_name=w.task_name))
        print(
            f"  [Sealed {w.task_name} | seed={seed}] V_k={w.verbalizer_ids.numel()} | "
            f"R_k={float(w.R_k.item()):.3f} | wire={len(raw):,} B ({len(raw)/1024:.2f} KB <= 64.00 KB) "
            f"| val_maxvol={w.maxvol_bound:.3f}",
            flush=True,
        )

        eval_strs = []
        for ev_t in (sst_task, ag_task)[: stage_idx + 1]:
            m = evaluate_peft_split(
                peft_model, ev_t.test, ev_t.verbalizer_ids, pad_token_id, device
            )
            pre_rl_metrics[ev_t.name] = m
            eval_strs.append(
                f"{ev_t.name}={m.acc*100:.1f}% (ce={m.ce:.2f}, vnll={m.vnll:.2f}, tail={m.tail_comp:.2f})"
            )
        print(
            f"  [SFT Stage {stage_idx}:{task.name} | JVP={jvp_hits}/{args.sft_steps}] "
            + " | ".join(eval_strs),
            flush=True,
        )

    # Snapshot exact post-Stage-1 state and pre-RL BoolQ baseline
    post_sft_lora = _snapshot_lora_weights(peft_model)
    bq_pre = evaluate_peft_split(
        peft_model, bq_task.test, bq_task.verbalizer_ids, pad_token_id, device
    )
    bq_pre_reward = evaluate_boolq_reward(
        trainer, tokenizer, bq_task.test, pad_token_id, eos_token_id, args.gen_len
    )
    print(
        f"  [Pre-RL Baseline | seed={seed}] sst2={pre_rl_metrics['sst2'].acc*100:.1f}% "
        f"(tail={pre_rl_metrics['sst2'].tail_comp:.2f}) | "
        f"ag_news={pre_rl_metrics['ag_news'].acc*100:.1f}% "
        f"(tail={pre_rl_metrics['ag_news'].tail_comp:.2f}) | "
        f"boolq_acc={bq_pre.acc*100:.1f}% | boolq_reward={bq_pre_reward:.3f}",
        flush=True,
    )

    # Shared prompt schedule for both GRPO arms
    gen_rl = torch.Generator().manual_seed(seed + 20_000)
    n_bq = int(bq_task.train.input_ids.size(0))
    rl_schedule = [
        torch.randint(0, n_bq, (args.rl_batch_size,), generator=gen_rl)
        for _ in range(args.grpo_steps)
    ]

    arm_results: Dict[str, Dict[str, Any]] = {}
    for arm_name, use_mizpah in (
        ("Unconstrained-GRPO", False),
        ("Ellipsoid-GRPO", True),
    ):
        t0 = time.perf_counter()
        _restore_lora_weights(peft_model, post_sft_lora)
        torch.manual_seed(seed + 99_000)

        rl_cfg = MizpahHFConfig(
            lr=args.rl_lr,
            weight_decay=0.0,
            clip_eps=0.2,
            grpo_epochs=args.grpo_epochs,
            lambda_tr=1e-3 if use_mizpah else 0.0,
            enable_post_step_jvp=use_mizpah,
            project_adamw_momentum=use_mizpah,
            momentum_proj_tol=0.05,
            momentum_damping=0.5,
            jvp_trigger_tol=1e-4,
            tangent_rank=args.tangent_rank,
            dykstra_sweeps=16,
            max_jvp_iters=args.max_jvp_iters,
        )
        rl_trainer = MizpahHFPeftTrainer(peft_model, rl_cfg, pad_token_id=pad_token_id)
        rl_trainer.snapshot_stage_anchor(reset_optimizer=True)

        active_w = (
            [
                MizpahHFWitness.from_bytes(raw, device=device, task_name=name)
                for name, raw in witnesses_bytes
            ]
            if use_mizpah
            else []
        )

        train_rewards: List[float] = []
        jvp_hits = 0

        for idx_batch in rl_schedule:
            p_ids, p_mask, cls_y = extract_prompt_batch(bq_task.train, idx_batch, pad_token_id)
            rollout = rl_trainer.sample_rollouts(
                prompt_ids=p_ids,
                gen_len=args.gen_len,
                group_size=args.group_size,
                prompt_attention_mask=p_mask,
                eos_token_id=eos_token_id,
                temperature=args.temperature,
            )
            rewards = score_boolq_completions(
                tokenizer, rollout.completion_ids, cls_y, group_size=args.group_size
            )
            train_rewards.append(float(rewards.mean().item()))

            rep = rl_trainer.step_grpo(rollout, rewards, active_w)
            jvp_hits += int(rep.did_jvp_project)

        sst_m = evaluate_peft_split(
            peft_model, sst_task.test, sst_task.verbalizer_ids, pad_token_id, device
        )
        ag_m = evaluate_peft_split(
            peft_model, ag_task.test, ag_task.verbalizer_ids, pad_token_id, device
        )
        bq_m = evaluate_peft_split(
            peft_model, bq_task.test, bq_task.verbalizer_ids, pad_token_id, device
        )
        bq_reward = evaluate_boolq_reward(
            rl_trainer, tokenizer, bq_task.test, pad_token_id, eos_token_id, args.gen_len
        )

        sst_pre = pre_rl_metrics["sst2"]
        ag_pre = pre_rl_metrics["ag_news"]

        avg_fgt = 0.5 * ((sst_pre.acc - sst_m.acc) + (ag_pre.acc - ag_m.acc))
        avg_ce_delta = 0.5 * ((sst_m.ce - sst_pre.ce) + (ag_m.ce - ag_pre.ce))
        avg_vnll_delta = 0.5 * ((sst_m.vnll - sst_pre.vnll) + (ag_m.vnll - ag_pre.vnll))
        avg_tail_comp_delta = 0.5 * (
            (sst_m.tail_comp - sst_pre.tail_comp) + (ag_m.tail_comp - ag_pre.tail_comp)
        )
        avg_prior_acc = 0.5 * (sst_m.acc + ag_m.acc)
        max_bytes = max(len(raw) for _, raw in witnesses_bytes) if use_mizpah else 0

        print(
            f"  [{arm_name:<18} | seed={seed} | JVP={jvp_hits}/{args.grpo_steps}] "
            f"sst2={sst_m.acc*100:.1f}% (ce={sst_m.ce:.2f}, vnll={sst_m.vnll:.2f}, tail={sst_m.tail_comp:.2f}) | "
            f"ag_news={ag_m.acc*100:.1f}% (ce={ag_m.ce:.2f}, vnll={ag_m.vnll:.2f}, tail={ag_m.tail_comp:.2f}) | "
            f"boolq_acc={bq_m.acc*100:.1f}% | boolq_r={bq_reward:.3f} (delta={bq_reward - bq_pre_reward:+.3f})",
            flush=True,
        )

        arm_results[arm_name] = {
            "arm": arm_name,
            "seed": seed,
            "sst2_acc": sst_m.acc,
            "sst2_ce": sst_m.ce,
            "sst2_vnll": sst_m.vnll,
            "sst2_tail_comp": sst_m.tail_comp,
            "ag_news_acc": ag_m.acc,
            "ag_news_ce": ag_m.ce,
            "ag_news_vnll": ag_m.vnll,
            "ag_news_tail_comp": ag_m.tail_comp,
            "avg_prior_acc": avg_prior_acc,
            "avg_forgetting": avg_fgt,
            "avg_ce_delta": avg_ce_delta,
            "avg_vnll_delta": avg_vnll_delta,
            "avg_tail_comp_delta": avg_tail_comp_delta,
            "boolq_acc": bq_m.acc,
            "boolq_tail_comp": bq_m.tail_comp,
            "boolq_reward": bq_reward,
            "boolq_reward_delta": bq_reward - bq_pre_reward,
            "mean_train_reward": statistics.mean(train_rewards),
            "max_bytes_per_task": max_bytes,
            "wall_sec": time.perf_counter() - t0,
        }

    return arm_results


# ---------------------------------------------------------------------------
# 4. Aggregation & Markdown / JSON Export
# ---------------------------------------------------------------------------


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def _fmt_bytes(n_bytes: float) -> str:
    if n_bytes == 0:
        return "0 B"
    if n_bytes < 1024:
        return f"{int(round(n_bytes))} B"
    return f"{n_bytes / 1024:.2f} KB"


def render_summary(
    per_arm: Dict[str, List[Dict[str, Any]]],
    args: argparse.Namespace,
    resolved_dtype: str,
    tf32_active: bool,
) -> Tuple[Dict[str, Any], str]:
    summary: Dict[str, Any] = {}
    lines = [
        f"# Continual SFT -> Reference-Free Ellipsoid-GRPO ({args.model})",
        "",
        f"- **Pipeline:** SFT (`sst2` -> `ag_news`) -> GRPO (`boolq`, `beta_KL = 0`)",
        f"- **Precision:** `base_dtype={resolved_dtype}` (`lora=fp32`), `tf32={tf32_active}`",
        f"- **Seeds:** {args.seeds} | **SFT Steps:** {args.sft_steps} (`lr={args.sft_lr}`) | **GRPO Steps:** {args.grpo_steps} (`lr={args.rl_lr}`, `G={args.group_size}`, `epochs={args.grpo_epochs}`)",
        f"- **MIZPAH:** `d_k={args.d_k}`, `V_k=minimal`, `eps_k={args.eps_k}`, `r_tan={args.tangent_rank}`",
        f"- **CE Decomposition:** `Prior CE Delta = Prior Verb NLL Delta + Prior Tail Comp Delta`, where `Tail Comp = softplus(z_tail - z_{{V_k}}) = -log p(V_k | x)`",
        "",
        "| Method | SST-2 Acc | AG News Acc | Avg Prior Forget | Prior CE Delta | Prior Verb NLL Delta | Prior Tail Comp Delta | BoolQ Acc | BoolQ Reward | Reward Delta | Memory / Task |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for arm in ("Unconstrained-GRPO", "Ellipsoid-GRPO"):
        runs = per_arm[arm]
        s_m, s_s = _mean_std([r["sst2_acc"] * 100 for r in runs])
        a_m, a_s = _mean_std([r["ag_news_acc"] * 100 for r in runs])
        f_m, f_s = _mean_std([r["avg_forgetting"] * 100 for r in runs])
        c_m, c_s = _mean_std([r["avg_ce_delta"] for r in runs])
        v_m, v_s = _mean_std([r["avg_vnll_delta"] for r in runs])
        t_m, t_s = _mean_std([r["avg_tail_comp_delta"] for r in runs])
        ba_m, ba_s = _mean_std([r["boolq_acc"] * 100 for r in runs])
        br_m, br_s = _mean_std([r["boolq_reward"] for r in runs])
        bd_m, bd_s = _mean_std([r["boolq_reward_delta"] for r in runs])
        mem_m = statistics.mean([r["max_bytes_per_task"] for r in runs])

        summary[arm] = {
            "sst2_acc_pct": {"mean": s_m, "std": s_s},
            "ag_news_acc_pct": {"mean": a_m, "std": a_s},
            "avg_forgetting_pct": {"mean": f_m, "std": f_s},
            "avg_ce_delta": {"mean": c_m, "std": c_s},
            "avg_vnll_delta": {"mean": v_m, "std": v_s},
            "avg_tail_comp_delta": {"mean": t_m, "std": t_s},
            "boolq_acc_pct": {"mean": ba_m, "std": ba_s},
            "boolq_reward": {"mean": br_m, "std": br_s},
            "boolq_reward_delta": {"mean": bd_m, "std": bd_s},
            "max_bytes_per_task": int(round(mem_m)),
        }
        lines.append(
            f"| **{arm}** | {s_m:.1f} +/- {s_s:.1f}% | {a_m:.1f} +/- {a_s:.1f}% | "
            f"{f_m:+.1f} +/- {f_s:.1f}% | {c_m:+.3f} +/- {c_s:.3f} | "
            f"{v_m:+.3f} +/- {v_s:.3f} | {t_m:+.3f} +/- {t_s:.3f} | "
            f"{ba_m:.1f} +/- {ba_s:.1f}% | **{br_m:.3f} +/- {br_s:.3f}** | "
            f"{bd_m:+.3f} +/- {bd_s:.3f} | {_fmt_bytes(mem_m)} |"
        )

    return summary, "\n".join(lines) + "\n"


def main() -> None:
    is_cpu = not torch.cuda.is_available()
    parser = argparse.ArgumentParser(description="Continual SFT -> Reference-Free Ellipsoid-GRPO Benchmark")
    parser.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--base-dtype", type=str, choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--no-tf32", action="store_true", help="Disable CUDA TF32 Tensor Cores.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--sft-steps", type=int, default=15 if is_cpu else 30)
    parser.add_argument("--grpo-steps", type=int, default=10 if is_cpu else 25)
    parser.add_argument("--batch-size", type=int, default=4 if is_cpu else 8)
    parser.add_argument("--rl-batch-size", type=int, default=2 if is_cpu else 4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--gen-len", type=int, default=4)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max-len", type=int, default=64 if is_cpu else 96)
    parser.add_argument("--n-train", type=int, default=500)
    parser.add_argument("--n-val", type=int, default=64 if is_cpu else 128)
    parser.add_argument("--n-test", type=int, default=100 if is_cpu else 200)
    parser.add_argument("--sft-lr", type=float, default=3e-4)
    parser.add_argument("--rl-lr", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--d-k", type=int, default=8 if is_cpu else 16)
    parser.add_argument("--tangent-rank", type=int, default=8 if is_cpu else 12)
    parser.add_argument("--max-jvp-iters", type=int, default=1 if is_cpu else 2)
    parser.add_argument("--eps-k", type=float, default=0.35)
    parser.add_argument("--al-rho", type=float, default=10.0)
    parser.add_argument("--out-json", type=str, default="results/hf_sft_then_grpo_smollm2_135m.json")
    parser.add_argument("--out-md", type=str, default="results/hf_sft_then_grpo_smollm2_135m.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf32_active = _configure_cuda_precision(device, enable_tf32=not args.no_tf32)
    base_dtype, resolved_dtype = _resolve_base_dtype(args.base_dtype, device)
    print(
        f"Device={device} | Model={args.model} | base_dtype={resolved_dtype} (lora=fp32) | "
        f"tf32={tf32_active} | Seeds={args.seeds} | sft_steps={args.sft_steps} | "
        f"grpo_steps={args.grpo_steps} | G={args.group_size} | eps_k={args.eps_k}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None

    per_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for seed in args.seeds:
        res = run_seed(seed, tokenizer, pad_id, eos_id, base_dtype, args, device)
        for arm_name, metrics in res.items():
            per_arm[arm_name].append(metrics)

    summary, md_table = render_summary(per_arm, args, resolved_dtype, tf32_active)
    print("\n" + md_table, flush=True)

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(
        json.dumps(
            {
                "config": vars(args),
                "resolved_base_dtype": resolved_dtype,
                "tf32_active": tf32_active,
                "device": str(device),
                "summary": summary,
                "runs": dict(per_arm),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    out_md.write_text(md_table, encoding="utf-8")
    print(f"Saved JSON -> {out_json}\nSaved Markdown -> {out_md}", flush=True)


if __name__ == "__main__":
    main()