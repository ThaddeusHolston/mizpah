"""
bench_hf_paper.py — Multi-Seed Continual LLM Benchmark for MIZPAH-NL-LORA (v1.1).

Evaluates 4 continual LoRA methods across 3 real HuggingFace benchmarks
(SST-2 -> AG News -> BoolQ) with a shared "Answer:" readout cue across multiple seeds:
  1. MIZPAH-NL-LORA (<= 64 KB/task wire-audited witnesses + P_perp + SDPBackend.MATH JVP)
  2. SEQ-LoRA       (unconstrained sequential LoRA)
  3. O-LoRA         (merged per-task adapters + orthogonal A_i subspace regularization)
  4. ER-IsoByte     (stratified experience replay strictly capped to MIZPAH's byte footprint)

Logs the exact cross-entropy decomposition:
    CE_full(z, y) = Verb_NLL(z, y) + softplus(z_tail - z_{V_k})
where softplus(z_tail - z_{V_k}) = -log p(V_k | x) is the exact inter-task tail
competition loss. Exports per-seed trajectories and mean +/- std tables to JSON and Markdown.

Usage (L4/A100 GPU recommended for full 3-seed paper tables):
    python bench_hf_paper.py
    python bench_hf_paper.py --seeds 42 43 44 --steps 30 --n-train 500 --n-test 200
    python bench_hf_paper.py --model Qwen/Qwen2.5-0.5B --base-dtype bf16 --steps 30 --eps-k 0.50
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


def _cast_trainable_to_fp32(model: nn.Module) -> None:
    """Keep LoRA parameters in FP32 for exact AdamW updates, Boyle-Dykstra, and vmap(jvp)."""
    for param in model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()


# ---------------------------------------------------------------------------
# 1. Real HuggingFace Datasets (SST-2, AG News, BoolQ) with Shared Cue
# ---------------------------------------------------------------------------


@dataclass
class TaskSplit:
    input_ids: torch.Tensor       # (N, L) int64 — includes target token at eval_pos + 1
    attention_mask: torch.Tensor  # (N, L) int64
    labels: torch.Tensor          # (N, L) int64 — -100 everywhere except eval_pos + 1
    eval_pos: torch.Tensor        # (N,)   int64 — position predicting the answer token
    target_ids: torch.Tensor      # (N,)   int64 — vocab ID of the answer token
    class_indices: torch.Tensor   # (N,)   int64 — 0..C-1 class label for stratified ER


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
            raise ValueError(
                f"Class {c} has only {len(by_class[c])} examples, need {take}."
            )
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
    """
    Each record carries ((prefix, body, suffix), class_idx).
    Only `body` is truncated so `prefix`, `suffix` (including '\\nAnswer:'), and the
    target verbalizer token are never clipped.
    """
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

        # Reserve 1 slot for target token + bos + prefix + suffix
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


def load_real_continual_tasks(
    tokenizer,
    pad_token_id: int,
    max_len: int = 96,
    n_train: int = 500,
    n_val: int = 128,
    n_test: int = 200,
    seed: int = 42,
) -> List[ContinualTask]:
    """Loads disjoint train/val/test splits for SST-2, AG News, and BoolQ."""
    print(
        f"[Data] Loading nyu-mll/glue (sst2), fancyzhx/ag_news, google/boolq "
        f"(train={n_train}, val={n_val}, test={n_test}, max_len={max_len})...",
        flush=True,
    )
    tasks: List[ContinualTask] = []

    # Task 0: SST-2 (Sentiment)
    sst_verb = [
        _resolve_single_token_id(tokenizer, [" negative", " Negative", "negative"]),
        _resolve_single_token_id(tokenizer, [" positive", " Positive", "positive"]),
    ]
    ds_sst = load_dataset("nyu-mll/glue", "sst2")
    sst_tr_pool = [
        (("Review: ", str(row["sentence"]).strip(), "\nAnswer:"), int(row["label"]))
        for row in ds_sst["train"]
    ]
    sst_te_pool = [
        (("Review: ", str(row["sentence"]).strip(), "\nAnswer:"), int(row["label"]))
        for row in ds_sst["validation"]
    ]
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

    # Task 1: AG News (4-way Topic)
    ag_verb = [
        _resolve_single_token_id(tokenizer, [" world", " World", "world"]),
        _resolve_single_token_id(tokenizer, [" sports", " Sports", "sports"]),
        _resolve_single_token_id(tokenizer, [" business", " Business", "business"]),
        _resolve_single_token_id(tokenizer, [" tech", " science", " Tech", "tech"]),
    ]
    ds_ag = load_dataset("fancyzhx/ag_news")
    ag_tr_pool = [
        (("News: ", str(row["text"]).strip(), "\nAnswer:"), int(row["label"]))
        for row in ds_ag["train"]
    ]
    ag_te_pool = [
        (("News: ", str(row["text"]).strip(), "\nAnswer:"), int(row["label"]))
        for row in ds_ag["test"]
    ]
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

    # Task 2: BoolQ (Reading Comprehension Yes/No)
    bq_verb = [
        _resolve_single_token_id(tokenizer, [" no", " No", "no"]),
        _resolve_single_token_id(tokenizer, [" yes", " Yes", "yes"]),
    ]
    ds_bq = load_dataset("google/boolq")
    bq_tr_pool = [
        (
            ("Passage: ", str(row["passage"]).strip(), f"\nQuestion: {str(row['question']).strip()}\nAnswer:"),
            1 if bool(row["answer"]) else 0,
        )
        for row in ds_bq["train"]
    ]
    bq_te_pool = [
        (
            ("Passage: ", str(row["passage"]).strip(), f"\nQuestion: {str(row['question']).strip()}\nAnswer:"),
            1 if bool(row["answer"]) else 0,
        )
        for row in ds_bq["validation"]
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
# 2. Shared Evaluation & Model Builders
# ---------------------------------------------------------------------------


def _build_peft_model(
    model_name: str,
    lora_rank: int,
    base_dtype: torch.dtype,
    seed: int,
    device: torch.device,
) -> nn.Module:
    torch.manual_seed(seed)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=base_dtype
    ).to(device)
    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg).to(device)
    _cast_trainable_to_fp32(peft_model)
    return peft_model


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


def _summarize_seed_matrices(
    arm_name: str,
    seed: int,
    tasks: Sequence[ContinualTask],
    acc_matrix: List[List[float]],
    ce_matrix: List[List[float]],
    vnll_matrix: List[List[float]],
    tail_comp_matrix: List[List[float]],
    bytes_per_task: List[int],
    wall_sec: float,
) -> Dict[str, Any]:
    n_tasks = len(tasks)
    final_accs = acc_matrix[-1]
    final_ces = ce_matrix[-1]
    final_vnlls = vnll_matrix[-1]
    final_tail_comps = tail_comp_matrix[-1]

    avg_acc = sum(final_accs) / n_tasks
    forgetting = [acc_matrix[k][k] - final_accs[k] for k in range(n_tasks - 1)]
    ce_deltas = [final_ces[k] - ce_matrix[k][k] for k in range(n_tasks - 1)]
    vnll_deltas = [final_vnlls[k] - vnll_matrix[k][k] for k in range(n_tasks - 1)]
    tail_comp_deltas = [
        final_tail_comps[k] - tail_comp_matrix[k][k] for k in range(n_tasks - 1)
    ]

    return {
        "arm": arm_name,
        "seed": seed,
        "task_names": [t.name for t in tasks],
        "final_accs": final_accs,
        "final_ces": final_ces,
        "final_vnlls": final_vnlls,
        "final_tail_comps": final_tail_comps,
        "avg_acc": avg_acc,
        "avg_forgetting": sum(forgetting) / len(forgetting),
        "avg_ce_delta": sum(ce_deltas) / len(ce_deltas),
        "avg_vnll_delta": sum(vnll_deltas) / len(vnll_deltas),
        "avg_tail_comp_delta": sum(tail_comp_deltas) / len(tail_comp_deltas),
        "max_bytes_per_task": max(bytes_per_task) if bytes_per_task else 0,
        "bytes_per_task": bytes_per_task,
        "acc_matrix": acc_matrix,
        "ce_matrix": ce_matrix,
        "vnll_matrix": vnll_matrix,
        "tail_comp_matrix": tail_comp_matrix,
        "wall_sec": wall_sec,
    }


def _make_batch_schedule(
    tasks: Sequence[ContinualTask],
    steps: int,
    batch_size: int,
    seed: int,
) -> List[List[torch.Tensor]]:
    """Shared mini-batch index schedule so all 4 arms see identical batches per seed."""
    gen = torch.Generator().manual_seed(seed + 10_000)
    schedule: List[List[torch.Tensor]] = []
    for task in tasks:
        n_tr = int(task.train.input_ids.size(0))
        stage_batches = [
            torch.randint(0, n_tr, (batch_size,), generator=gen) for _ in range(steps)
        ]
        schedule.append(stage_batches)
    return schedule


# ---------------------------------------------------------------------------
# 3. Four Continual Learning Arms
# ---------------------------------------------------------------------------


def run_mizpah_or_seq(
    arm_name: str,
    use_mizpah: bool,
    tasks: Sequence[ContinualTask],
    batch_schedule: Sequence[Sequence[torch.Tensor]],
    pad_token_id: int,
    base_dtype: torch.dtype,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    peft_model = _build_peft_model(args.model, args.lora_rank, base_dtype, seed, device)
    cfg = MizpahHFConfig(
        lr=args.lr,
        weight_decay=0.0,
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
    trainer = MizpahHFPeftTrainer(peft_model, cfg, pad_token_id=pad_token_id)

    witnesses: List[MizpahHFWitness] = []
    bytes_per_task: List[int] = []
    acc_matrix, ce_matrix, vnll_matrix, tail_comp_matrix = [], [], [], []

    for stage_idx, task in enumerate(tasks):
        trainer.snapshot_stage_anchor(reset_optimizer=True)
        jvp_hits = 0

        for perm in batch_schedule[stage_idx]:
            b_ids = task.train.input_ids[perm].to(device)
            b_mask = task.train.attention_mask[perm].to(device)
            b_lbl = task.train.labels[perm].to(device)
            rep = trainer.step_sft(b_ids, b_mask, b_lbl, witnesses if use_mizpah else [])
            jvp_hits += int(rep.did_jvp_project)

        if use_mizpah and stage_idx < len(tasks) - 1:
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
                max_verbalizer=args.max_verbalizer,
                eps_k=args.eps_k,
                rho_init=args.al_rho,
            )
            raw = w.to_bytes(enforce_cap=True, max_bytes=ISO_MEMORY_CAP_BYTES)
            w = MizpahHFWitness.from_bytes(raw, device=device, task_name=w.task_name)
            witnesses.append(w)
            bytes_per_task.append(len(raw))
            print(
                f"  [Sealed {w.task_name} | seed={seed}] V_k={w.verbalizer_ids.numel()} | "
                f"R_k={float(w.R_k.item()):.3f} | wire={len(raw):,} B "
                f"({len(raw)/1024:.2f} KB <= 64.00 KB) | val_maxvol={w.maxvol_bound:.3f}",
                flush=True,
            )

        s_accs, s_ces, s_vnlls, s_tails = [], [], [], []
        for ev_t in tasks[: stage_idx + 1]:
            m = evaluate_peft_split(
                peft_model, ev_t.test, ev_t.verbalizer_ids, pad_token_id, device
            )
            s_ces.append(m.ce)
            s_vnlls.append(m.vnll)
            s_tails.append(m.tail_comp)
            s_accs.append(m.acc)
        acc_matrix.append(s_accs)
        ce_matrix.append(s_ces)
        vnll_matrix.append(s_vnlls)
        tail_comp_matrix.append(s_tails)

        summary = " | ".join(
            f"{tasks[k].name}={s_accs[k]*100:.1f}% (ce={s_ces[k]:.2f}, vnll={s_vnlls[k]:.2f}, tail={s_tails[k]:.2f})"
            for k in range(stage_idx + 1)
        )
        print(
            f"  [{arm_name} | seed={seed} | stage {stage_idx}:{task.name} | JVP={jvp_hits}/{args.steps}] {summary}",
            flush=True,
        )

    return _summarize_seed_matrices(
        arm_name,
        seed,
        tasks,
        acc_matrix,
        ce_matrix,
        vnll_matrix,
        tail_comp_matrix,
        bytes_per_task,
        time.perf_counter() - t0,
    )


def run_olora(
    tasks: Sequence[ContinualTask],
    batch_schedule: Sequence[Sequence[torch.Tensor]],
    pad_token_id: int,
    base_dtype: torch.dtype,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """
    O-LoRA (Wang et al., EMNLP 2023): trains a fresh (A_t, B_t) adapter per task
    with orthogonality penalty sum_{i<t} ||A_i A_t^T||_F^2 + l2 regularization, then
    merges the finished adapter into the base weights while retaining A_i subspaces.
    """
    t0 = time.perf_counter()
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

    past_A_bank: List[Dict[str, torch.Tensor]] = []
    bytes_per_task: List[int] = []
    acc_matrix, ce_matrix, vnll_matrix, tail_comp_matrix = [], [], [], []
    peft_model: Optional[nn.Module] = None

    for stage_idx, task in enumerate(tasks):
        torch.manual_seed(seed + stage_idx * 100)
        peft_model = get_peft_model(base_model, lora_cfg).to(device)
        _cast_trainable_to_fp32(peft_model)
        trainable = [p for p in peft_model.parameters() if p.requires_grad]
        curr_A = {
            name: p
            for name, p in peft_model.named_parameters()
            if p.requires_grad and "lora_A" in name
        }
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

        for perm in batch_schedule[stage_idx]:
            peft_model.train()
            optimizer.zero_grad(set_to_none=False)
            b_ids = task.train.input_ids[perm].to(device)
            b_mask = task.train.attention_mask[perm].to(device)
            b_lbl = task.train.labels[perm].to(device)

            out = peft_model(
                input_ids=b_ids, attention_mask=b_mask, labels=b_lbl, use_cache=False
            )
            loss = out.loss.float()

            if past_A_bank and args.olora_lambda1 > 0.0:
                orth_loss = torch.zeros((), dtype=torch.float32, device=device)
                for prev_A_dict in past_A_bank:
                    for name, a_curr in curr_A.items():
                        a_prev = prev_A_dict[name]
                        orth_loss = orth_loss + torch.matmul(a_prev, a_curr.T).square().sum()
                loss = loss + args.olora_lambda1 * orth_loss

            if args.olora_lambda2 > 0.0:
                l2_loss = torch.zeros((), dtype=torch.float32, device=device)
                for p in trainable:
                    l2_loss = l2_loss + p.square().sum()
                loss = loss + args.olora_lambda2 * l2_loss

            loss.backward()
            optimizer.step()

        s_accs, s_ces, s_vnlls, s_tails = [], [], [], []
        for ev_t in tasks[: stage_idx + 1]:
            m = evaluate_peft_split(
                peft_model, ev_t.test, ev_t.verbalizer_ids, pad_token_id, device
            )
            s_ces.append(m.ce)
            s_vnlls.append(m.vnll)
            s_tails.append(m.tail_comp)
            s_accs.append(m.acc)
        acc_matrix.append(s_accs)
        ce_matrix.append(s_ces)
        vnll_matrix.append(s_vnlls)
        tail_comp_matrix.append(s_tails)

        summary = " | ".join(
            f"{tasks[k].name}={s_accs[k]*100:.1f}% (ce={s_ces[k]:.2f}, vnll={s_vnlls[k]:.2f}, tail={s_tails[k]:.2f})"
            for k in range(stage_idx + 1)
        )
        print(
            f"  [O-LoRA | seed={seed} | stage {stage_idx}:{task.name}] {summary}",
            flush=True,
        )

        if stage_idx < len(tasks) - 1:
            saved_A = {name: p.detach().clone() for name, p in curr_A.items()}
            subspace_bytes = sum(t.numel() * t.element_size() for t in saved_A.values())
            past_A_bank.append(saved_A)
            bytes_per_task.append(subspace_bytes)
            base_model = peft_model.merge_and_unload()

    return _summarize_seed_matrices(
        "O-LoRA",
        seed,
        tasks,
        acc_matrix,
        ce_matrix,
        vnll_matrix,
        tail_comp_matrix,
        bytes_per_task,
        time.perf_counter() - t0,
    )


def _pack_stratified_er_buffer(
    split: TaskSplit,
    byte_budget: int,
    seed: int,
) -> Tuple[TaskSplit, int]:
    """
    Packs a stratified subset of raw examples strictly within `byte_budget`.
    Wire cost per example: input_ids (L * 4 B int32) + eval_pos (2 B int16) + target_id (4 B int32).
    """
    seq_len = int(split.input_ids.size(1))
    header_bytes = 8
    bytes_per_ex = seq_len * 4 + 2 + 4
    k_cap = max(1, (byte_budget - header_bytes) // bytes_per_ex)

    rng = random.Random(seed)
    by_cls: Dict[int, List[int]] = defaultdict(list)
    for idx in range(int(split.input_ids.size(0))):
        by_cls[int(split.class_indices[idx].item())].append(idx)
    classes = sorted(by_cls.keys())
    for c in classes:
        rng.shuffle(by_cls[c])

    chosen: List[int] = []
    ptr = 0
    while len(chosen) < k_cap:
        added = False
        for c in classes:
            if ptr < len(by_cls[c]) and len(chosen) < k_cap:
                chosen.append(by_cls[c][ptr])
                added = True
        if not added:
            break
        ptr += 1

    idx_t = torch.tensor(chosen, dtype=torch.long)
    actual_bytes = header_bytes + len(chosen) * bytes_per_ex
    buf = TaskSplit(
        input_ids=split.input_ids[idx_t].clone(),
        attention_mask=split.attention_mask[idx_t].clone(),
        labels=split.labels[idx_t].clone(),
        eval_pos=split.eval_pos[idx_t].clone(),
        target_ids=split.target_ids[idx_t].clone(),
        class_indices=split.class_indices[idx_t].clone(),
    )
    return buf, actual_bytes


def run_er_isobyte(
    tasks: Sequence[ContinualTask],
    batch_schedule: Sequence[Sequence[torch.Tensor]],
    byte_budgets: Sequence[int],
    pad_token_id: int,
    base_dtype: torch.dtype,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Iso-byte Experience Replay strictly matched to MIZPAH-NL-LORA's wire footprint."""
    t0 = time.perf_counter()
    peft_model = _build_peft_model(args.model, args.lora_rank, base_dtype, seed, device)
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

    replay_buffers: List[TaskSplit] = []
    bytes_per_task: List[int] = []
    acc_matrix, ce_matrix, vnll_matrix, tail_comp_matrix = [], [], [], []
    er_gen = torch.Generator().manual_seed(seed + 50_000)

    for stage_idx, task in enumerate(tasks):
        optimizer.state.clear()

        if replay_buffers:
            rep_ids = torch.cat([b.input_ids for b in replay_buffers], dim=0)
            rep_mask = torch.cat([b.attention_mask for b in replay_buffers], dim=0)
            rep_lbl = torch.cat([b.labels for b in replay_buffers], dim=0)
            n_rep = int(rep_ids.size(0))
        else:
            rep_ids = rep_mask = rep_lbl = None
            n_rep = 0

        for perm in batch_schedule[stage_idx]:
            peft_model.train()
            optimizer.zero_grad(set_to_none=False)
            b_ids = task.train.input_ids[perm].to(device)
            b_mask = task.train.attention_mask[perm].to(device)
            b_lbl = task.train.labels[perm].to(device)

            loss_curr = peft_model(
                input_ids=b_ids, attention_mask=b_mask, labels=b_lbl, use_cache=False
            ).loss.float()

            if n_rep > 0 and rep_ids is not None:
                r_idx = torch.randint(0, n_rep, (args.batch_size,), generator=er_gen)
                r_ids = rep_ids[r_idx].to(device)
                r_mask = rep_mask[r_idx].to(device)
                r_lbl = rep_lbl[r_idx].to(device)
                loss_rep = peft_model(
                    input_ids=r_ids, attention_mask=r_mask, labels=r_lbl, use_cache=False
                ).loss.float()
                loss = 0.5 * loss_curr + 0.5 * loss_rep
            else:
                loss = loss_curr

            loss.backward()
            optimizer.step()

        if stage_idx < len(tasks) - 1:
            budget = int(byte_budgets[stage_idx])
            buf, used_bytes = _pack_stratified_er_buffer(
                task.train, byte_budget=budget, seed=seed + stage_idx
            )
            replay_buffers.append(buf)
            bytes_per_task.append(used_bytes)

        s_accs, s_ces, s_vnlls, s_tails = [], [], [], []
        for ev_t in tasks[: stage_idx + 1]:
            m = evaluate_peft_split(
                peft_model, ev_t.test, ev_t.verbalizer_ids, pad_token_id, device
            )
            s_ces.append(m.ce)
            s_vnlls.append(m.vnll)
            s_tails.append(m.tail_comp)
            s_accs.append(m.acc)
        acc_matrix.append(s_accs)
        ce_matrix.append(s_ces)
        vnll_matrix.append(s_vnlls)
        tail_comp_matrix.append(s_tails)

        n_stored = sum(int(b.input_ids.size(0)) for b in replay_buffers)
        summary = " | ".join(
            f"{tasks[k].name}={s_accs[k]*100:.1f}% (ce={s_ces[k]:.2f}, vnll={s_vnlls[k]:.2f}, tail={s_tails[k]:.2f})"
            for k in range(stage_idx + 1)
        )
        print(
            f"  [ER-IsoByte | seed={seed} | stage {stage_idx}:{task.name} | buf={n_stored} ex] {summary}",
            flush=True,
        )

    return _summarize_seed_matrices(
        "ER-IsoByte",
        seed,
        tasks,
        acc_matrix,
        ce_matrix,
        vnll_matrix,
        tail_comp_matrix,
        bytes_per_task,
        time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 4. Aggregation & Paper-Ready Markdown / JSON Export
# ---------------------------------------------------------------------------


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    mean_v = statistics.mean(vals)
    std_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return mean_v, std_v


def _fmt_bytes(n_bytes: float) -> str:
    if n_bytes == 0:
        return "0 B"
    if n_bytes < 1024:
        return f"{int(round(n_bytes))} B"
    if n_bytes < 1024 * 1024:
        return f"{n_bytes / 1024:.2f} KB"
    return f"{n_bytes / (1024 * 1024):.2f} MB"


def aggregate_and_render_markdown(
    per_arm_runs: Dict[str, List[Dict[str, Any]]],
    args: argparse.Namespace,
    resolved_dtype: str,
    tf32_active: bool,
) -> Tuple[Dict[str, Any], str]:
    arm_order = ["SEQ-LoRA", "O-LoRA", "ER-IsoByte", "MIZPAH-NL-LORA"]
    summary_rows: Dict[str, Any] = {}
    v_k_label = "minimal" if args.max_verbalizer is None else str(args.max_verbalizer)

    lines = [
        f"# Continual LLM Benchmark ({args.model})",
        "",
        f"- **Tasks:** `sst2` -> `ag_news` -> `boolq` (shared `Answer:` cue)",
        f"- **Precision:** `base_dtype={resolved_dtype}` (`lora=fp32`), `tf32={tf32_active}`",
        f"- **Seeds:** {args.seeds} | **Steps/Task:** {args.steps} | **Batch Size:** {args.batch_size} | **LR:** {args.lr}",
        f"- **MIZPAH Config:** `d_k={args.d_k}`, `V_k={v_k_label}`, `eps_k={args.eps_k}`, `r_tan={args.tangent_rank}`, `max_jvp_iters={args.max_jvp_iters}`",
        f"- **CE Decomposition:** `Avg CE Delta = Avg Verb NLL Delta + Avg Tail Comp Delta`, where `Tail Comp = softplus(z_tail - z_{{V_k}}) = -log p(V_k | x)`",
        "",
        "| Method | SST-2 Acc | AG News Acc | BoolQ Acc | Avg Acc | Avg Forget | Avg CE Delta | Avg Verb NLL Delta | Avg Tail Comp Delta | Memory / Task |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for arm in arm_order:
        runs = per_arm_runs.get(arm, [])
        if not runs:
            continue

        t0_m, t0_s = _mean_std([r["final_accs"][0] * 100 for r in runs])
        t1_m, t1_s = _mean_std([r["final_accs"][1] * 100 for r in runs])
        t2_m, t2_s = _mean_std([r["final_accs"][2] * 100 for r in runs])
        acc_m, acc_s = _mean_std([r["avg_acc"] * 100 for r in runs])
        fgt_m, fgt_s = _mean_std([r["avg_forgetting"] * 100 for r in runs])
        ce_m, ce_s = _mean_std([r["avg_ce_delta"] for r in runs])
        vn_m, vn_s = _mean_std([r["avg_vnll_delta"] for r in runs])
        tc_m, tc_s = _mean_std([r["avg_tail_comp_delta"] for r in runs])
        mem_m = statistics.mean([r["max_bytes_per_task"] for r in runs])
        wall_m = statistics.mean([r["wall_sec"] for r in runs])

        summary_rows[arm] = {
            "sst2_acc_pct": {"mean": t0_m, "std": t0_s},
            "ag_news_acc_pct": {"mean": t1_m, "std": t1_s},
            "boolq_acc_pct": {"mean": t2_m, "std": t2_s},
            "avg_acc_pct": {"mean": acc_m, "std": acc_s},
            "avg_forgetting_pct": {"mean": fgt_m, "std": fgt_s},
            "avg_ce_delta": {"mean": ce_m, "std": ce_s},
            "avg_vnll_delta": {"mean": vn_m, "std": vn_s},
            "avg_tail_comp_delta": {"mean": tc_m, "std": tc_s},
            "max_bytes_per_task": int(round(mem_m)),
            "mean_wall_sec": wall_m,
        }

        lines.append(
            f"| **{arm}** | {t0_m:.1f} +/- {t0_s:.1f}% | {t1_m:.1f} +/- {t1_s:.1f}% | "
            f"{t2_m:.1f} +/- {t2_s:.1f}% | **{acc_m:.1f} +/- {acc_s:.1f}%** | "
            f"{fgt_m:+.1f} +/- {fgt_s:.1f}% | {ce_m:+.3f} +/- {ce_s:.3f} | "
            f"{vn_m:+.3f} +/- {vn_s:.3f} | {tc_m:+.3f} +/- {tc_s:.3f} | {_fmt_bytes(mem_m)} |"
        )

    return summary_rows, "\n".join(lines) + "\n"


def main() -> None:
    is_cpu = not torch.cuda.is_available()
    parser = argparse.ArgumentParser(
        description="3-Seed Continual LLM Paper Benchmark: SEQ-LoRA vs O-LoRA vs ER-IsoByte vs MIZPAH-NL-LORA"
    )
    parser.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--base-dtype", type=str, choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--no-tf32", action="store_true", help="Disable CUDA TF32 Tensor Cores.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--steps", type=int, default=15 if is_cpu else 30)
    parser.add_argument("--batch-size", type=int, default=4 if is_cpu else 8)
    parser.add_argument("--max-len", type=int, default=64 if is_cpu else 96)
    parser.add_argument("--n-train", type=int, default=500)
    parser.add_argument("--n-val", type=int, default=64 if is_cpu else 128)
    parser.add_argument("--n-test", type=int, default=100 if is_cpu else 200)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--d-k", type=int, default=8 if is_cpu else 16)
    parser.add_argument(
        "--max-verbalizer",
        type=int,
        default=None,
        help="Compressed verbalizer slots; omit (None) for exact task targets only",
    )
    parser.add_argument("--tangent-rank", type=int, default=8 if is_cpu else 12)
    parser.add_argument("--max-jvp-iters", type=int, default=1 if is_cpu else 2)
    parser.add_argument("--eps-k", type=float, default=0.50)
    parser.add_argument("--al-rho", type=float, default=10.0)
    parser.add_argument("--olora-lambda1", type=float, default=0.5)
    parser.add_argument("--olora-lambda2", type=float, default=0.0)
    parser.add_argument("--out-json", type=str, default="results/hf_paper_smollm2_135m.json")
    parser.add_argument("--out-md", type=str, default="results/hf_paper_smollm2_135m.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf32_active = _configure_cuda_precision(device, enable_tf32=not args.no_tf32)
    base_dtype, resolved_dtype = _resolve_base_dtype(args.base_dtype, device)
    v_k_label = "minimal" if args.max_verbalizer is None else str(args.max_verbalizer)
    print(
        f"Device={device} | Model={args.model} | base_dtype={resolved_dtype} (lora=fp32) | "
        f"tf32={tf32_active} | Seeds={args.seeds} | steps={args.steps} | bsz={args.batch_size} | "
        f"max_len={args.max_len} | lr={args.lr} | d_k={args.d_k} | V_k={v_k_label} | "
        f"r_tan={args.tangent_rank} | eps_k={args.eps_k}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    per_arm_runs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for seed in args.seeds:
        print(f"\n==================== SEED {seed} ====================", flush=True)
        tasks = load_real_continual_tasks(
            tokenizer=tokenizer,
            pad_token_id=pad_id,
            max_len=args.max_len,
            n_train=args.n_train,
            n_val=args.n_val,
            n_test=args.n_test,
            seed=seed,
        )
        batch_schedule = _make_batch_schedule(tasks, args.steps, args.batch_size, seed)

        # Run MIZPAH first so ER-IsoByte matches its exact serialized byte footprint per task
        r_mzp = run_mizpah_or_seq(
            "MIZPAH-NL-LORA", True, tasks, batch_schedule, pad_id, base_dtype, seed, args, device
        )
        per_arm_runs["MIZPAH-NL-LORA"].append(r_mzp)

        r_seq = run_mizpah_or_seq(
            "SEQ-LoRA", False, tasks, batch_schedule, pad_id, base_dtype, seed, args, device
        )
        per_arm_runs["SEQ-LoRA"].append(r_seq)

        r_olo = run_olora(tasks, batch_schedule, pad_id, base_dtype, seed, args, device)
        per_arm_runs["O-LoRA"].append(r_olo)

        r_er = run_er_isobyte(
            tasks, batch_schedule, r_mzp["bytes_per_task"], pad_id, base_dtype, seed, args, device
        )
        per_arm_runs["ER-IsoByte"].append(r_er)

    summary_rows, md_table = aggregate_and_render_markdown(
        per_arm_runs, args, resolved_dtype, tf32_active
    )
    print("\n" + md_table, flush=True)

    out_json_path = Path(args.out_json)
    out_md_path = Path(args.out_md)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "config": vars(args),
        "resolved_base_dtype": resolved_dtype,
        "tf32_active": tf32_active,
        "device": str(device),
        "summary": summary_rows,
        "runs": dict(per_arm_runs),
    }
    out_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_md_path.write_text(md_table, encoding="utf-8")
    print(f"Saved JSON -> {out_json_path}\nSaved Markdown -> {out_md_path}", flush=True)


if __name__ == "__main__":
    main()