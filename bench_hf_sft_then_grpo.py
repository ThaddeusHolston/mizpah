"""
bench_hf_sft_then_grpo.py — Continual SFT -> Reference-Free Ellipsoid-GRPO Benchmark.

Runs continual SFT on SST-2 (Stage 0) and AG News (Stage 1) using MIZPAH-NL-LORA,
sealing <= 64 KB/task witnesses for both skills. From that exact post-Stage-1
checkpoint, compares paired Stage 2 RL arms on BoolQ (beta_KL = 0, zero ref model):
  1. Unconstrained-GRPO (no prior-task constraints)
  2. Ellipsoid-GRPO     (constrained by the sealed SST-2 + AG News witnesses)
with optional token-level Shannon entropy regularization (--beta-ent >= 0.0) for
the 2x2 orthogonality ablation.

Preregistered analyses & exact arithmetic:
  - Reward thresholds (e.g. "0.55", "0.60") and inclusive tolerance ("0.03") are
    parsed as exact decimal Fractions and compared against exact count-derived
    rewards Fraction(9*C + V, 10*N), eliminating float32 summation boundary flips.
  - Per-checkpoint predicted Yes/No/Invalid counts, 2x2 confusion matrices, and
    mean completion / first-token Shannon entropies.
  - Separate accounting of outer triggered rollout steps, inner projected optimizer
    updates, active witness backward passes, and directly synchronized projector time.
  - Self-contained provenance embedded in JSON (git commit SHA, GPU name, versions).

Usage:
    python bench_hf_sft_then_grpo.py --model Qwen/Qwen2.5-0.5B --seeds 42 43 44 \
        --max-len 192 --sft-steps 30 --grpo-steps 60 --eval-every 10 \
        --rl-lr 5e-4 --group-size 8 --temperature 1.15 --beta-ent 0.01 \
        --projection-mode newton_dykstra
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import random
import statistics
import subprocess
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
# 0. Precision & Provenance Helpers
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


def _git_commit_sha() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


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


@dataclass
class BoolQEvalMetrics:
    reward: float               # Float display of exact count-derived reward (9*C + V) / (10*N)
    exact_reward: Fraction      # Exact rational reward Fraction(9*C + V, 10*N)
    n_valid: int                # Count of completions starting with 'yes' or 'no'
    n_correct: int              # Count of completions matching exact ground-truth word
    valid_rate: float           # n_valid / n_eval
    correct_rate: float         # n_correct / n_eval
    acc_given_valid: float      # n_correct / n_valid (0.0 if n_valid == 0)
    n_eval: int                 # Number of evaluated prompts
    majority_baseline: float    # Majority-class fraction on the evaluated subset
    n_pred_yes: int             # Count of completions starting with 'yes'
    n_pred_no: int              # Count of completions starting with 'no'
    n_pred_invalid: int         # Count of off-format completions
    tp: int                     # true=yes, pred=yes
    fp: int                     # true=no,  pred=yes
    tn: int                     # true=no,  pred=no
    fn: int                     # true=yes, pred=no
    inv_true_yes: int           # true=yes, pred=invalid
    inv_true_no: int            # true=no,  pred=invalid
    mean_token_entropy: float   # Mean full-vocab Shannon entropy over active generated tokens
    first_token_entropy: float  # Mean full-vocab Shannon entropy at generated token 0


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


def exact_boolq_reward_fraction(n_correct: int, n_valid: int, n_total: int) -> Fraction:
    """Exact rational BoolQ reward (9*C + V) / (10*N) for {1.0, 0.1, 0.0} reward map."""
    if n_total <= 0:
        raise ValueError(f"n_total must be > 0, got {n_total}.")
    return Fraction(9 * int(n_correct) + int(n_valid), 10 * int(n_total))


def score_boolq_completions_detailed(
    tokenizer,
    completion_ids: torch.Tensor,
    class_indices: torch.Tensor,
    group_size: int,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """
    Verifiable reward for BoolQ completions:
      +1.0 if the first generated word matches ground truth ('yes' or 'no')
      +0.1 format bonus if it starts with the opposite valid yes/no label
       0.0 otherwise (off-format / unrelated tokens)
    """
    bsz = int(class_indices.numel())
    comp_cpu = completion_ids.detach().cpu().tolist()
    y_cpu = class_indices.detach().cpu().tolist()

    rewards: List[float] = []
    n_valid = 0
    n_correct = 0
    n_pred_yes = 0
    n_pred_no = 0
    n_pred_invalid = 0
    tp = fp = tn = fn = inv_true_yes = inv_true_no = 0

    for i in range(bsz):
        is_true_yes = (y_cpu[i] == 1)
        for g in range(group_size):
            toks = comp_cpu[i * group_size + g]
            text = tokenizer.decode(toks, skip_special_tokens=True).strip().lower()
            first_word = text.split()[0].strip(".,!?:;\"'") if text else ""
            if first_word == "yes":
                n_pred_yes += 1
                n_valid += 1
                if is_true_yes:
                    rewards.append(1.0)
                    n_correct += 1
                    tp += 1
                else:
                    rewards.append(0.1)
                    fp += 1
            elif first_word == "no":
                n_pred_no += 1
                n_valid += 1
                if not is_true_yes:
                    rewards.append(1.0)
                    n_correct += 1
                    tn += 1
                else:
                    rewards.append(0.1)
                    fn += 1
            else:
                rewards.append(0.0)
                n_pred_invalid += 1
                if is_true_yes:
                    inv_true_yes += 1
                else:
                    inv_true_no += 1

    rew_t = torch.tensor(rewards, dtype=torch.float32, device=completion_ids.device).view(
        bsz, group_size
    )
    n_contrast = int((rew_t.max(dim=1).values > rew_t.min(dim=1).values).sum().item())
    counts = {
        "n_valid": n_valid,
        "n_correct": n_correct,
        "n_total": bsz * group_size,
        "n_contrast_groups": n_contrast,
        "n_groups": bsz,
        "n_pred_yes": n_pred_yes,
        "n_pred_no": n_pred_no,
        "n_pred_invalid": n_pred_invalid,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "inv_true_yes": inv_true_yes,
        "inv_true_no": inv_true_no,
    }
    return rew_t, counts


@torch.no_grad()
def evaluate_peft_split(
    model: nn.Module,
    split: TaskSplit,
    verbalizer_ids: Sequence[int],
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 32,
) -> EvalMetrics:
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
            b_max = min(int(b_ids.size(1)), int(b_pos.max().item()) + 1)
            b_ids_trim = b_ids[:, :b_max]
            b_mask = _make_attention_mask(b_ids_trim, pad_token_id)

            logits = probe_mod(b_ids_trim, b_mask, b_pos).float()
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
    eval_samples: int,
    eval_seed: int,
    device: torch.device,
    batch_size: int = 32,
    temperature: float = 0.7,
) -> BoolQEvalMetrics:
    total_avail = int(split.input_ids.size(0))
    n = total_avail if eval_samples <= 0 else min(eval_samples, total_avail)
    pos_count = int((split.class_indices[:n] == 1).sum().item())
    majority_baseline = max(pos_count, n - pos_count) / float(n)

    totals: Dict[str, int] = defaultdict(int)
    ent_sum = 0.0
    tok_count = 0.0
    first_ent_sum = 0.0
    fork_devices = [torch.cuda.current_device()] if device.type == "cuda" else []

    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(eval_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(eval_seed)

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
            if rollout.token_entropies is not None:
                ent_sum += float((rollout.token_entropies * rollout.completion_mask).sum().item())
                tok_count += float(rollout.completion_mask.sum().item())
                first_ent_sum += float(rollout.token_entropies[:, 0].sum().item())
            _, counts = score_boolq_completions_detailed(
                tokenizer, rollout.completion_ids, cls_y, group_size=1
            )
            for k, v in counts.items():
                totals[k] += v

    n_valid = totals["n_valid"]
    n_correct = totals["n_correct"]
    exact_r = exact_boolq_reward_fraction(n_correct=n_correct, n_valid=n_valid, n_total=n)
    return BoolQEvalMetrics(
        reward=float(exact_r),
        exact_reward=exact_r,
        n_valid=n_valid,
        n_correct=n_correct,
        valid_rate=n_valid / float(n),
        correct_rate=n_correct / float(n),
        acc_given_valid=(n_correct / float(n_valid)) if n_valid > 0 else 0.0,
        n_eval=n,
        majority_baseline=majority_baseline,
        n_pred_yes=totals["n_pred_yes"],
        n_pred_no=totals["n_pred_no"],
        n_pred_invalid=totals["n_pred_invalid"],
        tp=totals["tp"],
        fp=totals["fp"],
        tn=totals["tn"],
        fn=totals["fn"],
        inv_true_yes=totals["inv_true_yes"],
        inv_true_no=totals["inv_true_no"],
        mean_token_entropy=(ent_sum / tok_count) if tok_count > 0.0 else 0.0,
        first_token_entropy=first_ent_sum / float(n),
    )


def _boolq_eval_dict(
    bq_eval: BoolQEvalMetrics, pre_exact_reward: Optional[Fraction] = None
) -> Dict[str, Any]:
    inv_n = 1.0 / float(bq_eval.n_eval)
    raw_num = 9 * bq_eval.n_correct + bq_eval.n_valid
    raw_den = 10 * bq_eval.n_eval
    d: Dict[str, Any] = {
        "boolq_reward": bq_eval.reward,
        "boolq_reward_exact_num": raw_num,
        "boolq_reward_exact_den": raw_den,
        "boolq_reward_exact_str": f"{bq_eval.exact_reward.numerator}/{bq_eval.exact_reward.denominator}",
        "boolq_eval_n_valid": bq_eval.n_valid,
        "boolq_eval_n_correct": bq_eval.n_correct,
        "boolq_eval_valid_rate": bq_eval.valid_rate,
        "boolq_eval_correct_rate": bq_eval.correct_rate,
        "boolq_eval_acc_given_valid": bq_eval.acc_given_valid,
        "boolq_eval_n": bq_eval.n_eval,
        "boolq_eval_majority_baseline": bq_eval.majority_baseline,
        "boolq_eval_pred_yes": bq_eval.n_pred_yes,
        "boolq_eval_pred_no": bq_eval.n_pred_no,
        "boolq_eval_pred_invalid": bq_eval.n_pred_invalid,
        "boolq_eval_pred_yes_rate": bq_eval.n_pred_yes * inv_n,
        "boolq_eval_pred_no_rate": bq_eval.n_pred_no * inv_n,
        "boolq_eval_mean_token_entropy": bq_eval.mean_token_entropy,
        "boolq_eval_first_token_entropy": bq_eval.first_token_entropy,
        "boolq_eval_confusion": {
            "tp": bq_eval.tp,
            "fp": bq_eval.fp,
            "tn": bq_eval.tn,
            "fn": bq_eval.fn,
            "inv_true_yes": bq_eval.inv_true_yes,
            "inv_true_no": bq_eval.inv_true_no,
        },
    }
    if pre_exact_reward is not None:
        delta_f = bq_eval.exact_reward - pre_exact_reward
        d["boolq_reward_delta"] = float(delta_f)
        d["boolq_reward_delta_exact_str"] = f"{delta_f.numerator}/{delta_f.denominator}"
    return d


def _evaluate_checkpoint(
    step: int,
    peft_model: nn.Module,
    trainer: MizpahHFPeftTrainer,
    tokenizer,
    sst_task: ContinualTask,
    ag_task: ContinualTask,
    bq_task: ContinualTask,
    pre_rl_metrics: Dict[str, EvalMetrics],
    bq_pre_eval: BoolQEvalMetrics,
    pad_token_id: int,
    eos_token_id: Optional[int],
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    sst_m = evaluate_peft_split(
        peft_model, sst_task.test, sst_task.verbalizer_ids, pad_token_id, device
    )
    ag_m = evaluate_peft_split(
        peft_model, ag_task.test, ag_task.verbalizer_ids, pad_token_id, device
    )
    bq_m = evaluate_peft_split(
        peft_model, bq_task.test, bq_task.verbalizer_ids, pad_token_id, device
    )
    bq_eval = evaluate_boolq_reward(
        trainer=trainer,
        tokenizer=tokenizer,
        split=bq_task.test,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        gen_len=args.gen_len,
        eval_samples=args.rl_eval_samples,
        eval_seed=seed + 700_000 + step,
        device=device,
        temperature=args.eval_temperature,
    )

    sst_pre = pre_rl_metrics["sst2"]
    ag_pre = pre_rl_metrics["ag_news"]

    return {
        "step": step,
        "sst2_acc": sst_m.acc,
        "sst2_ce": sst_m.ce,
        "sst2_vnll": sst_m.vnll,
        "sst2_tail_comp": sst_m.tail_comp,
        "ag_news_acc": ag_m.acc,
        "ag_news_ce": ag_m.ce,
        "ag_news_vnll": ag_m.vnll,
        "ag_news_tail_comp": ag_m.tail_comp,
        "avg_prior_acc": 0.5 * (sst_m.acc + ag_m.acc),
        "avg_forgetting": 0.5 * ((sst_pre.acc - sst_m.acc) + (ag_pre.acc - ag_m.acc)),
        "avg_ce_delta": 0.5 * ((sst_m.ce - sst_pre.ce) + (ag_m.ce - ag_pre.ce)),
        "avg_vnll_delta": 0.5 * ((sst_m.vnll - sst_pre.vnll) + (ag_m.vnll - ag_pre.vnll)),
        "avg_tail_comp_delta": 0.5 * (
            (sst_m.tail_comp - sst_pre.tail_comp) + (ag_m.tail_comp - ag_pre.tail_comp)
        ),
        "boolq_acc": bq_m.acc,
        "boolq_ce": bq_m.ce,
        "boolq_vnll": bq_m.vnll,
        "boolq_tail_comp": bq_m.tail_comp,
        **_boolq_eval_dict(bq_eval, pre_exact_reward=bq_pre_eval.exact_reward),
    }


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


def _scheduled_eval_steps(grpo_steps: int, eval_every: int) -> List[int]:
    if eval_every <= 0:
        return [grpo_steps]
    steps = list(range(eval_every, grpo_steps + 1, eval_every))
    if not steps or steps[-1] != grpo_steps:
        steps.append(grpo_steps)
    return steps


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
    for param in peft_model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()

    sft_cfg = MizpahHFConfig(
        lr=args.sft_lr,
        weight_decay=0.0,
        lambda_tr=1e-3,
        enable_post_step_jvp=True,
        projection_mode=args.projection_mode,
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
            f"probes={tuple(w.probe_token_ids.shape)} | R_k={float(w.R_k.item()):.3f} | "
            f"wire={len(raw):,} B ({len(raw)/1024:.2f} KB <= 64.00 KB) | val_maxvol={w.maxvol_bound:.3f}",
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
            f"  [SFT Stage {stage_idx}:{task.name} | PROJ={jvp_hits}/{args.sft_steps}] "
            + " | ".join(eval_strs),
            flush=True,
        )

    post_sft_lora = _snapshot_lora_weights(peft_model)
    bq_pre = evaluate_peft_split(
        peft_model, bq_task.test, bq_task.verbalizer_ids, pad_token_id, device
    )
    bq_pre_eval = evaluate_boolq_reward(
        trainer=trainer,
        tokenizer=tokenizer,
        split=bq_task.test,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        gen_len=args.gen_len,
        eval_samples=args.rl_eval_samples,
        eval_seed=seed + 700_000,
        device=device,
        temperature=args.eval_temperature,
    )
    baseline_record = {
        "step": 0,
        "sst2_acc": pre_rl_metrics["sst2"].acc,
        "sst2_ce": pre_rl_metrics["sst2"].ce,
        "sst2_vnll": pre_rl_metrics["sst2"].vnll,
        "sst2_tail_comp": pre_rl_metrics["sst2"].tail_comp,
        "ag_news_acc": pre_rl_metrics["ag_news"].acc,
        "ag_news_ce": pre_rl_metrics["ag_news"].ce,
        "ag_news_vnll": pre_rl_metrics["ag_news"].vnll,
        "ag_news_tail_comp": pre_rl_metrics["ag_news"].tail_comp,
        "avg_forgetting": 0.0,
        "avg_ce_delta": 0.0,
        "avg_vnll_delta": 0.0,
        "avg_tail_comp_delta": 0.0,
        "boolq_acc": bq_pre.acc,
        "boolq_tail_comp": bq_pre.tail_comp,
        **_boolq_eval_dict(bq_pre_eval, pre_exact_reward=bq_pre_eval.exact_reward),
    }
    print(
        f"  [Pre-RL Step 0 | seed={seed}] sst2={pre_rl_metrics['sst2'].acc*100:.1f}% "
        f"(ce={pre_rl_metrics['sst2'].ce:.2f}, tail={pre_rl_metrics['sst2'].tail_comp:.2f}) | "
        f"ag_news={pre_rl_metrics['ag_news'].acc*100:.1f}% "
        f"(ce={pre_rl_metrics['ag_news'].ce:.2f}, tail={pre_rl_metrics['ag_news'].tail_comp:.2f}) | "
        f"boolq_r={bq_pre_eval.reward:.4f} (Y/N/Inv={bq_pre_eval.n_pred_yes}/{bq_pre_eval.n_pred_no}/{bq_pre_eval.n_pred_invalid}, "
        f"H={bq_pre_eval.mean_token_entropy:.3f}, H0={bq_pre_eval.first_token_entropy:.3f})",
        flush=True,
    )

    gen_rl = torch.Generator().manual_seed(seed + 20_000)
    n_bq = int(bq_task.train.input_ids.size(0))
    rl_schedule = [
        torch.randint(0, n_bq, (args.rl_batch_size,), generator=gen_rl)
        for _ in range(args.grpo_steps)
    ]
    eval_steps_set = set(_scheduled_eval_steps(args.grpo_steps, args.eval_every))

    selected_arms = [
        (arm_name, use_mizpah)
        for arm_name, use_mizpah in (
            ("Unconstrained-GRPO", False),
            ("Ellipsoid-GRPO", True),
        )
        if arm_name in args.arms
    ]

    arm_results: Dict[str, Dict[str, Any]] = {}
    for arm_name, use_mizpah in selected_arms:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _restore_lora_weights(peft_model, post_sft_lora)
        torch.manual_seed(seed + 99_000)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + 99_000)

        rl_cfg = MizpahHFConfig(
            lr=args.rl_lr,
            weight_decay=0.0,
            clip_eps=0.2,
            grpo_epochs=args.grpo_epochs,
            beta_ent=args.beta_ent,
            lambda_tr=1e-3 if use_mizpah else 0.0,
            enable_post_step_jvp=use_mizpah,
            projection_mode=args.projection_mode,
            sync_proj_timing=use_mizpah,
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

        cum_valid = 0
        cum_correct = 0
        cum_total = 0
        cum_contrast = 0
        cum_groups = 0
        cum_pred_yes = 0
        cum_pred_no = 0
        cum_outer_triggers = 0
        cum_inner_proj = 0
        cum_active_bwd = 0
        cum_proj_wall_sec = 0.0
        all_feasible_verified = True
        train_rewards: List[float] = []
        step_diagnostics: List[Dict[str, Any]] = []
        checkpoints: List[Dict[str, Any]] = []

        for step_idx, idx_batch in enumerate(rl_schedule, start=1):
            p_ids, p_mask, cls_y = extract_prompt_batch(bq_task.train, idx_batch, pad_token_id)
            rollout = rl_trainer.sample_rollouts(
                prompt_ids=p_ids,
                gen_len=args.gen_len,
                group_size=args.group_size,
                prompt_attention_mask=p_mask,
                eos_token_id=eos_token_id,
                temperature=args.temperature,
            )
            rewards, counts = score_boolq_completions_detailed(
                tokenizer, rollout.completion_ids, cls_y, group_size=args.group_size
            )
            step_exact_r = exact_boolq_reward_fraction(
                counts["n_correct"], counts["n_valid"], counts["n_total"]
            )
            train_rewards.append(float(step_exact_r))

            rep = rl_trainer.step_grpo(rollout, rewards, active_w)
            did_proj = bool(rep.did_jvp_project)

            cum_valid += counts["n_valid"]
            cum_correct += counts["n_correct"]
            cum_total += counts["n_total"]
            cum_contrast += counts["n_contrast_groups"]
            cum_groups += counts["n_groups"]
            cum_pred_yes += counts["n_pred_yes"]
            cum_pred_no += counts["n_pred_no"]
            cum_outer_triggers += int(did_proj)
            cum_inner_proj += int(rep.inner_proj_count)
            cum_active_bwd += int(rep.active_witness_backwards)
            cum_proj_wall_sec += float(rep.proj_wall_sec)
            all_feasible_verified = all_feasible_verified and bool(rep.feasible_verified)

            step_diagnostics.append(
                {
                    "step": step_idx,
                    "mean_reward": float(step_exact_r),
                    "train_mean_token_entropy": rep.mean_token_entropy,
                    "n_valid": counts["n_valid"],
                    "n_correct": counts["n_correct"],
                    "n_total": counts["n_total"],
                    "n_pred_yes": counts["n_pred_yes"],
                    "n_pred_no": counts["n_pred_no"],
                    "valid_rate": counts["n_valid"] / float(counts["n_total"]),
                    "correct_rate": counts["n_correct"] / float(counts["n_total"]),
                    "n_contrast_groups": counts["n_contrast_groups"],
                    "n_groups": counts["n_groups"],
                    "contrast_group_frac": counts["n_contrast_groups"] / float(counts["n_groups"]),
                    "did_jvp_project": did_proj,
                    "inner_proj_count": int(rep.inner_proj_count),
                    "active_witness_backwards": int(rep.active_witness_backwards),
                    "proj_wall_sec": float(rep.proj_wall_sec),
                    "feasible_verified": bool(rep.feasible_verified),
                    "proj_status": rep.proj_status,
                    "cum_valid_rate": cum_valid / float(cum_total),
                    "cum_correct_rate": cum_correct / float(cum_total),
                    "cum_contrast_group_frac": cum_contrast / float(cum_groups),
                    "cum_jvp_trigger_rate": cum_outer_triggers / float(step_idx),
                }
            )

            if step_idx in eval_steps_set:
                ckpt = _evaluate_checkpoint(
                    step=step_idx,
                    peft_model=peft_model,
                    trainer=rl_trainer,
                    tokenizer=tokenizer,
                    sst_task=sst_task,
                    ag_task=ag_task,
                    bq_task=bq_task,
                    pre_rl_metrics=pre_rl_metrics,
                    bq_pre_eval=bq_pre_eval,
                    pad_token_id=pad_token_id,
                    eos_token_id=eos_token_id,
                    seed=seed,
                    args=args,
                    device=device,
                )
                ckpt["cum_sampler_valid_rate"] = cum_valid / float(cum_total)
                ckpt["cum_sampler_correct_rate"] = cum_correct / float(cum_total)
                ckpt["cum_sampler_contrast_frac"] = cum_contrast / float(cum_groups)
                ckpt["cum_jvp_trigger_rate"] = cum_outer_triggers / float(step_idx)
                ckpt["cum_inner_proj_count"] = cum_inner_proj
                ckpt["cum_active_witness_backwards"] = cum_active_bwd
                ckpt["cum_proj_wall_sec"] = cum_proj_wall_sec
                checkpoints.append(ckpt)
                print(
                    f"  [{arm_name:<18} | seed={seed} | step {step_idx:>2}/{args.grpo_steps} | "
                    f"out={cum_outer_triggers}/{step_idx} in={cum_inner_proj} bwd={cum_active_bwd} "
                    f"proj_t={cum_proj_wall_sec:.1f}s] "
                    f"ce_d={ckpt['avg_ce_delta']:+.3f} (vnll={ckpt['avg_vnll_delta']:+.3f}, "
                    f"tail={ckpt['avg_tail_comp_delta']:+.3f}) | "
                    f"sst2={ckpt['sst2_acc']*100:.1f}% ag={ckpt['ag_news_acc']*100:.1f}% | "
                    f"boolq_r={ckpt['boolq_reward']:.4f} "
                    f"(Y/N/Inv={ckpt['boolq_eval_pred_yes']}/{ckpt['boolq_eval_pred_no']}/{ckpt['boolq_eval_pred_invalid']}, "
                    f"H={ckpt['boolq_eval_mean_token_entropy']:.3f}, H0={ckpt['boolq_eval_first_token_entropy']:.3f})",
                    flush=True,
                )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_sec = time.perf_counter() - t0
        final_ckpt = checkpoints[-1]
        max_bytes = max(len(raw) for _, raw in witnesses_bytes) if use_mizpah else 0

        arm_results[arm_name] = {
            **final_ckpt,
            "arm": arm_name,
            "seed": seed,
            "baseline_step0": baseline_record,
            "mean_train_reward": statistics.mean(train_rewards),
            "sampler_diagnostics": {
                "n_valid": cum_valid,
                "n_correct": cum_correct,
                "n_total": cum_total,
                "n_pred_yes": cum_pred_yes,
                "n_pred_no": cum_pred_no,
                "valid_answer_rate": cum_valid / float(cum_total),
                "correct_answer_rate": cum_correct / float(cum_total),
                "n_contrast_groups": cum_contrast,
                "n_groups": cum_groups,
                "contrast_group_frac": cum_contrast / float(cum_groups),
                "jvp_triggers": cum_outer_triggers,
                "grpo_steps": args.grpo_steps,
                "jvp_trigger_rate": cum_outer_triggers / float(args.grpo_steps),
                "inner_proj_count": cum_inner_proj,
                "inner_total_updates": args.grpo_steps * args.grpo_epochs,
                "active_witness_backwards": cum_active_bwd,
                "proj_wall_sec": cum_proj_wall_sec,
                "all_feasible_verified": all_feasible_verified,
                "per_step": step_diagnostics,
            },
            "checkpoints": checkpoints,
            "max_bytes_per_task": max_bytes,
            "wall_sec": wall_sec,
        }

    return arm_results


# ---------------------------------------------------------------------------
# 4. Exact Rational Crossing Analysis, Paired Comparison & Export
# ---------------------------------------------------------------------------


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def _fmt_bytes(n_bytes: float) -> str:
    if n_bytes == 0:
        return "0 B"
    if n_bytes < 1024:
        return f"{int(round(n_bytes))} B"
    return f"{n_bytes / 1024:.2f} KB"


def checkpoint_exact_reward(ckpt: Dict[str, Any]) -> Fraction:
    """Computes exact rational reward from integer counts (9*C + V) / (10*N)."""
    if (
        "boolq_eval_n_correct" in ckpt
        and "boolq_eval_n_valid" in ckpt
        and "boolq_eval_n" in ckpt
    ):
        return exact_boolq_reward_fraction(
            int(ckpt["boolq_eval_n_correct"]),
            int(ckpt["boolq_eval_n_valid"]),
            int(ckpt["boolq_eval_n"]),
        )
    if "boolq_reward_exact_num" in ckpt and "boolq_reward_exact_den" in ckpt:
        return Fraction(int(ckpt["boolq_reward_exact_num"]), int(ckpt["boolq_reward_exact_den"]))
    return Fraction(str(ckpt["boolq_reward"]))


def analyze_reward_target_exact(
    seeds: Sequence[int],
    unc_by_seed: Dict[int, Dict[str, Any]],
    ell_by_seed: Dict[int, Dict[str, Any]],
    target_str: str,
    tol_str: str,
) -> Dict[str, Any]:
    """
    Preregistered first-crossing & reward-matched analyzer using exact Fraction
    arithmetic on both the count-derived reward (9*C + V)/(10*N) and the decimal
    strings for target and inclusive tolerance (e.g. Fraction("0.55"), Fraction("0.03")).
    """
    target_frac = Fraction(target_str)
    tol_frac = Fraction(tol_str)

    rows: List[Dict[str, Any]] = []
    dual_seeds: List[int] = []
    matched_seeds: List[int] = []

    for seed in seeds:
        u_run = unc_by_seed[seed]
        e_run = ell_by_seed[seed]
        u_base_frac = checkpoint_exact_reward(u_run["baseline_step0"])
        u_hit = next(
            (c for c in u_run["checkpoints"] if checkpoint_exact_reward(c) >= target_frac),
            None,
        )
        e_hit = next(
            (c for c in e_run["checkpoints"] if checkpoint_exact_reward(c) >= target_frac),
            None,
        )

        dual = (u_hit is not None) and (e_hit is not None)
        abs_gap_frac: Optional[Fraction] = None
        matched = False
        status = "neither_reached"
        if dual:
            dual_seeds.append(seed)
            abs_gap_frac = abs(
                checkpoint_exact_reward(e_hit) - checkpoint_exact_reward(u_hit)
            )
            matched = abs_gap_frac <= tol_frac
            if matched:
                matched_seeds.append(seed)
                status = "reward_matched"
            else:
                status = "dual_crossing_outside_tol"
        elif u_hit is not None:
            status = "unconstrained_only"
        elif e_hit is not None:
            status = "ellipsoid_only"

        ce_diff = (
            float(e_hit["avg_ce_delta"]) - float(u_hit["avg_ce_delta"]) if dual else None
        )
        vnll_diff = (
            float(e_hit["avg_vnll_delta"]) - float(u_hit["avg_vnll_delta"]) if dual else None
        )
        tail_diff = (
            float(e_hit["avg_tail_comp_delta"]) - float(u_hit["avg_tail_comp_delta"])
            if dual
            else None
        )

        rows.append(
            {
                "seed": seed,
                "step0_baseline_reward": float(u_base_frac),
                "step0_baseline_reward_exact": f"{u_base_frac.numerator}/{u_base_frac.denominator}",
                "baseline_already_at_or_above_target": u_base_frac >= target_frac,
                "status": status,
                "dual_crossing": dual,
                "reward_matched": matched,
                "abs_reward_gap": float(abs_gap_frac) if abs_gap_frac is not None else None,
                "abs_reward_gap_exact": (
                    f"{abs_gap_frac.numerator}/{abs_gap_frac.denominator}"
                    if abs_gap_frac is not None
                    else None
                ),
                "unconstrained": u_hit,
                "ellipsoid": e_hit,
                "ce_delta_diff_ell_minus_unc": ce_diff,
                "vnll_delta_diff_ell_minus_unc": vnll_diff,
                "tail_comp_delta_diff_ell_minus_unc": tail_diff,
            }
        )

    matched_rows = [r for r in rows if r["reward_matched"]]
    matched_summary: Optional[Dict[str, Any]] = None
    if matched_rows:
        matched_summary = {
            "n_matched": len(matched_rows),
            "n_total_seeds": len(seeds),
            "matched_seeds": matched_seeds,
            "mean_ce_delta_diff": statistics.mean(
                [r["ce_delta_diff_ell_minus_unc"] for r in matched_rows]
            ),
            "mean_vnll_delta_diff": statistics.mean(
                [r["vnll_delta_diff_ell_minus_unc"] for r in matched_rows]
            ),
            "mean_tail_comp_delta_diff": statistics.mean(
                [r["tail_comp_delta_diff_ell_minus_unc"] for r in matched_rows]
            ),
            "mean_abs_reward_gap": statistics.mean(
                [r["abs_reward_gap"] for r in matched_rows]
            ),
        }

    return {
        "target_str": target_str,
        "target_exact": f"{target_frac.numerator}/{target_frac.denominator}",
        "tolerance_str": tol_str,
        "tolerance_exact": f"{tol_frac.numerator}/{tol_frac.denominator}",
        "n_dual_crossing": len(dual_seeds),
        "dual_crossing_seeds": dual_seeds,
        "n_reward_matched": len(matched_seeds),
        "reward_matched_seeds": matched_seeds,
        "per_seed": rows,
        "matched_summary": matched_summary,
    }


def render_summary(
    per_arm: Dict[str, List[Dict[str, Any]]],
    args: argparse.Namespace,
    resolved_dtype: str,
    tf32_active: bool,
    gpu_name: str,
    commit_sha: Optional[str],
) -> Tuple[Dict[str, Any], str]:
    present_arms = [
        arm for arm in ("Unconstrained-GRPO", "Ellipsoid-GRPO") if per_arm.get(arm)
    ]
    both_arms = len(present_arms) == 2
    unc_by_seed = (
        {int(r["seed"]): r for r in per_arm["Unconstrained-GRPO"]}
        if "Unconstrained-GRPO" in present_arms
        else {}
    )
    ell_by_seed = (
        {int(r["seed"]): r for r in per_arm["Ellipsoid-GRPO"]}
        if "Ellipsoid-GRPO" in present_arms
        else {}
    )
    seeds = list(args.seeds)
    eval_steps = _scheduled_eval_steps(args.grpo_steps, args.eval_every)

    arm_summary: Dict[str, Any] = {}
    for arm in present_arms:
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
        ev_m, ev_s = _mean_std([r["boolq_eval_valid_rate"] * 100 for r in runs])
        ec_m, ec_s = _mean_std([r["boolq_eval_correct_rate"] * 100 for r in runs])
        he_m, he_s = _mean_std([r["boolq_eval_mean_token_entropy"] for r in runs])
        h0_m, h0_s = _mean_std([r["boolq_eval_first_token_entropy"] for r in runs])
        mem_m = statistics.mean([r["max_bytes_per_task"] for r in runs])
        wall_m = statistics.mean([r["wall_sec"] for r in runs])
        proj_t_m = statistics.mean([r["sampler_diagnostics"]["proj_wall_sec"] for r in runs])

        arm_summary[arm] = {
            "sst2_acc_pct": {"mean": s_m, "std": s_s},
            "ag_news_acc_pct": {"mean": a_m, "std": a_s},
            "avg_forgetting_pct": {"mean": f_m, "std": f_s},
            "avg_ce_delta": {"mean": c_m, "std": c_s},
            "avg_vnll_delta": {"mean": v_m, "std": v_s},
            "avg_tail_comp_delta": {"mean": t_m, "std": t_s},
            "boolq_acc_pct": {"mean": ba_m, "std": ba_s},
            "boolq_reward": {"mean": br_m, "std": br_s},
            "boolq_reward_delta": {"mean": bd_m, "std": bd_s},
            "boolq_eval_valid_rate_pct": {"mean": ev_m, "std": ev_s},
            "boolq_eval_correct_rate_pct": {"mean": ec_m, "std": ec_s},
            "boolq_eval_mean_token_entropy": {"mean": he_m, "std": he_s},
            "boolq_eval_first_token_entropy": {"mean": h0_m, "std": h0_s},
            "max_bytes_per_task": int(round(mem_m)),
            "mean_wall_sec": wall_m,
            "mean_proj_wall_sec": proj_t_m,
        }

    primary_paired: Optional[Dict[str, Any]] = None
    target_analyses: Dict[str, Any] = {}
    paired_per_seed: List[Dict[str, Any]] = []

    if both_arms:
        for seed in seeds:
            u = unc_by_seed[seed]
            e = ell_by_seed[seed]
            u_r_frac = checkpoint_exact_reward(u)
            e_r_frac = checkpoint_exact_reward(e)
            r_diff_frac = e_r_frac - u_r_frac
            paired_per_seed.append(
                {
                    "seed": seed,
                    "unconstrained_reward": float(u_r_frac),
                    "ellipsoid_reward": float(e_r_frac),
                    "reward_diff_ell_minus_unc": float(r_diff_frac),
                    "reward_diff_exact": f"{r_diff_frac.numerator}/{r_diff_frac.denominator}",
                    "unconstrained_ce_delta": u["avg_ce_delta"],
                    "ellipsoid_ce_delta": e["avg_ce_delta"],
                    "ce_delta_diff_ell_minus_unc": e["avg_ce_delta"] - u["avg_ce_delta"],
                    "unconstrained_vnll_delta": u["avg_vnll_delta"],
                    "ellipsoid_vnll_delta": e["avg_vnll_delta"],
                    "vnll_delta_diff_ell_minus_unc": e["avg_vnll_delta"] - u["avg_vnll_delta"],
                    "unconstrained_tail_comp_delta": u["avg_tail_comp_delta"],
                    "ellipsoid_tail_comp_delta": e["avg_tail_comp_delta"],
                    "tail_comp_delta_diff_ell_minus_unc": e["avg_tail_comp_delta"]
                    - u["avg_tail_comp_delta"],
                    "forgetting_diff_ell_minus_unc": e["avg_forgetting"] - u["avg_forgetting"],
                }
            )

        primary_paired = {
            "step": args.grpo_steps,
            "seeds": seeds,
            "per_seed": paired_per_seed,
            "mean_ce_delta_diff": statistics.mean(
                [r["ce_delta_diff_ell_minus_unc"] for r in paired_per_seed]
            ),
            "mean_vnll_delta_diff": statistics.mean(
                [r["vnll_delta_diff_ell_minus_unc"] for r in paired_per_seed]
            ),
            "mean_tail_comp_delta_diff": statistics.mean(
                [r["tail_comp_delta_diff_ell_minus_unc"] for r in paired_per_seed]
            ),
            "mean_reward_diff": statistics.mean(
                [r["reward_diff_ell_minus_unc"] for r in paired_per_seed]
            ),
            "mean_abs_reward_gap": statistics.mean(
                [abs(r["reward_diff_ell_minus_unc"]) for r in paired_per_seed]
            ),
            "mean_forgetting_diff_pct": statistics.mean(
                [r["forgetting_diff_ell_minus_unc"] * 100 for r in paired_per_seed]
            ),
        }

        target_analyses = {
            tgt_s: analyze_reward_target_exact(
                seeds, unc_by_seed, ell_by_seed, target_str=tgt_s, tol_str=args.match_tol
            )
            for tgt_s in args.reward_targets
        }

    first_run = per_arm[present_arms[0]][0]
    maj_base = first_run["baseline_step0"]["boolq_eval_majority_baseline"]
    n_eval_bq = first_run["baseline_step0"]["boolq_eval_n"]

    wall_line = ""
    if both_arms:
        unc_wall = arm_summary["Unconstrained-GRPO"]["mean_wall_sec"]
        ell_wall = arm_summary["Ellipsoid-GRPO"]["mean_wall_sec"]
        ell_proj_wall = arm_summary["Ellipsoid-GRPO"]["mean_proj_wall_sec"]
        wall_ratio = ell_wall / max(unc_wall, 1e-6)
        wall_line = (
            f"- **Wall Time / Seed:** Unconstrained `{unc_wall:.1f} s` vs. Ellipsoid "
            f"`{ell_wall:.1f} s` (`{wall_ratio:.2f}×`, of which synchronized projector+check time = `{ell_proj_wall:.1f} s`)"
        )

    lines = [
        f"# Continual SFT -> Reference-Free Ellipsoid-GRPO ({args.model})",
        "",
        f"- **Provenance:** `gpu={gpu_name}` | `git_sha={commit_sha or 'unknown'}` | `base_dtype={resolved_dtype}` (`lora=fp32`), `tf32={tf32_active}`",
        f"- **Pipeline:** SFT (`sst2` -> `ag_news`) -> GRPO (`boolq`, `beta_KL = 0`, `beta_ent = {args.beta_ent}`, `projection_mode={args.projection_mode}`, `arms={present_arms}`)",
        f"- **Seeds:** {seeds} | **SFT Steps:** {args.sft_steps} (`lr={args.sft_lr}`) | **GRPO Steps:** {args.grpo_steps} (`lr={args.rl_lr}`, `G={args.group_size}`, `T={args.temperature}`, `epochs={args.grpo_epochs}`)",
        f"- **Scheduled Checkpoints:** {eval_steps} | **BoolQ Eval Split:** `n={n_eval_bq}`, majority-class baseline `{maj_base*100:.1f}%`, eval `T={args.eval_temperature}`",
        f"- **Exact Reward & Threshold Arithmetic:** `R = Fraction(9*C + V, 10*N)`; targets `{args.reward_targets}` and inclusive tolerance `{args.match_tol}` parsed via exact decimal `Fraction(str)`",
    ]
    if wall_line:
        lines.append(wall_line)
    lines.extend(
        [
            "- **CE Decomposition:** `Prior CE Delta = Prior Verb NLL Delta + Prior Tail Comp Delta`, where `Tail Comp = softplus(z_tail - z_{V_k}) = -log p(V_k | x)`",
            "",
            f"## 1. Equal-Step Aggregate Summary (Step {args.grpo_steps})",
            "",
            "| Method | SST-2 Acc | AG News Acc | Avg Prior Forget | Prior CE Delta | Prior Verb NLL Delta | Prior Tail Comp Delta | BoolQ Eval Rwd | Eval Valid | Eval Correct | Eval Entropy (H / H0) | Memory / Task | Wall / Seed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in present_arms:
        s = arm_summary[arm]
        lines.append(
            f"| **{arm}** | {s['sst2_acc_pct']['mean']:.1f} +/- {s['sst2_acc_pct']['std']:.1f}% | "
            f"{s['ag_news_acc_pct']['mean']:.1f} +/- {s['ag_news_acc_pct']['std']:.1f}% | "
            f"{s['avg_forgetting_pct']['mean']:+.1f} +/- {s['avg_forgetting_pct']['std']:.1f}% | "
            f"{s['avg_ce_delta']['mean']:+.4f} +/- {s['avg_ce_delta']['std']:.4f} | "
            f"{s['avg_vnll_delta']['mean']:+.4f} +/- {s['avg_vnll_delta']['std']:.4f} | "
            f"{s['avg_tail_comp_delta']['mean']:+.4f} +/- {s['avg_tail_comp_delta']['std']:.4f} | "
            f"**{s['boolq_reward']['mean']:.4f} +/- {s['boolq_reward']['std']:.4f}** | "
            f"{s['boolq_eval_valid_rate_pct']['mean']:.1f}% | "
            f"{s['boolq_eval_correct_rate_pct']['mean']:.1f}% | "
            f"{s['boolq_eval_mean_token_entropy']['mean']:.3f} / {s['boolq_eval_first_token_entropy']['mean']:.3f} | "
            f"{_fmt_bytes(s['max_bytes_per_task'])} | {s['mean_wall_sec']:.1f} s |"
        )

    if both_arms and primary_paired is not None:
        lines.extend(
            [
                "",
                f"## 2. Primary Equal-Step Paired Comparison (Step {args.grpo_steps}, Ellipsoid minus Unconstrained)",
                "",
                "| Seed | Unc BoolQ Rwd | Ell BoolQ Rwd | Unc CE Δ | Ell CE Δ | Paired CE Δ (E−U) | Paired Verb Δ (E−U) | Paired Tail Δ (E−U) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in paired_per_seed:
            lines.append(
                f"| {row['seed']} | {row['unconstrained_reward']:.4f} | {row['ellipsoid_reward']:.4f} | "
                f"{row['unconstrained_ce_delta']:+.4f} | {row['ellipsoid_ce_delta']:+.4f} | "
                f"**{row['ce_delta_diff_ell_minus_unc']:+.4f}** | "
                f"{row['vnll_delta_diff_ell_minus_unc']:+.4f} | "
                f"{row['tail_comp_delta_diff_ell_minus_unc']:+.4f} |"
            )
        lines.append(
            f"| **Mean** | {arm_summary['Unconstrained-GRPO']['boolq_reward']['mean']:.4f} | "
            f"{arm_summary['Ellipsoid-GRPO']['boolq_reward']['mean']:.4f} | "
            f"{arm_summary['Unconstrained-GRPO']['avg_ce_delta']['mean']:+.4f} | "
            f"{arm_summary['Ellipsoid-GRPO']['avg_ce_delta']['mean']:+.4f} | "
            f"**{primary_paired['mean_ce_delta_diff']:+.4f}** | "
            f"**{primary_paired['mean_vnll_delta_diff']:+.4f}** | "
            f"**{primary_paired['mean_tail_comp_delta_diff']:+.4f}** |"
        )

    lines.extend(
        [
            "",
            "## 3. Cumulative Training-Sampler & Projector Attribution Diagnostics",
            "",
            "| Seed | Arm | Sampled Valid | Sampled Correct | Contrast Groups (`max>min`) | Outer Steps w/ Proj | Inner Proj Updates | Active Witness Bwds | Sync Proj Time | All Feas |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for seed in seeds:
        for arm in present_arms:
            run = (unc_by_seed if arm == "Unconstrained-GRPO" else ell_by_seed)[seed]
            sd = run["sampler_diagnostics"]
            lines.append(
                f"| {seed} | {arm} | {sd['valid_answer_rate']*100:.2f}% ({sd['n_valid']}/{sd['n_total']}) | "
                f"{sd['correct_answer_rate']*100:.2f}% ({sd['n_correct']}/{sd['n_total']}) | "
                f"{sd['contrast_group_frac']*100:.2f}% ({sd['n_contrast_groups']}/{sd['n_groups']}) | "
                f"{sd['jvp_triggers']}/{sd['grpo_steps']} | "
                f"{sd['inner_proj_count']}/{sd['inner_total_updates']} | "
                f"{sd['active_witness_backwards']} | "
                f"{sd['proj_wall_sec']:.2f} s | "
                f"{'Y' if sd['all_feasible_verified'] else 'N'} |"
            )

    if both_arms:
        lines.append("")
        lines.append("## 4. First-Crossing Reward-Target Analyses (Exact Rational Comparison)")
        for tgt_key, ta in target_analyses.items():
            lines.extend(
                [
                    "",
                    f"### Target Eval Reward >= {tgt_key} (Exact `{ta['target_exact']}`, Match Tolerance <= `{ta['tolerance_str']}` / `{ta['tolerance_exact']}`)",
                    f"- **Dual-crossing pairs:** {ta['n_dual_crossing']}/{len(seeds)} (seeds: {ta['dual_crossing_seeds']})",
                    f"- **Reward-matched pairs:** {ta['n_reward_matched']}/{len(seeds)} (seeds: {ta['reward_matched_seeds']})",
                    "",
                    "| Seed | Step-0 Rwd | Status | Unc Step / Rwd | Ell Step / Rwd | Exact Gap | Unc CE (Verb / Tail) | Ell CE (Verb / Tail) | CE Diff (E−U) |",
                    "|---:|---:|---|---|---|---:|---|---|---:|",
                ]
            )
            for r in ta["per_seed"]:
                u_h = r["unconstrained"]
                e_h = r["ellipsoid"]
                u_str = f"step {u_h['step']} ({u_h['boolq_reward']:.4f})" if u_h else "unreached"
                e_str = f"step {e_h['step']} ({e_h['boolq_reward']:.4f})" if e_h else "unreached"
                gap_str = (
                    f"{r['abs_reward_gap']:.4f} ({r['abs_reward_gap_exact']})"
                    if r["abs_reward_gap"] is not None
                    else "—"
                )
                u_ce = (
                    f"{u_h['avg_ce_delta']:+.4f} ({u_h['avg_vnll_delta']:+.4f} / {u_h['avg_tail_comp_delta']:+.4f})"
                    if u_h
                    else "—"
                )
                e_ce = (
                    f"{e_h['avg_ce_delta']:+.4f} ({e_h['avg_vnll_delta']:+.4f} / {e_h['avg_tail_comp_delta']:+.4f})"
                    if e_h
                    else "—"
                )
                diff_str = (
                    f"{r['ce_delta_diff_ell_minus_unc']:+.4f}"
                    if r["ce_delta_diff_ell_minus_unc"] is not None
                    else "—"
                )
                flag = " *" if r["baseline_already_at_or_above_target"] else ""
                lines.append(
                    f"| {r['seed']} | {r['step0_baseline_reward']:.4f}{flag} | {r['status']} | "
                    f"{u_str} | {e_str} | {gap_str} | {u_ce} | {e_ce} | {diff_str} |"
                )

            ms = ta["matched_summary"]
            if ms is not None:
                lines.append(
                    f"\nMatched-pair mean ({ms['n_matched']}/{ms['n_total_seeds']}, seeds {ms['matched_seeds']}): "
                    f"**CE Diff = {ms['mean_ce_delta_diff']:+.4f}** "
                    f"(Verb NLL Diff = {ms['mean_vnll_delta_diff']:+.4f}, "
                    f"Tail Comp Diff = {ms['mean_tail_comp_delta_diff']:+.4f}, "
                    f"Mean Abs Reward Gap = {ms['mean_abs_reward_gap']:.4f})."
                )
            else:
                lines.append(
                    f"\nMatched-pair summary (0/{len(seeds)}): unavailable (no seed pair satisfied dual crossing within <= {ta['tolerance_str']})."
                )

    lines.extend(
        [
            "",
            "## 5. Per-Checkpoint BoolQ Predicted Yes/No Counts, Entropy & Retention Trajectory",
            "",
            "| Seed | Arm | Step | Eval Rwd | Correct | Pred Yes / No / Inv | Confusion (TP/FP/TN/FN) | Eval H / H0 | CE Δ (Verb / Tail) |",
            "|---:|---|---:|---:|---:|---|---|---|---|",
        ]
    )
    for seed in seeds:
        base_run = (unc_by_seed if unc_by_seed else ell_by_seed)[seed]
        base = base_run["baseline_step0"]
        bc = base["boolq_eval_confusion"]
        lines.append(
            f"| {seed} | Pre-RL Baseline | 0 | {base['boolq_reward']:.4f} | "
            f"{base['boolq_eval_correct_rate']*100:.1f}% | "
            f"{base['boolq_eval_pred_yes']} / {base['boolq_eval_pred_no']} / {base['boolq_eval_pred_invalid']} | "
            f"{bc['tp']}/{bc['fp']}/{bc['tn']}/{bc['fn']} | "
            f"{base['boolq_eval_mean_token_entropy']:.3f} / {base['boolq_eval_first_token_entropy']:.3f} | "
            f"+0.0000 (+0.0000 / +0.0000) |"
        )
        for arm in present_arms:
            run = (unc_by_seed if arm == "Unconstrained-GRPO" else ell_by_seed)[seed]
            for ck in run["checkpoints"]:
                cf = ck["boolq_eval_confusion"]
                lines.append(
                    f"| {seed} | {arm} | {ck['step']} | {ck['boolq_reward']:.4f} | "
                    f"{ck['boolq_eval_correct_rate']*100:.1f}% | "
                    f"{ck['boolq_eval_pred_yes']} / {ck['boolq_eval_pred_no']} / {ck['boolq_eval_pred_invalid']} | "
                    f"{cf['tp']}/{cf['fp']}/{cf['tn']}/{cf['fn']} | "
                    f"{ck['boolq_eval_mean_token_entropy']:.3f} / {ck['boolq_eval_first_token_entropy']:.3f} | "
                    f"{ck['avg_ce_delta']:+.4f} ({ck['avg_vnll_delta']:+.4f} / {ck['avg_tail_comp_delta']:+.4f}) |"
                )

    summary_payload = {
        "equal_step_arms": arm_summary,
        "primary_paired": primary_paired,
        "reward_targets": target_analyses,
    }
    return summary_payload, "\n".join(lines) + "\n"


def main() -> None:
    is_cpu = not torch.cuda.is_available()
    parser = argparse.ArgumentParser(
        description="Continual SFT -> Reference-Free Ellipsoid-GRPO Benchmark (Exact Rational Crossings & Optional Entropy Bonus)"
    )
    parser.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--base-dtype", type=str, choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--no-tf32", action="store_true", help="Disable CUDA TF32 Tensor Cores.")
    parser.add_argument(
        "--projection-mode",
        type=str,
        choices=["newton_dykstra", "tangent_jvp"],
        default="newton_dykstra",
        help="Post-step feasibility projector: newton_dykstra (v1.2 fast) or tangent_jvp (v1.1).",
    )
    parser.add_argument(
        "--arms",
        type=str,
        nargs="+",
        choices=["Unconstrained-GRPO", "Ellipsoid-GRPO"],
        default=["Unconstrained-GRPO", "Ellipsoid-GRPO"],
        help="Which GRPO arms to execute (single arm supported for preregistered 1-seed gate).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--sft-steps", type=int, default=15 if is_cpu else 30)
    parser.add_argument("--grpo-steps", type=int, default=10 if is_cpu else 60)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4 if is_cpu else 8)
    parser.add_argument("--rl-batch-size", type=int, default=2 if is_cpu else 4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--gen-len", type=int, default=4)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument(
        "--beta-ent",
        type=float,
        default=0.0,
        help="Token-level Shannon entropy bonus coefficient (-beta_ent * H(pi_theta)); 0.0 = v1.2 baseline.",
    )
    parser.add_argument("--temperature", type=float, default=1.15)
    parser.add_argument("--eval-temperature", type=float, default=0.7)
    parser.add_argument(
        "--rl-eval-samples",
        type=int,
        default=0,
        help="BoolQ test prompts evaluated per checkpoint (0 = all n_test examples).",
    )
    parser.add_argument(
        "--reward-targets",
        type=str,
        nargs="+",
        default=["0.55", "0.60"],
        help="Exact decimal strings parsed via Fraction(s) for first-crossing targets.",
    )
    parser.add_argument(
        "--match-tol",
        type=str,
        default="0.03",
        help="Exact decimal string parsed via Fraction(s) for inclusive reward-match tolerance.",
    )
    parser.add_argument("--max-len", type=int, default=64 if is_cpu else 192)
    parser.add_argument("--n-train", type=int, default=500)
    parser.add_argument("--n-val", type=int, default=64 if is_cpu else 128)
    parser.add_argument("--n-test", type=int, default=100 if is_cpu else 200)
    parser.add_argument("--sft-lr", type=float, default=3e-4)
    parser.add_argument("--rl-lr", type=float, default=5e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--d-k", type=int, default=8 if is_cpu else 16)
    parser.add_argument("--tangent-rank", type=int, default=8 if is_cpu else 12)
    parser.add_argument("--max-jvp-iters", type=int, default=1 if is_cpu else 2)
    parser.add_argument("--eps-k", type=float, default=0.35)
    parser.add_argument("--al-rho", type=float, default=10.0)
    parser.add_argument("--out-json", type=str, default="results/hf_sft_then_grpo_out.json")
    parser.add_argument("--out-md", type=str, default="results/hf_sft_then_grpo_out.md")
    args = parser.parse_args()

    if args.beta_ent < 0.0:
        raise ValueError(f"--beta-ent must be >= 0.0, got {args.beta_ent}.")
    _ = [Fraction(s) for s in args.reward_targets]
    _ = Fraction(args.match_tol)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    commit_sha = _git_commit_sha()
    tf32_active = _configure_cuda_precision(device, enable_tf32=not args.no_tf32)
    base_dtype, resolved_dtype = _resolve_base_dtype(args.base_dtype, device)
    print(
        f"Device={device} ({gpu_name}) | git={commit_sha or 'unknown'} | Model={args.model} | "
        f"proj={args.projection_mode} | beta_ent={args.beta_ent} | arms={args.arms} | "
        f"base_dtype={resolved_dtype} (lora=fp32) | tf32={tf32_active} | Seeds={args.seeds} | "
        f"sft_steps={args.sft_steps} | grpo_steps={args.grpo_steps} (eval_every={args.eval_every}) | "
        f"rl_lr={args.rl_lr} | G={args.group_size} | T={args.temperature} | "
        f"targets={args.reward_targets} tol={args.match_tol}",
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

    summary, md_table = render_summary(
        per_arm, args, resolved_dtype, tf32_active, gpu_name=gpu_name, commit_sha=commit_sha
    )
    print("\n" + md_table, flush=True)

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(
        json.dumps(
            {
                "config": vars(args),
                "git_commit_sha": commit_sha,
                "gpu_name": gpu_name,
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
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