"""
bench_hf_continual.py — 3-Task Continual SFT Benchmark: MIZPAH-NL-LORA vs. SEQ-LoRA.

Compares unconstrained sequential LoRA (SEQ-LoRA) against MIZPAH-NL-LORA (with
<= 64 KB/task wire-audited witnesses and post-step MIZPAH-JVP) on a real pretrained
HuggingFace CausalLM (default: HuggingFaceTB/SmolLM2-135M).

Usage:
    python bench_hf_continual.py
    python bench_hf_continual.py --model Qwen/Qwen2.5-0.5B --steps 30 --eps-k 0.20
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import random
import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from mizpah_hf_peft import (
    ISO_MEMORY_CAP_BYTES,
    MizpahHFConfig,
    MizpahHFPeftTrainer,
    MizpahHFWitness,
    _deterministic_probe_mode,
    _make_attention_mask,
    calibrate_hf_peft_witness,
)


# ---------------------------------------------------------------------------
# 1. Deterministic 3-Task English Continual Benchmark (Shared "Answer:" Cue)
# ---------------------------------------------------------------------------


@dataclass
class TaskSplit:
    input_ids: torch.Tensor       # (N, L) int64 — includes target token at eval_pos + 1
    attention_mask: torch.Tensor  # (N, L) int64
    labels: torch.Tensor          # (N, L) int64 — -100 everywhere except eval_pos + 1
    eval_pos: torch.Tensor        # (N,)   int64 — position predicting the answer token
    target_ids: torch.Tensor      # (N,)   int64 — vocab ID of the answer token


@dataclass
class ContinualTask:
    task_id: int
    name: str
    verbalizer_ids: List[int]
    train: TaskSplit
    val: TaskSplit
    test: TaskSplit


def _single_token_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(
            f"Verbalizer {text!r} tokenized to {len(ids)} tokens ({ids}); expected 1."
        )
    return int(ids[0])


def _build_task_examples(task_name: str, seed: int) -> List[Tuple[str, str]]:
    rng = random.Random(seed)
    examples: List[Tuple[str, str]] = []

    if task_name == "sentiment":
        pos_adj = ["brilliant", "heartwarming", "superb", "engaging", "delightful", "masterful", "vivid", "refreshing"]
        neg_adj = ["tedious", "predictable", "awful", "clumsy", "boring", "uninspired", "flat", "frustrating"]
        nouns = ["film", "novel", "concert", "documentary", "album", "performance", "series", "exhibit"]
        openers = ["Review:", "Critic note:", "Audience feedback:"]
        for op in openers:
            for adj in pos_adj:
                for n in nouns:
                    examples.append((f"{op} The {n} was {adj} from start to finish.\nAnswer:", " positive"))
            for adj in neg_adj:
                for n in nouns:
                    examples.append((f"{op} The {n} felt {adj} and dragged on.\nAnswer:", " negative"))

    elif task_name == "topic":
        tech_items = [
            "new GPU architecture", "compiler optimization", "quantum processor", "open-source kernel",
            "neural network accelerator", "cloud database engine", "fiber optic router", "microchip lithography",
        ]
        sport_items = [
            "championship overtime", "marathon world record", "goalkeeper penalty save", "tennis grand slam",
            "playoff buzzer beater", "cycling mountain stage", "swimming relay final", "cricket test match",
        ]
        fin_items = [
            "central bank rate hike", "quarterly earnings beat", "sovereign bond yield", "merger valuation",
            "inflation index report", "equity market rally", "currency reserve shift", "dividend payout plan",
        ]
        frames = [
            "Headline: Analysts discuss the {x}.\nAnswer:",
            "News brief: Major update on the {x}.\nAnswer:",
            "Summary: Focus turns to the {x}.\nAnswer:",
            "Report: Coverage highlights the {x}.\nAnswer:",
            "Bulletin: Industry tracks the {x}.\nAnswer:",
        ]
        for fr in frames:
            for x in tech_items:
                examples.append((fr.format(x=x), " tech"))
            for x in sport_items:
                examples.append((fr.format(x=x), " sports"))
            for x in fin_items:
                examples.append((fr.format(x=x), " finance"))

    elif task_name == "entailment":
        yes_pairs = [
            ("A dog is running across the park.", "An animal is outdoors."),
            ("Maria baked bread in the kitchen.", "Someone prepared food."),
            ("The train arrived at noon.", "The train reached the station."),
            ("Two cyclists climbed the steep hill.", "People were riding bicycles."),
            ("Heavy snow closed the mountain road.", "Winter weather affected travel."),
            ("The chef chopped fresh tomatoes.", "Vegetables were being cut."),
            ("Students studied inside the library.", "People were reading or learning."),
            ("The orchestra played a symphony.", "Musicians performed together."),
            ("The bakery opened at dawn.", "The shop started operating in the morning."),
            ("Lightning struck the tall oak tree.", "A tree was hit during a storm."),
        ]
        no_pairs = [
            ("A dog is sleeping on the sofa.", "The dog is swimming in a lake."),
            ("Maria bought a new bicycle.", "Maria sold her only car."),
            ("The train was canceled due to fog.", "The train arrived early."),
            ("The desert remained dry all summer.", "Heavy rain flooded the valley."),
            ("The museum is closed on Mondays.", "Visitors toured the gallery Monday."),
            ("Tom prefers tea over coffee.", "Tom only drinks espresso."),
            ("The store ran out of apples.", "The shelves were full of apples."),
            ("The plane landed safely in Paris.", "The flight never departed."),
            ("The bakery stayed closed all week.", "Customers bought fresh rolls every morning."),
            ("The sky remained clear and sunny.", "Thunderstorms battered the coast all afternoon."),
        ]
        frames = [
            "Premise: {p}\nHypothesis: {h}\nAnswer:",
            "Fact: {p}\nClaim: {h}\nAnswer:",
            "Context: {p}\nStatement: {h}\nAnswer:",
            "Given: {p}\nCheck: {h}\nAnswer:",
            "Observation: {p}\nConclusion: {h}\nAnswer:",
            "Evidence: {p}\nInference: {h}\nAnswer:",
        ]
        for fr in frames:
            for p, h in yes_pairs:
                examples.append((fr.format(p=p, h=h), " yes"))
            for p, h in no_pairs:
                examples.append((fr.format(p=p, h=h), " no"))
    else:
        raise ValueError(f"Unknown task_name: {task_name}")

    rng.shuffle(examples)
    return examples


def _encode_split(
    tokenizer,
    pairs: Sequence[Tuple[str, str]],
    max_len: int,
    pad_token_id: int,
) -> TaskSplit:
    n = len(pairs)
    input_ids = torch.full((n, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((n, max_len), dtype=torch.long)
    labels = torch.full((n, max_len), -100, dtype=torch.long)
    eval_pos = torch.zeros((n,), dtype=torch.long)
    target_ids = torch.zeros((n,), dtype=torch.long)

    for i, (prompt, ans_str) in enumerate(pairs):
        p_ids = tokenizer.encode(prompt, add_special_tokens=True)
        t_id = _single_token_id(tokenizer, ans_str)
        if len(p_ids) + 1 > max_len:
            p_ids = p_ids[-(max_len - 1) :]
        full = p_ids + [t_id]
        L = len(full)
        input_ids[i, :L] = torch.tensor(full, dtype=torch.long)
        attention_mask[i, :L] = 1
        eval_pos[i] = len(p_ids) - 1
        labels[i, len(p_ids)] = t_id
        target_ids[i] = t_id

    return TaskSplit(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        eval_pos=eval_pos,
        target_ids=target_ids,
    )


def build_continual_tasks(
    tokenizer,
    pad_token_id: int,
    max_len: int = 36,
    n_train: int = 40,
    n_val: int = 16,
    n_test: int = 32,
    seed: int = 42,
) -> List[ContinualTask]:
    specs = [
        (0, "sentiment", [" positive", " negative"]),
        (1, "topic", [" tech", " sports", " finance"]),
        (2, "entailment", [" yes", " no"]),
    ]
    tasks: List[ContinualTask] = []
    for tid, name, verbs in specs:
        verb_ids = [_single_token_id(tokenizer, v) for v in verbs]
        all_pairs = _build_task_examples(name, seed=seed + tid)
        needed = n_train + n_val + n_test
        assert len(all_pairs) >= needed, f"Task {name} has only {len(all_pairs)} < {needed} pairs."
        tr_split = _encode_split(tokenizer, all_pairs[:n_train], max_len, pad_token_id)
        va_split = _encode_split(tokenizer, all_pairs[n_train : n_train + n_val], max_len, pad_token_id)
        te_split = _encode_split(tokenizer, all_pairs[n_train + n_val : needed], max_len, pad_token_id)
        tasks.append(
            ContinualTask(
                task_id=tid,
                name=name,
                verbalizer_ids=verb_ids,
                train=tr_split,
                val=va_split,
                test=te_split,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# 2. Evaluation & Continual Runner
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_task_split(
    trainer: MizpahHFPeftTrainer,
    split: TaskSplit,
    verbalizer_ids: Sequence[int],
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[float, float]:
    """Returns (full_vocab_ce, verbalizer_accuracy) on the held-out split."""
    verb_t = torch.tensor(verbalizer_ids, dtype=torch.long, device=device)
    total_ce = 0.0
    correct = 0
    total = split.input_ids.size(0)

    with _deterministic_probe_mode(trainer.model):
        for s in range(0, total, batch_size):
            b_ids = split.input_ids[s : s + batch_size].to(device)
            b_pos = split.eval_pos[s : s + batch_size].to(device)
            b_tgt = split.target_ids[s : s + batch_size].to(device)
            b_mask = _make_attention_mask(b_ids, trainer.pad_token_id)

            logits = trainer.probe_module(b_ids, b_mask, b_pos).float()
            total_ce += float(F.cross_entropy(logits, b_tgt, reduction="sum").item())

            v_logits = logits.index_select(-1, verb_t)
            pred_tokens = verb_t[v_logits.argmax(dim=-1)]
            correct += int((pred_tokens == b_tgt).sum().item())

    return total_ce / float(total), correct / float(total)


def run_arm(
    arm_name: str,
    model_name: str,
    tasks: Sequence[ContinualTask],
    pad_token_id: int,
    use_mizpah: bool,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, object]:
    torch.manual_seed(args.seed)
    t_load = time.perf_counter()
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32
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
    wire_bytes: List[int] = []
    acc_matrix: List[List[float]] = []
    ce_matrix: List[List[float]] = []

    print(
        f"\n==================== ARM: {arm_name} (loaded in {time.perf_counter() - t_load:.1f}s) ====================",
        flush=True,
    )
    for stage_idx, task in enumerate(tasks):
        trainer.snapshot_stage_anchor(reset_optimizer=True)
        n_tr = task.train.input_ids.size(0)
        jvp_count = 0
        t_stage = time.perf_counter()

        for step_i in range(1, args.steps + 1):
            t_step = time.perf_counter()
            perm = torch.randint(0, n_tr, (args.batch_size,))
            b_ids = task.train.input_ids[perm].to(device)
            b_mask = task.train.attention_mask[perm].to(device)
            b_lbl = task.train.labels[perm].to(device)
            active_w = witnesses if use_mizpah else []
            rep = trainer.step_sft(b_ids, b_mask, b_lbl, active_w)
            jvp_count += int(rep.did_jvp_project)

            if step_i == 1 or step_i % 5 == 0 or step_i == args.steps:
                tag = " [JVP]" if rep.did_jvp_project else ""
                print(
                    f"  Stage {stage_idx} ({task.name}) step {step_i:02d}/{args.steps:02d}{tag} | "
                    f"loss={rep.loss_task.item():.3f} | {time.perf_counter() - t_step:.1f}s",
                    flush=True,
                )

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
            wire_bytes.append(len(raw))
            print(
                f"[Sealed {w.task_name}] wire={len(raw):,} B ({len(raw)/1024:.2f} KB <= 64.00 KB) "
                f"| val_maxvol={w.maxvol_bound:.3f}",
                flush=True,
            )

        stage_accs, stage_ces = [], []
        for eval_t in tasks[: stage_idx + 1]:
            ce, acc = evaluate_task_split(trainer, eval_t.test, eval_t.verbalizer_ids, device)
            stage_ces.append(ce)
            stage_accs.append(acc)
        acc_matrix.append(stage_accs)
        ce_matrix.append(stage_ces)

        summary = " | ".join(
            f"{tasks[k].name}: acc={stage_accs[k]*100:.1f}%, ce={stage_ces[k]:.3f}"
            for k in range(stage_idx + 1)
        )
        print(
            f"[After Stage {stage_idx} ({task.name}) | JVP={jvp_count}/{args.steps} | "
            f"{time.perf_counter() - t_stage:.1f}s] {summary}",
            flush=True,
        )

    final_accs = acc_matrix[-1]
    final_ces = ce_matrix[-1]
    avg_acc = sum(final_accs) / len(final_accs)
    forgetting = [
        acc_matrix[k][k] - final_accs[k] for k in range(len(tasks) - 1)
    ]
    avg_forgetting = sum(forgetting) / len(forgetting)
    ce_deltas = [
        final_ces[k] - ce_matrix[k][k] for k in range(len(tasks) - 1)
    ]
    avg_ce_delta = sum(ce_deltas) / len(ce_deltas)

    return {
        "arm": arm_name,
        "final_accs": final_accs,
        "avg_acc": avg_acc,
        "avg_forgetting": avg_forgetting,
        "avg_ce_delta": avg_ce_delta,
        "max_wire_bytes": max(wire_bytes) if wire_bytes else 0,
    }


def main() -> None:
    is_cpu = not torch.cuda.is_available()
    parser = argparse.ArgumentParser(description="3-Task Continual SFT: MIZPAH-NL-LORA vs SEQ-LoRA")
    parser.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--steps", type=int, default=10 if is_cpu else 20, help="SFT steps per task")
    parser.add_argument("--batch-size", type=int, default=4 if is_cpu else 8)
    parser.add_argument("--max-len", type=int, default=36)
    parser.add_argument("--n-test", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--d-k", type=int, default=8 if is_cpu else 16, help="MaxVol probe count")
    parser.add_argument("--max-verbalizer", type=int, default=8, help="Compressed verbalizer slots")
    parser.add_argument("--tangent-rank", type=int, default=8 if is_cpu else 12)
    parser.add_argument("--max-jvp-iters", type=int, default=1 if is_cpu else 2)
    parser.add_argument("--eps-k", type=float, default=0.20, help="Ellipsoid forgetting slack")
    parser.add_argument("--al-rho", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Device: {device} | Model: {args.model} | steps={args.steps} | "
        f"bsz={args.batch_size} | d_k={args.d_k} | V_k={args.max_verbalizer} | "
        f"r_tan={args.tangent_rank} | eps_k={args.eps_k}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    tasks = build_continual_tasks(
        tokenizer,
        pad_token_id=pad_id,
        max_len=args.max_len,
        n_test=args.n_test,
        seed=args.seed,
    )

    res_seq = run_arm("SEQ-LoRA", args.model, tasks, pad_id, use_mizpah=False, args=args, device=device)
    res_mzp = run_arm("MIZPAH-NL-LORA", args.model, tasks, pad_id, use_mizpah=True, args=args, device=device)

    print("\n==================== FINAL COMPARISON ====================", flush=True)
    print(f"{'Method':<18} | {'Avg Acc':>8} | {'Avg Forget':>10} | {'Avg CE Delta':>12} | {'Max Bytes/Task':>14}")
    print("-" * 74)
    for r in (res_seq, res_mzp):
        print(
            f"{r['arm']:<18} | {r['avg_acc']*100:>7.1f}% | "
            f"{r['avg_forgetting']*100:>+9.1f}% | {r['avg_ce_delta']:>+12.4f} | "
            f"{r['max_wire_bytes']:>12,} B"
        )


if __name__ == "__main__":
    main()