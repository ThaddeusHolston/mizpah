"""
tests/test_mizpah_hf_peft.py — CPU/GPU Invariant Suite for mizpah_hf_peft.py.

Verifies:
1. True pre-lm_head hidden-state slicing matches full PeftModel forward logits at eval_pos.
2. _deterministic_probe_mode disables lora_dropout for repeatable c_k(theta) and restores
   training state even if an exception is raised.
3. Wire-format serialization (MZP3) stays strictly <= 65,536 B/task and round-trips losslessly.
4. Scoped SDPBackend.MATH vmap(jvp) matches central finite differences on a HuggingFace
   LlamaForCausalLM + PeftModel.
5. P_perp row mean-centering in compress_open_vocab_logits is strictly shift-invariant
   and zero-mean per row while preserving exact softmax probabilities.
6. max_verbalizer=None selects strictly the unique target verbalizers (zero filler tokens).
7. KV-cached sample_hf_group_rollouts with right-padded / variable-length prompts aligns
   to left-padding and matches uncached forward log-probs (importance ratio == 1.0).
8. EOS masking zeroes completion_mask and old_token_logps and pads all tokens after EOS.
9. Tied-reward (zero-advantage) step_grpo stays NaN-free and preserves witness feasibility.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from mizpah_hf_peft import (
    ISO_MEMORY_CAP_BYTES,
    MizpahHFConfig,
    MizpahHFPeftTrainer,
    MizpahHFWitness,
    _PreHeadProbeModule,
    _deterministic_probe_mode,
    _left_pad_prompts,
    _make_attention_mask,
    build_active_tangent_basis,
    calibrate_hf_peft_witness,
    compress_open_vocab_logits,
    compute_hf_grpo_surrogate_loss,
    flatten_tensor_list,
    resolve_hf_backbone_and_head,
    sample_hf_group_rollouts,
    unflatten_to_shapes,
)


def _build_tiny_llama_peft(
    seed: int = 0,
    vocab_size: int = 256,
    lora_dropout: float = 0.05,
    init_lora_b_nonzero: bool = True,
) -> torch.nn.Module:
    torch.manual_seed(seed)
    base_cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        pad_token_id=0,
    )
    base_model = LlamaForCausalLM(base_cfg)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    if init_lora_b_nonzero:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and "lora_B" in name:
                    param.normal_(mean=0.0, std=0.05)
    return model


def test_pre_lm_head_slicing_matches_full_forward() -> None:
    """Test 1: _PreHeadProbeModule logits match full PeftModel logits at arbitrary eval_pos."""
    model = _build_tiny_llama_peft(seed=1, lora_dropout=0.0)
    model.eval()

    backbone, lm_head, vocab_size = resolve_hf_backbone_and_head(model)
    assert vocab_size == 256
    probe_mod = _PreHeadProbeModule(backbone, lm_head)

    bsz, seq_len = 6, 24
    input_ids = torch.randint(1, vocab_size, (bsz, seq_len), dtype=torch.long)
    eval_pos = torch.tensor([5, 11, 17, 23, 8, 19], dtype=torch.long)
    attn_mask = _make_attention_mask(input_ids, pad_token_id=0)

    with torch.no_grad():
        full_out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        batch_idx = torch.arange(bsz)
        expected_logits = full_out.logits[batch_idx, eval_pos]
        sliced_logits = probe_mod(input_ids, attn_mask, eval_pos)

    max_diff = float((sliced_logits - expected_logits).abs().max().item())
    assert sliced_logits.shape == (bsz, vocab_size)
    assert max_diff < 1e-5, f"Pre-lm_head slicing drift too large: {max_diff:.3e}"


def test_deterministic_probe_mode_toggles_and_restores_dropout() -> None:
    """Test 2: _deterministic_probe_mode silences lora_dropout and restores state on exit/error."""
    model = _build_tiny_llama_peft(seed=2, lora_dropout=0.5)
    model.train()

    dropout_mods = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    assert len(dropout_mods) > 0, "Expected PEFT lora_dropout modules to be present."
    assert all(m.training for m in dropout_mods)

    trainer = MizpahHFPeftTrainer(model, MizpahHFConfig(lr=1e-3), pad_token_id=0)
    tr_ids = torch.randint(3, 256, (16, 32), dtype=torch.long)
    val_ids = torch.randint(3, 256, (12, 32), dtype=torch.long)
    tr_pos = torch.full((16,), 31, dtype=torch.long)
    val_pos = torch.full((12,), 31, dtype=torch.long)
    val_targets = (val_ids[:, -1] % 8) + 16

    w = calibrate_hf_peft_witness(
        model=model,
        train_ids=tr_ids,
        train_eval_pos=tr_pos,
        val_ids=val_ids,
        val_eval_pos=val_pos,
        val_targets=val_targets,
        task_id=0,
        task_name="drop_test",
        pad_token_id=0,
        d_k=8,
        max_verbalizer=16,
        eps_k=0.01,
    )

    with torch.no_grad(), _deterministic_probe_mode(model):
        assert all(not m.training for m in dropout_mods)
        c1, q1 = trainer.evaluate_witness(w)
        c2, q2 = trainer.evaluate_witness(w)

    assert float((c1 - c2).abs().item()) == 0.0
    assert float((q1 - q2).abs().item()) == 0.0
    assert all(m.training for m in dropout_mods)

    with pytest.raises(RuntimeError, match="forced_error"):
        with _deterministic_probe_mode(model):
            assert all(not m.training for m in dropout_mods)
            raise RuntimeError("forced_error")

    assert all(m.training for m in dropout_mods)


def test_hf_witness_64kb_cap_and_wire_roundtrip() -> None:
    """Test 3: Standard d_k=32, L=128, |V_k|=63 witness stays <= 64 KB and round-trips exactly."""
    model = _build_tiny_llama_peft(seed=3, lora_dropout=0.05)

    tr_ids = torch.randint(3, 256, (64, 128), dtype=torch.long)
    val_ids = torch.randint(3, 256, (32, 128), dtype=torch.long)
    tr_pos = torch.full((64,), 127, dtype=torch.long)
    val_pos = torch.full((32,), 127, dtype=torch.long)
    val_targets = (val_ids[:, -1] % 8) + 16

    w = calibrate_hf_peft_witness(
        model=model,
        train_ids=tr_ids,
        train_eval_pos=tr_pos,
        val_ids=val_ids,
        val_eval_pos=val_pos,
        val_targets=val_targets,
        task_id=4,
        task_name="hf_roundtrip",
        pad_token_id=0,
        d_k=32,
        max_verbalizer=63,
        eps_k=0.01,
    )

    raw = w.to_bytes(enforce_cap=True, max_bytes=ISO_MEMORY_CAP_BYTES)
    assert len(raw) == w.episodic_bytes()
    assert len(raw) <= ISO_MEMORY_CAP_BYTES

    restored = MizpahHFWitness.from_bytes(raw, task_name=w.task_name)
    assert restored.task_id == w.task_id
    assert restored.vocab_size == w.vocab_size
    assert torch.equal(restored.probe_token_ids, w.probe_token_ids)
    assert torch.equal(restored.probe_eval_pos, w.probe_eval_pos)
    assert torch.equal(restored.verbalizer_ids, w.verbalizer_ids)
    assert torch.allclose(restored.W_k, w.W_k, atol=0.0, rtol=0.0)
    assert torch.allclose(restored.B_k, w.B_k, atol=0.0, rtol=0.0)
    assert torch.allclose(restored.xi_dual, w.xi_dual, atol=0.0, rtol=0.0)
    assert float(restored.R_k.item()) == pytest.approx(float(w.R_k.item()), abs=1e-7)
    assert float(restored.center_energy.item()) == pytest.approx(
        float(w.center_energy.item()), abs=1e-7
    )


def test_sdp_math_vmap_jvp_matches_finite_differences_on_peft_model() -> None:
    """Test 4: Scoped SDPBackend.MATH vmap(jvp) matches central finite differences on PeftModel."""
    model = _build_tiny_llama_peft(seed=4, lora_dropout=0.05)
    trainer = MizpahHFPeftTrainer(model, MizpahHFConfig(lr=1e-3), pad_token_id=0)

    tr_ids = torch.randint(3, 256, (16, 20), dtype=torch.long)
    val_ids = torch.randint(3, 256, (12, 20), dtype=torch.long)
    tr_pos = torch.full((16,), 19, dtype=torch.long)
    val_pos = torch.full((12,), 19, dtype=torch.long)
    val_targets = (val_ids[:, -1] % 8) + 16

    w = calibrate_hf_peft_witness(
        model=model,
        train_ids=tr_ids,
        train_eval_pos=tr_pos,
        val_ids=val_ids,
        val_eval_pos=val_pos,
        val_targets=val_targets,
        task_id=0,
        task_name="jvp_fd_check",
        pad_token_id=0,
        d_k=6,
        max_verbalizer=12,
        eps_k=0.01,
    )

    p_flat = flatten_tensor_list([p.detach().float() for p in trainer.lora_params])
    torch.manual_seed(99)
    dirs = [torch.randn_like(p_flat) for _ in range(3)]
    basis = build_active_tangent_basis(dirs, max_rank=3)

    primals_tuple = tuple(p.detach().clone() for p in trainer.lora_params)
    A_jvp, _ = trainer._compute_witness_tangent_jacobian(
        primals_tuple=primals_tuple, basis=basis, witness=w
    )
    assert not torch.isnan(A_jvp).any()

    eps_fd = 1e-3
    probe_ids = w.probe_token_ids.long()
    probe_pos = w.probe_eval_pos.long()
    probe_mask = _make_attention_mask(probe_ids, pad_token_id=0)
    tail_ids = w.tail_ids(p_flat.device)

    def _eval_whitened(flat_theta: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), _deterministic_probe_mode(model):
            for p, t_val in zip(
                trainer.lora_params, unflatten_to_shapes(flat_theta, trainer.lora_shapes)
            ):
                p.copy_(t_val.to(dtype=p.dtype))
            full_logits = trainer.probe_module(probe_ids, probe_mask, probe_pos)
            z_tilde = compress_open_vocab_logits(full_logits, w.verbalizer_ids, tail_ids)
            return (w.W_k @ z_tilde).reshape(-1)

    fd_cols = []
    for col_idx in range(basis.size(1)):
        v = basis[:, col_idx]
        f_plus = _eval_whitened(p_flat + eps_fd * v)
        f_minus = _eval_whitened(p_flat - eps_fd * v)
        fd_cols.append((f_plus - f_minus) / (2.0 * eps_fd))

    with torch.no_grad():
        for p, orig in zip(trainer.lora_params, primals_tuple):
            p.copy_(orig)

    A_fd = torch.stack(fd_cols, dim=1)
    max_abs_err = float((A_jvp - A_fd).abs().max().item())
    cos_sim = float(
        F.cosine_similarity(A_jvp.reshape(1, -1), A_fd.reshape(1, -1)).item()
    )
    assert max_abs_err < 1e-3, f"JVP vs FD max abs error too large: {max_abs_err:.3e}"
    assert cos_sim > 0.99999, f"JVP vs FD cosine similarity too low: {cos_sim:.6f}"


def test_p_perp_shift_invariance_and_exact_softmax() -> None:
    """Test 5: P_perp row centering is invariant to per-row constant logit shifts."""
    torch.manual_seed(5)
    logits = torch.randn(10, 256)
    verb_ids = torch.tensor([7, 42, 128], dtype=torch.long)

    z1 = compress_open_vocab_logits(logits, verb_ids)
    assert float(z1.mean(dim=-1).abs().max().item()) < 1e-6

    shifts = torch.randn(10, 1) * 25.0
    z2 = compress_open_vocab_logits(logits + shifts, verb_ids)
    assert torch.allclose(z1, z2, atol=1e-5, rtol=1e-5)

    full_probs = F.softmax(logits, dim=-1).index_select(-1, verb_ids)
    comp_probs = F.softmax(z1, dim=-1)[:, :-1]
    assert torch.allclose(comp_probs, full_probs, atol=1e-6, rtol=1e-6)


def test_minimal_verbalizer_selection_no_filler_tokens() -> None:
    """Test 6: max_verbalizer=None selects strictly unique target verbalizers."""
    model = _build_tiny_llama_peft(seed=6, lora_dropout=0.05)

    tr_ids = torch.randint(3, 256, (24, 24), dtype=torch.long)
    val_ids = torch.randint(3, 256, (16, 24), dtype=torch.long)
    tr_pos = torch.full((24,), 23, dtype=torch.long)
    val_pos = torch.full((16,), 23, dtype=torch.long)
    target_choices = torch.tensor([19, 104], dtype=torch.long)
    val_targets = target_choices[torch.arange(16) % 2]

    w = calibrate_hf_peft_witness(
        model=model,
        train_ids=tr_ids,
        train_eval_pos=tr_pos,
        val_ids=val_ids,
        val_eval_pos=val_pos,
        val_targets=val_targets,
        task_id=0,
        task_name="minimal_vk",
        pad_token_id=0,
        d_k=8,
        max_verbalizer=None,
        eps_k=0.05,
    )

    assert torch.equal(w.verbalizer_ids.long(), target_choices)
    assert w.B_k.size(1) == 3  # 2 active verbalizers + 1 collapsed tail


def test_kv_cached_rollouts_left_padding_and_logp_equivalence() -> None:
    """Test 7: Left-padding alignment + KV-cached old_token_logps match uncached forward."""
    model = _build_tiny_llama_peft(seed=7, lora_dropout=0.1)
    model.train()
    trainer = MizpahHFPeftTrainer(model, MizpahHFConfig(lr=1e-3), pad_token_id=0)

    p_ids = torch.zeros((3, 10), dtype=torch.long)
    p_mask = torch.zeros((3, 10), dtype=torch.long)
    lengths = [5, 9, 7]
    for i, L in enumerate(lengths):
        p_ids[i, :L] = torch.randint(5, 250, (L,))
        p_mask[i, :L] = 1

    lp_ids, lp_mask = _left_pad_prompts(p_ids, p_mask, pad_token_id=0)
    assert lp_ids.shape == (3, 9)
    for i, L in enumerate(lengths):
        assert int(lp_mask[i].sum().item()) == L
        assert bool((lp_mask[i, 9 - L :] == 1).all().item())
        assert torch.equal(lp_ids[i, 9 - L :], p_ids[i, :L])

    torch.manual_seed(77)
    rollout = sample_hf_group_rollouts(
        model=model,
        prompt_ids=p_ids,
        gen_len=5,
        group_size=2,
        prompt_attention_mask=p_mask,
        pad_token_id=0,
        eos_token_id=None,
        temperature=0.8,
    )
    assert rollout.prompt_len == 9
    assert rollout.seq_ids.shape == (6, 14)
    assert rollout.old_token_logps.shape == (6, 5)

    in_ids = rollout.seq_ids[:, :-1]
    in_mask = rollout.attention_mask[:, :-1]
    in_pos = (in_mask.cumsum(dim=-1) - 1).clamp_min(0)
    with torch.no_grad(), _deterministic_probe_mode(model):
        out = trainer.probe_module.backbone(
            input_ids=in_ids,
            attention_mask=in_mask,
            position_ids=in_pos,
            use_cache=False,
            return_dict=True,
        )
        h_comp = out.last_hidden_state[:, rollout.prompt_len - 1 :, :]
        logits = trainer.probe_module.lm_head(h_comp).float() / rollout.temperature
        log_probs = F.log_softmax(logits, dim=-1)
        uncached_logps = log_probs.gather(-1, rollout.completion_ids.unsqueeze(-1)).squeeze(-1)

    max_diff = float((rollout.old_token_logps - uncached_logps).abs().max().item())
    assert max_diff < 1e-4, f"KV-cached vs uncached rollout logp mismatch: {max_diff:.3e}"


def test_rollout_eos_masking_zeroes_post_eos_tokens() -> None:
    """Test 8: Tokens generated strictly after eos_token_id are masked, padded, and zero-logp."""
    model = _build_tiny_llama_peft(seed=8, lora_dropout=0.0)
    eos_id = 2
    pad_id = 0

    # Hook lm_head output instead of mutating lm_head.weight (which is tied to embed_tokens)
    _, lm_head, _ = resolve_hf_backbone_and_head(model)

    def _force_eos_hook(_mod, _inp, output: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(output)
        out[..., eos_id] = 50.0
        return out

    handle = lm_head.register_forward_hook(_force_eos_hook)
    try:
        p_ids = torch.randint(5, 200, (2, 6), dtype=torch.long)
        rollout = sample_hf_group_rollouts(
            model=model,
            prompt_ids=p_ids,
            gen_len=5,
            group_size=2,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            temperature=1.0,
        )
    finally:
        handle.remove()

    # First generated token is EOS (included in mask); all subsequent tokens are masked & padded
    assert bool((rollout.completion_ids[:, 0] == eos_id).all().item())
    assert bool((rollout.completion_mask[:, 0] == 1.0).all().item())
    assert bool((rollout.completion_mask[:, 1:] == 0.0).all().item())
    assert bool((rollout.completion_ids[:, 1:] == pad_id).all().item())
    assert bool((rollout.old_token_logps[:, 1:] == 0.0).all().item())


def test_zero_advantage_step_grpo_stability_and_feasibility() -> None:
    """Test 9: Tied-reward (zero-advantage) step_grpo stays finite and preserves feasibility."""
    model = _build_tiny_llama_peft(seed=9, lora_dropout=0.05)
    cfg = MizpahHFConfig(
        lr=2e-3,
        weight_decay=0.0,
        grpo_epochs=2,
        lambda_tr=1e-3,
        enable_post_step_jvp=True,
        jvp_trigger_tol=1e-4,
    )
    trainer = MizpahHFPeftTrainer(model, cfg, pad_token_id=0)

    tr_ids = torch.randint(3, 256, (16, 20), dtype=torch.long)
    val_ids = torch.randint(3, 256, (12, 20), dtype=torch.long)
    tr_pos = torch.full((16,), 19, dtype=torch.long)
    val_pos = torch.full((12,), 19, dtype=torch.long)
    val_targets = torch.tensor([16, 17] * 6, dtype=torch.long)

    w0 = calibrate_hf_peft_witness(
        model=model,
        train_ids=tr_ids,
        train_eval_pos=tr_pos,
        val_ids=val_ids,
        val_eval_pos=val_pos,
        val_targets=val_targets,
        task_id=0,
        task_name="grpo_zero_adv",
        pad_token_id=0,
        d_k=6,
        max_verbalizer=None,
        eps_k=0.02,
    )

    trainer.snapshot_stage_anchor(reset_optimizer=True)
    rl_prompts = torch.randint(3, 256, (3, 12), dtype=torch.long)
    rollout = trainer.sample_rollouts(rl_prompts, gen_len=4, group_size=4)

    tied_rewards = torch.full((3, 4), 0.5, dtype=torch.float32)
    loss_check, adv_check = compute_hf_grpo_surrogate_loss(
        trainer.probe_module, rollout, tied_rewards, cfg
    )
    assert float(adv_check.abs().max().item()) == 0.0
    assert float(loss_check.abs().item()) == 0.0

    rep = trainer.step_grpo(rollout, tied_rewards, [w0])
    assert torch.isfinite(rep.loss_task)
    assert float(rep.c_post[0].item()) <= cfg.jvp_trigger_tol + 1e-4
    for p in trainer.lora_params:
        assert torch.isfinite(p).all()