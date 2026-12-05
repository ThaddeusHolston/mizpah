"""
tests/test_mizpah_hf_peft.py — CPU/GPU Invariant Suite for mizpah_hf_peft.py.

Verifies:
1. True pre-lm_head hidden-state slicing matches full PeftModel forward logits at eval_pos.
2. _deterministic_probe_mode disables lora_dropout for repeatable c_k(theta) and restores
   training state even if an exception is raised.
3. Wire-format serialization (MZP3) stays strictly <= 65,536 B/task and round-trips losslessly.
4. Scoped SDPBackend.MATH vmap(jvp) matches central finite differences on a HuggingFace
   LlamaForCausalLM + PeftModel.
"""

from __future__ import annotations

import pytest
import torch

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
    _make_attention_mask,
    build_active_tangent_basis,
    calibrate_hf_peft_witness,
    compress_open_vocab_logits,
    flatten_tensor_list,
    resolve_hf_backbone_and_head,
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

    # Inside _deterministic_probe_mode, repeated evaluations must be bit-identical
    with torch.no_grad(), _deterministic_probe_mode(model):
        assert all(not m.training for m in dropout_mods)
        c1, q1 = trainer.evaluate_witness(w)
        c2, q2 = trainer.evaluate_witness(w)

    assert float((c1 - c2).abs().item()) == 0.0
    assert float((q1 - q2).abs().item()) == 0.0
    assert all(m.training for m in dropout_mods)

    # Exception safety: training mode must still be restored if an error occurs inside the block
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

    # Central finite differences along each orthonormal basis column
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

    # Restore original parameters
    with torch.no_grad():
        for p, orig in zip(trainer.lora_params, primals_tuple):
            p.copy_(orig)

    A_fd = torch.stack(fd_cols, dim=1)
    max_abs_err = float((A_jvp - A_fd).abs().max().item())
    cos_sim = float(
        torch.nn.functional.cosine_similarity(
            A_jvp.reshape(1, -1), A_fd.reshape(1, -1)
        ).item()
    )
    assert max_abs_err < 1e-3, f"JVP vs FD max abs error too large: {max_abs_err:.3e}"
    assert cos_sim > 0.99999, f"JVP vs FD cosine similarity too low: {cos_sim:.6f}"