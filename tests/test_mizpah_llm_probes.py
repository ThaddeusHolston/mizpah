"""Deterministic CPU unit tests for mizpah_llm_probes.py (v1.1)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from mizpah_llm_probes import (
    MAX_TASK_BYTES,
    LLMTaskProbeWitness,
    MizpahNLLoRAConstraintManager,
    TinyCausalLoRATransformer,
    backward_transfer_ellipsoid_constraint,
    compress_logits,
    compute_lora_compressed_logits_jvp,
)


def test_byte_budget_strict_64kb_and_roundtrip() -> None:
    """Test 1: <= 65,536 B/task serialization for Llama-3.2/Qwen2.5 prompt shapes."""
    torch.manual_seed(0)
    d_k, seq_len, num_dec, vocab_m = 32, 128, 1, 32

    witness = LLMTaskProbeWitness(
        task_id=0,
        input_ids=torch.randint(0, 128_256, (d_k, seq_len), dtype=torch.int32),
        seq_lengths=torch.full((d_k,), seq_len, dtype=torch.int16),
        decision_positions=torch.full((d_k, num_dec), seq_len - 1, dtype=torch.int16),
        verbalizer_ids=torch.arange(100, 100 + vocab_m, dtype=torch.int32),
        anchor_logits=torch.randn(d_k, num_dec, vocab_m + 1, dtype=torch.float32),
        val_probe_grad=torch.randn(d_k, num_dec, vocab_m + 1, dtype=torch.float32),
        whitened_gram=torch.eye(d_k * num_dec, dtype=torch.float32),
        epsilon_k=0.05,
        beta_ce=0.5,
        float_storage_dtype=torch.float32,
    )

    breakdown = witness.byte_breakdown()
    payload = witness.to_bytes(enforce_cap=True, max_bytes=MAX_TASK_BYTES)
    assert len(payload) == breakdown["total_bytes"]
    assert len(payload) <= MAX_TASK_BYTES  # 29,221 bytes <= 65,536 bytes

    restored = LLMTaskProbeWitness.from_bytes(payload)
    assert restored.task_id == witness.task_id
    assert torch.equal(restored.input_ids, witness.input_ids)
    assert torch.equal(restored.seq_lengths, witness.seq_lengths)
    assert torch.equal(restored.decision_positions, witness.decision_positions)
    assert torch.equal(restored.verbalizer_ids, witness.verbalizer_ids)
    assert torch.equal(restored.anchor_logits, witness.anchor_logits)
    assert torch.equal(restored.val_probe_grad, witness.val_probe_grad)
    assert torch.equal(restored.whitened_gram, witness.whitened_gram)
    assert restored.epsilon_k == pytest.approx(witness.epsilon_k)

    # Confirm the auditor rejects an oversized witness (> 64 KB)
    oversized = LLMTaskProbeWitness(
        task_id=1,
        input_ids=torch.randint(0, 128_256, (64, 256), dtype=torch.int32),  # 64 KB alone
        seq_lengths=torch.full((64,), 256, dtype=torch.int16),
        decision_positions=torch.full((64, 1), 255, dtype=torch.int16),
        verbalizer_ids=torch.arange(16, dtype=torch.int32),
        anchor_logits=torch.zeros(64, 1, 17, dtype=torch.float32),
        val_probe_grad=torch.zeros(64, 1, 17, dtype=torch.float32),
        whitened_gram=torch.eye(64, dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="exceeding the strict 65536-byte cap"):
        oversized.to_bytes(enforce_cap=True)


def test_compressed_logit_cross_entropy_and_gradient_exactness() -> None:
    """Test 2: Exact equivalence of compressed (|V_k|+1) CE loss & full-vocab gradients."""
    torch.manual_seed(42)
    batch, vocab_size, vocab_m = 16, 32_768, 32

    verbalizer_ids = torch.randperm(vocab_size)[:vocab_m]
    local_targets = torch.randint(0, vocab_m, (batch,))
    global_targets = verbalizer_ids[local_targets]

    z_full = torch.randn(batch, vocab_size, dtype=torch.float64, requires_grad=True)
    loss_full = F.cross_entropy(z_full, global_targets)
    grad_full = torch.autograd.grad(loss_full, z_full)[0]

    z_comp_in = z_full.detach().clone().requires_grad_(True)
    comp_logits = compress_logits(z_comp_in, verbalizer_ids)
    loss_comp = F.cross_entropy(comp_logits, local_targets)
    grad_comp_full = torch.autograd.grad(loss_comp, z_comp_in)[0]

    # Exact loss, partition function, and full-vocabulary gradient identity
    assert torch.allclose(loss_comp, loss_full, atol=1e-12, rtol=1e-12)
    assert torch.allclose(grad_comp_full, grad_full, atol=1e-12, rtol=1e-12)
    assert torch.allclose(
        torch.logsumexp(comp_logits, dim=-1),
        torch.logsumexp(z_full.detach(), dim=-1),
        atol=1e-12,
    )

    # Confirm Theorem 1 smoothness ceiling ||grad_z CE||_2 <= sqrt(2) on compressed logits
    comp_detached = comp_logits.detach().requires_grad_(True)
    per_sample_losses = F.cross_entropy(comp_detached, local_targets, reduction="none")
    grad_z_comp = torch.autograd.grad(per_sample_losses.sum(), comp_detached)[0]
    row_norms = torch.linalg.norm(grad_z_comp, dim=-1)
    assert torch.all(row_norms <= (2.0 ** 0.5) + 1e-10)


def test_eager_jvp_matches_finite_differences_tiny_transformer() -> None:
    """Test 3: Eager torch.func.jvp matches central finite differences on a 2-layer LoRA Transformer."""
    torch.manual_seed(7)
    vocab_size, d_k, seq_len, num_dec, vocab_m = 128, 6, 16, 2, 12

    model = TinyCausalLoRATransformer(
        vocab_size=vocab_size, d_model=24, n_heads=4, n_layers=2, max_seq_len=32, lora_rank=4
    ).double()

    input_ids = torch.randint(0, vocab_size, (d_k, seq_len), dtype=torch.long)
    decision_positions = torch.tensor([[seq_len - 3, seq_len - 1]] * d_k, dtype=torch.long)
    verbalizer_ids = torch.arange(10, 10 + vocab_m, dtype=torch.long)

    lora_params = model.lora_named_parameters()
    tangents = {k: torch.randn_like(v) for k, v in lora_params.items()}

    primals_out, jvp_out = compute_lora_compressed_logits_jvp(
        model, input_ids, decision_positions, verbalizer_ids, tangents
    )
    assert not torch.isnan(jvp_out).any()

    # Central finite difference: (f(theta + h*v) - f(theta - h*v)) / (2h)
    eps_fd = 1e-6
    saved = {k: v.detach().clone() for k, v in lora_params.items()}

    with torch.no_grad():
        for k, p in lora_params.items():
            p.copy_(saved[k] + eps_fd * tangents[k])
        f_plus = compress_logits(model(input_ids, decision_positions), verbalizer_ids)

        for k, p in lora_params.items():
            p.copy_(saved[k] - eps_fd * tangents[k])
        f_minus = compress_logits(model(input_ids, decision_positions), verbalizer_ids)

        for k, p in lora_params.items():
            p.copy_(saved[k])

    fd_out = (f_plus - f_minus) / (2.0 * eps_fd)
    max_err = float((jvp_out - fd_out).abs().max().item())
    assert max_err < 1e-7, f"JVP vs FD max abs error too large: {max_err}"

    # Verify O(1)-VRAM AL manager & ellipsoid interior condition at anchor
    anchor_comp = primals_out.detach().float()
    witness = LLMTaskProbeWitness(
        task_id=0,
        input_ids=input_ids.to(torch.int32),
        seq_lengths=torch.full((d_k,), seq_len, dtype=torch.int16),
        decision_positions=decision_positions.to(torch.int16),
        verbalizer_ids=verbalizer_ids.to(torch.int32),
        anchor_logits=anchor_comp,
        val_probe_grad=torch.randn_like(anchor_comp) * 0.1,
        whitened_gram=torch.eye(d_k * num_dec, dtype=torch.float32),
        epsilon_k=0.05,
    )
    c_anchor = backward_transfer_ellipsoid_constraint(witness, primals_out.detach())
    assert float(c_anchor.item()) < 0.0

    manager = MizpahNLLoRAConstraintManager(rho=5.0)
    nbytes = manager.register_witness(witness)
    assert nbytes <= MAX_TASK_BYTES
    grads, violations = manager.step_constraints_o1_vram(
        model, list(model.lora_named_parameters().values())
    )
    assert len(grads) == len(lora_params)
    assert violations[0] < 0.0