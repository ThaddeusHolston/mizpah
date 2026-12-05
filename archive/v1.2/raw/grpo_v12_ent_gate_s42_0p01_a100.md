# Continual SFT -> Reference-Free Ellipsoid-GRPO (Qwen/Qwen2.5-0.5B)

- **Provenance:** `gpu=NVIDIA A100-SXM4-80GB` | `git_sha=07dda8a4db8e189b5d7ac5a00e65ad1d7542861a` | `base_dtype=fp32` (`lora=fp32`), `tf32=True`
- **Pipeline:** SFT (`sst2` -> `ag_news`) -> GRPO (`boolq`, `beta_KL = 0`, `beta_ent = 0.01`, `projection_mode=newton_dykstra`, `arms=['Ellipsoid-GRPO']`)
- **Seeds:** [42] | **SFT Steps:** 30 (`lr=0.0003`) | **GRPO Steps:** 60 (`lr=0.0005`, `G=8`, `T=1.15`, `epochs=2`)
- **Scheduled Checkpoints:** [10, 20, 30, 40, 50, 60] | **BoolQ Eval Split:** `n=200`, majority-class baseline `50.0%`, eval `T=0.7`
- **Exact Reward & Threshold Arithmetic:** `R = Fraction(9*C + V, 10*N)`; targets `['0.55', '0.60']` and inclusive tolerance `0.03` parsed via exact decimal `Fraction(str)`
- **CE Decomposition:** `Prior CE Delta = Prior Verb NLL Delta + Prior Tail Comp Delta`, where `Tail Comp = softplus(z_tail - z_{V_k}) = -log p(V_k | x)`

## 1. Equal-Step Aggregate Summary (Step 60)

| Method | SST-2 Acc | AG News Acc | Avg Prior Forget | Prior CE Delta | Prior Verb NLL Delta | Prior Tail Comp Delta | BoolQ Eval Rwd | Eval Valid | Eval Correct | Eval Entropy (H / H0) | Memory / Task | Wall / Seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ellipsoid-GRPO** | 89.5 +/- 0.0% | 84.5 +/- 0.0% | +1.3 +/- 0.0% | -0.0874 +/- 0.0000 | -0.0924 +/- 0.0000 | +0.0050 +/- 0.0000 | **0.5500 +/- 0.0000** | 100.0% | 50.0% | 5.081 / 0.000 | 8.54 KB | 116.9 s |

## 3. Cumulative Training-Sampler & Projector Attribution Diagnostics

| Seed | Arm | Sampled Valid | Sampled Correct | Contrast Groups (`max>min`) | Outer Steps w/ Proj | Inner Proj Updates | Active Witness Bwds | Sync Proj Time | All Feas |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 42 | Ellipsoid-GRPO | 90.52% (1738/1920) | 43.96% (844/1920) | 20.42% (49/240) | 59/60 | 114/120 | 227 | 58.39 s | Y |

## 5. Per-Checkpoint BoolQ Predicted Yes/No Counts, Entropy & Retention Trajectory

| Seed | Arm | Step | Eval Rwd | Correct | Pred Yes / No / Inv | Confusion (TP/FP/TN/FN) | Eval H / H0 | CE Δ (Verb / Tail) |
|---:|---|---:|---:|---:|---|---|---|---|
| 42 | Pre-RL Baseline | 0 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 1.268 / 1.292 | +0.0000 (+0.0000 / +0.0000) |
| 42 | Ellipsoid-GRPO | 10 | 0.5495 | 50.0% | 199 / 0 / 1 | 100/99/0/0 | 1.212 / 0.009 | -0.0800 (-0.0829 / +0.0028) |
| 42 | Ellipsoid-GRPO | 20 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | 1.408 / 0.001 | -0.0787 (-0.0868 / +0.0082) |
| 42 | Ellipsoid-GRPO | 30 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | 2.732 / 0.000 | -0.0824 (-0.0871 / +0.0047) |
| 42 | Ellipsoid-GRPO | 40 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | 4.539 / 0.000 | -0.0941 (-0.0986 / +0.0046) |
| 42 | Ellipsoid-GRPO | 50 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | 5.126 / 0.002 | -0.0181 (-0.0251 / +0.0070) |
| 42 | Ellipsoid-GRPO | 60 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | 5.081 / 0.000 | -0.0874 (-0.0924 / +0.0050) |
