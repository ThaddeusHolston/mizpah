# Continual SFT -> Reference-Free Ellipsoid-GRPO (Qwen/Qwen2.5-0.5B)

- **Pipeline:** SFT (`sst2` -> `ag_news`) -> GRPO (`boolq`, `beta_KL = 0`; SFT & RL both use `projection_mode=newton_dykstra`)
- **Precision:** `base_dtype=fp32` (`lora=fp32`), `tf32=True`
- **Seeds:** [42, 43, 44] | **SFT Steps:** 30 (`lr=0.0003`) | **GRPO Steps:** 60 (`lr=0.0005`, `G=8`, `T=1.15`, `epochs=2`)
- **Scheduled Checkpoints:** [10, 20, 30, 40, 50, 60] | **BoolQ Eval Split:** `n=200`, majority-class baseline `50.0%`, eval `T=0.7`
- **Exact Reward & Threshold Arithmetic:** `R = Fraction(9*C + V, 10*N)`; targets `['0.55', '0.60']` and inclusive tolerance `0.03` parsed via exact decimal `Fraction(str)`
- **Wall Time / Seed:** Unconstrained `57.0 s` vs. Ellipsoid `103.5 s` (`1.82×`, of which synchronized projector time = `45.4 s`)
- **CE Decomposition:** `Prior CE Delta = Prior Verb NLL Delta + Prior Tail Comp Delta`, where `Tail Comp = softplus(z_tail - z_{V_k}) = -log p(V_k | x)`

## 1. Equal-Step Aggregate Summary (Step 60)

| Method | SST-2 Acc | AG News Acc | Avg Prior Forget | Prior CE Delta | Prior Verb NLL Delta | Prior Tail Comp Delta | BoolQ Eval Rwd | Eval Valid | Eval Correct | Memory / Task | Wall / Seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unconstrained-GRPO** | 50.8 +/- 1.4% | 31.0 +/- 10.8% | +44.2 +/- 6.2% | +17.2705 +/- 4.3748 | +2.0027 +/- 0.6990 | +15.2677 +/- 3.8414 | **0.5500 +/- 0.0000** | 100.0% | 50.0% | 0 B | 57.0 s |
| **Ellipsoid-GRPO** | 89.5 +/- 0.9% | 84.3 +/- 4.4% | -1.8 +/- 2.8% | -0.0759 +/- 0.0842 | -0.0905 +/- 0.0757 | +0.0146 +/- 0.0153 | **0.5557 +/- 0.0098** | 99.7% | 50.7% | 8.12 KB | 103.5 s |

## 2. Primary Equal-Step Paired Comparison (Step 60, Ellipsoid minus Unconstrained)

| Seed | Unc BoolQ Rwd | Ell BoolQ Rwd | Unc CE Δ | Ell CE Δ | Paired CE Δ (E−U) | Paired Verb Δ (E−U) | Paired Tail Δ (E−U) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.5500 | 0.5500 | +17.0492 | -0.0695 | **-17.1187** | -2.5329 | -14.5858 |
| 43 | 0.5500 | 0.5500 | +21.7518 | -0.1631 | **-21.9148** | -2.5219 | -19.3929 |
| 44 | 0.5500 | 0.5670 | +13.0105 | +0.0050 | **-13.0055** | -1.2248 | -11.7807 |
| **Mean** | 0.5500 | 0.5557 | +17.2705 | -0.0759 | **-17.3463** | **-2.0932** | **-15.2531** |

## 3. Cumulative Training-Sampler & Projector Attribution Diagnostics

| Seed | Arm | Sampled Valid | Sampled Correct | Contrast Groups (`max>min`) | Outer Steps w/ Proj | Inner Proj Updates | Active Witness Bwds | Sync Proj Time | All Feas |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 42 | Unconstrained-GRPO | 79.17% (1520/1920) | 42.03% (807/1920) | 14.58% (35/240) | 0/60 | 0/120 | 0 | 0.00 s | Y |
| 42 | Ellipsoid-GRPO | 79.32% (1523/1920) | 39.32% (755/1920) | 12.08% (29/240) | 31/60 | 54/120 | 113 | 39.90 s | Y |
| 43 | Unconstrained-GRPO | 87.03% (1671/1920) | 41.88% (804/1920) | 5.83% (14/240) | 0/60 | 0/120 | 0 | 0.00 s | Y |
| 43 | Ellipsoid-GRPO | 87.03% (1671/1920) | 41.77% (802/1920) | 5.42% (13/240) | 40/60 | 64/120 | 129 | 41.67 s | Y |
| 44 | Unconstrained-GRPO | 95.31% (1830/1920) | 51.15% (982/1920) | 11.67% (28/240) | 0/60 | 0/120 | 0 | 0.00 s | Y |
| 44 | Ellipsoid-GRPO | 95.31% (1830/1920) | 59.01% (1133/1920) | 25.00% (60/240) | 56/60 | 105/120 | 194 | 54.65 s | Y |

## 4. First-Crossing Reward-Target Analyses (Exact Rational Comparison)

### Target Eval Reward >= 0.55 (Exact `11/20`, Match Tolerance <= `0.03` / `3/100`)
- **Dual-crossing pairs:** 3/3 (seeds: [42, 43, 44])
- **Reward-matched pairs:** 2/3 (seeds: [43, 44])

| Seed | Step-0 Rwd | Status | Unc Step / Rwd | Ell Step / Rwd | Exact Gap | Unc CE (Verb / Tail) | Ell CE (Verb / Tail) | CE Diff (E−U) |
|---:|---:|---|---|---|---:|---|---|---:|
| 42 | 0.0000 | dual_crossing_outside_tol | step 20 (0.5950) | step 20 (0.7435) | 0.1485 (297/2000) | +1.3667 (+0.0647 / +1.3020) | +0.0206 (-0.0063 / +0.0268) | -1.3461 |
| 43 | 0.0000 | reward_matched | step 10 (0.5500) | step 10 (0.5500) | 0.0000 (0/1) | +0.1729 (+0.1595 / +0.0134) | -0.0924 (-0.0909 / -0.0015) | -0.2653 |
| 44 | 0.0325 | reward_matched | step 10 (0.5860) | step 10 (0.6040) | 0.0180 (9/500) | +0.6207 (+0.1267 / +0.4940) | +0.0188 (-0.0247 / +0.0436) | -0.6019 |

Matched-pair mean (2/3, seeds [43, 44]): **CE Diff = -0.4336** (Verb NLL Diff = -0.2009, Tail Comp Diff = -0.2327, Mean Abs Reward Gap = 0.0090).

### Target Eval Reward >= 0.60 (Exact `3/5`, Match Tolerance <= `0.03` / `3/100`)
- **Dual-crossing pairs:** 0/3 (seeds: [])
- **Reward-matched pairs:** 0/3 (seeds: [])

| Seed | Step-0 Rwd | Status | Unc Step / Rwd | Ell Step / Rwd | Exact Gap | Unc CE (Verb / Tail) | Ell CE (Verb / Tail) | CE Diff (E−U) |
|---:|---:|---|---|---|---:|---|---|---:|
| 42 | 0.0000 | ellipsoid_only | unreached | step 20 (0.7435) | — | — | +0.0206 (-0.0063 / +0.0268) | — |
| 43 | 0.0000 | neither_reached | unreached | unreached | — | — | — | — |
| 44 | 0.0325 | ellipsoid_only | unreached | step 10 (0.6040) | — | — | +0.0188 (-0.0247 / +0.0436) | — |

Matched-pair summary (0/3): unavailable (no seed pair satisfied dual crossing within <= 0.03).

## 5. Per-Checkpoint BoolQ Predicted Yes/No Counts & Retention Trajectory

| Seed | Arm | Step | Eval Rwd | Correct | Pred Yes / No / Inv | Confusion (TP/FP/TN/FN) | CE Δ (Verb / Tail) |
|---:|---|---:|---:|---:|---|---|---|
| 42 | Pre-RL Baseline | 0 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | +0.0000 (+0.0000 / +0.0000) |
| 42 | Unconstrained-GRPO | 10 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | +0.0000 (+0.0000 / +0.0000) |
| 42 | Unconstrained-GRPO | 20 | 0.5950 | 55.0% | 184 / 16 / 0 | 97/87/13/3 | +1.3667 (+0.0647 / +1.3020) |
| 42 | Unconstrained-GRPO | 30 | 0.5500 | 50.0% | 0 / 200 / 0 | 0/0/100/100 | +12.3727 (+2.8213 / +9.5513) |
| 42 | Unconstrained-GRPO | 40 | 0.5500 | 50.0% | 0 / 200 / 0 | 0/0/100/100 | +16.8691 (+2.6113 / +14.2578) |
| 42 | Unconstrained-GRPO | 50 | 0.5500 | 50.0% | 0 / 200 / 0 | 0/0/100/100 | +17.0331 (+2.4801 / +14.5530) |
| 42 | Unconstrained-GRPO | 60 | 0.5500 | 50.0% | 0 / 200 / 0 | 0/0/100/100 | +17.0492 (+2.4621 / +14.5871) |
| 42 | Ellipsoid-GRPO | 10 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | +0.0000 (+0.0000 / +0.0000) |
| 42 | Ellipsoid-GRPO | 20 | 0.7435 | 71.5% | 109 / 91 / 0 | 76/33/67/24 | +0.0206 (-0.0063 / +0.0268) |
| 42 | Ellipsoid-GRPO | 30 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | -0.0733 (-0.0754 / +0.0021) |
| 42 | Ellipsoid-GRPO | 40 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | -0.0707 (-0.0723 / +0.0017) |
| 42 | Ellipsoid-GRPO | 50 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | -0.0699 (-0.0712 / +0.0013) |
| 42 | Ellipsoid-GRPO | 60 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | -0.0695 (-0.0708 / +0.0014) |
| 43 | Pre-RL Baseline | 0 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | +0.0000 (+0.0000 / +0.0000) |
| 43 | Unconstrained-GRPO | 10 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | +0.1729 (+0.1595 / +0.0134) |
| 43 | Unconstrained-GRPO | 20 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | +13.6679 (+1.5425 / +12.1253) |
| 43 | Unconstrained-GRPO | 30 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | +20.2456 (+2.4503 / +17.7953) |
| 43 | Unconstrained-GRPO | 40 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | +21.5918 (+2.3719 / +19.2199) |
| 43 | Unconstrained-GRPO | 50 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | +21.7345 (+2.3514 / +19.3831) |
| 43 | Unconstrained-GRPO | 60 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | +21.7518 (+2.3478 / +19.4040) |
| 43 | Ellipsoid-GRPO | 10 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | -0.0924 (-0.0909 / -0.0015) |
| 43 | Ellipsoid-GRPO | 20 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | -0.1991 (-0.2096 / +0.0106) |
| 43 | Ellipsoid-GRPO | 30 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | -0.1888 (-0.2008 / +0.0120) |
| 43 | Ellipsoid-GRPO | 40 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | -0.1861 (-0.1978 / +0.0117) |
| 43 | Ellipsoid-GRPO | 50 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | -0.1691 (-0.1799 / +0.0108) |
| 43 | Ellipsoid-GRPO | 60 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | -0.1631 (-0.1741 / +0.0110) |
| 44 | Pre-RL Baseline | 0 | 0.0325 | 3.0% | 10 / 1 / 189 | 6/4/0/1 | +0.0000 (+0.0000 / +0.0000) |
| 44 | Unconstrained-GRPO | 10 | 0.5860 | 54.0% | 8 / 192 / 0 | 8/0/100/92 | +0.6207 (+0.1267 / +0.4940) |
| 44 | Unconstrained-GRPO | 20 | 0.5500 | 50.0% | 0 / 200 / 0 | 0/0/100/100 | +2.3915 (+0.3594 / +2.0321) |
| 44 | Unconstrained-GRPO | 30 | 0.5500 | 50.0% | 0 / 200 / 0 | 0/0/100/100 | +4.1800 (+0.9131 / +3.2668) |
| 44 | Unconstrained-GRPO | 40 | 0.5500 | 50.0% | 0 / 200 / 0 | 0/0/100/100 | +4.5856 (+1.0517 / +3.5339) |
| 44 | Unconstrained-GRPO | 50 | 0.5500 | 50.0% | 0 / 200 / 0 | 0/0/100/100 | +6.4627 (+1.5666 / +4.8961) |
| 44 | Unconstrained-GRPO | 60 | 0.5500 | 50.0% | 0 / 200 / 0 | 0/0/100/100 | +13.0105 (+1.1983 / +11.8121) |
| 44 | Ellipsoid-GRPO | 10 | 0.6040 | 56.0% | 26 / 174 / 0 | 19/7/93/81 | +0.0188 (-0.0247 / +0.0436) |
| 44 | Ellipsoid-GRPO | 20 | 0.6130 | 57.0% | 148 / 52 / 0 | 81/67/33/19 | -0.0562 (-0.0430 / -0.0132) |
| 44 | Ellipsoid-GRPO | 30 | 0.5545 | 50.5% | 199 / 1 / 0 | 100/99/1/0 | -0.0371 (-0.0354 / -0.0017) |
| 44 | Ellipsoid-GRPO | 40 | 0.5500 | 50.0% | 198 / 2 / 0 | 99/99/1/1 | -0.0412 (-0.0563 / +0.0151) |
| 44 | Ellipsoid-GRPO | 50 | 0.6805 | 64.5% | 81 / 119 / 0 | 55/26/74/45 | -0.0003 (-0.0395 / +0.0392) |
| 44 | Ellipsoid-GRPO | 60 | 0.5670 | 52.0% | 4 / 194 / 2 | 4/0/100/94 | +0.0050 (-0.0264 / +0.0314) |
