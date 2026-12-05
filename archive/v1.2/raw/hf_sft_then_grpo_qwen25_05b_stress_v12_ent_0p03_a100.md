# Continual SFT -> Reference-Free Ellipsoid-GRPO (Qwen/Qwen2.5-0.5B)

- **Provenance:** `gpu=NVIDIA A100-SXM4-80GB` | `git_sha=07dda8a4db8e189b5d7ac5a00e65ad1d7542861a` | `base_dtype=fp32` (`lora=fp32`), `tf32=True`
- **Pipeline:** SFT (`sst2` -> `ag_news`) -> GRPO (`boolq`, `beta_KL = 0`, `beta_ent = 0.03`, `projection_mode=newton_dykstra`, `arms=['Unconstrained-GRPO', 'Ellipsoid-GRPO']`)
- **Seeds:** [42, 43, 44] | **SFT Steps:** 30 (`lr=0.0003`) | **GRPO Steps:** 60 (`lr=0.0005`, `G=8`, `T=1.15`, `epochs=2`)
- **Scheduled Checkpoints:** [10, 20, 30, 40, 50, 60] | **BoolQ Eval Split:** `n=200`, majority-class baseline `50.0%`, eval `T=0.7`
- **Exact Reward & Threshold Arithmetic:** `R = Fraction(9*C + V, 10*N)`; targets `['0.55', '0.60']` and inclusive tolerance `0.03` parsed via exact decimal `Fraction(str)`
- **Wall Time / Seed:** Unconstrained `57.3 s` vs. Ellipsoid `113.5 s` (`1.98×`, of which synchronized projector+check time = `55.0 s`)
- **CE Decomposition:** `Prior CE Delta = Prior Verb NLL Delta + Prior Tail Comp Delta`, where `Tail Comp = softplus(z_tail - z_{V_k}) = -log p(V_k | x)`

## 1. Equal-Step Aggregate Summary (Step 60)

| Method | SST-2 Acc | AG News Acc | Avg Prior Forget | Prior CE Delta | Prior Verb NLL Delta | Prior Tail Comp Delta | BoolQ Eval Rwd | Eval Valid | Eval Correct | Eval Entropy (H / H0) | Memory / Task | Wall / Seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unconstrained-GRPO** | 61.8 +/- 13.8% | 25.2 +/- 0.3% | +41.7 +/- 5.2% | +11.4524 +/- 0.5206 | +0.8856 +/- 0.4458 | +10.5668 +/- 0.4798 | **0.3680 +/- 0.3187** | 66.5% | 33.5% | 7.983 / 4.323 | 0 B | 57.3 s |
| **Ellipsoid-GRPO** | 83.3 +/- 7.7% | 82.2 +/- 3.2% | +2.4 +/- 1.4% | +0.0116 +/- 0.0357 | -0.0074 +/- 0.0313 | +0.0190 +/- 0.0087 | **0.3982 +/- 0.3480** | 66.7% | 36.8% | 7.773 / 4.274 | 8.12 KB | 113.5 s |

## 2. Primary Equal-Step Paired Comparison (Step 60, Ellipsoid minus Unconstrained)

| Seed | Unc BoolQ Rwd | Ell BoolQ Rwd | Unc CE Δ | Ell CE Δ | Paired CE Δ (E−U) | Paired Verb Δ (E−U) | Paired Tail Δ (E−U) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.5500 | 0.5500 | +11.9586 | -0.0181 | **-11.9767** | -0.8988 | -11.0780 |
| 43 | 0.0000 | 0.0000 | +10.9185 | +0.0017 | **-10.9168** | -0.4708 | -10.4459 |
| 44 | 0.5540 | 0.6445 | +11.4801 | +0.0512 | **-11.4289** | -1.3096 | -10.1192 |
| **Mean** | 0.3680 | 0.3982 | +11.4524 | +0.0116 | **-11.4408** | **-0.8931** | **-10.5477** |

## 3. Cumulative Training-Sampler & Projector Attribution Diagnostics

| Seed | Arm | Sampled Valid | Sampled Correct | Contrast Groups (`max>min`) | Outer Steps w/ Proj | Inner Proj Updates | Active Witness Bwds | Sync Proj Time | All Feas |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 42 | Unconstrained-GRPO | 77.29% (1484/1920) | 37.81% (726/1920) | 35.42% (85/240) | 0/60 | 0/120 | 0 | 0.00 s | Y |
| 42 | Ellipsoid-GRPO | 82.55% (1585/1920) | 42.14% (809/1920) | 44.17% (106/240) | 60/60 | 119/120 | 225 | 59.91 s | Y |
| 43 | Unconstrained-GRPO | 0.00% (0/1920) | 0.00% (0/1920) | 0.00% (0/240) | 0/60 | 0/120 | 0 | 0.00 s | Y |
| 43 | Ellipsoid-GRPO | 0.05% (1/1920) | 0.00% (0/1920) | 0.42% (1/240) | 52/60 | 80/120 | 164 | 49.75 s | Y |
| 44 | Unconstrained-GRPO | 89.22% (1713/1920) | 51.82% (995/1920) | 46.25% (111/240) | 0/60 | 0/120 | 0 | 0.00 s | Y |
| 44 | Ellipsoid-GRPO | 86.77% (1666/1920) | 51.61% (991/1920) | 62.50% (150/240) | 57/60 | 103/120 | 197 | 55.36 s | Y |

## 4. First-Crossing Reward-Target Analyses (Exact Rational Comparison)

### Target Eval Reward >= 0.55 (Exact `11/20`, Match Tolerance <= `0.03` / `3/100`)
- **Dual-crossing pairs:** 2/3 (seeds: [42, 44])
- **Reward-matched pairs:** 1/3 (seeds: [44])

| Seed | Step-0 Rwd | Status | Unc Step / Rwd | Ell Step / Rwd | Exact Gap | Unc CE (Verb / Tail) | Ell CE (Verb / Tail) | CE Diff (E−U) |
|---:|---:|---|---|---|---:|---|---|---:|
| 42 | 0.0000 | dual_crossing_outside_tol | step 20 (0.5500) | step 10 (0.5850) | 0.0350 (7/200) | +2.3561 (+1.1689 / +1.1873) | -0.0761 (-0.0926 / +0.0165) | -2.4323 |
| 43 | 0.0000 | neither_reached | unreached | unreached | — | — | — | — |
| 44 | 0.0325 | reward_matched | step 10 (0.5725) | step 10 (0.5500) | 0.0225 (9/400) | +1.0275 (+0.0334 / +0.9941) | -0.0186 (-0.0382 / +0.0195) | -1.0461 |

Matched-pair mean (1/3, seeds [44]): **CE Diff = -1.0461** (Verb NLL Diff = -0.0715, Tail Comp Diff = -0.9746, Mean Abs Reward Gap = 0.0225).

### Target Eval Reward >= 0.60 (Exact `3/5`, Match Tolerance <= `0.03` / `3/100`)
- **Dual-crossing pairs:** 1/3 (seeds: [44])
- **Reward-matched pairs:** 1/3 (seeds: [44])

| Seed | Step-0 Rwd | Status | Unc Step / Rwd | Ell Step / Rwd | Exact Gap | Unc CE (Verb / Tail) | Ell CE (Verb / Tail) | CE Diff (E−U) |
|---:|---:|---|---|---|---:|---|---|---:|
| 42 | 0.0000 | ellipsoid_only | unreached | step 20 (0.6665) | — | — | -0.0326 (-0.0375 / +0.0049) | — |
| 43 | 0.0000 | neither_reached | unreached | unreached | — | — | — | — |
| 44 | 0.0325 | reward_matched | step 20 (0.6210) | step 50 (0.6445) | 0.0235 (47/2000) | +2.4489 (+0.2802 / +2.1688) | +0.0619 (-0.0038 / +0.0657) | -2.3871 |

Matched-pair mean (1/3, seeds [44]): **CE Diff = -2.3871** (Verb NLL Diff = -0.2840, Tail Comp Diff = -2.1031, Mean Abs Reward Gap = 0.0235).

## 5. Per-Checkpoint BoolQ Predicted Yes/No Counts, Entropy & Retention Trajectory

| Seed | Arm | Step | Eval Rwd | Correct | Pred Yes / No / Inv | Confusion (TP/FP/TN/FN) | Eval H / H0 | CE Δ (Verb / Tail) |
|---:|---|---:|---:|---:|---|---|---|---|
| 42 | Pre-RL Baseline | 0 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 1.268 / 1.292 | +0.0000 (+0.0000 / +0.0000) |
| 42 | Unconstrained-GRPO | 10 | 0.5315 | 48.5% | 190 / 0 / 10 | 97/93/0/0 | 1.147 / 0.529 | +2.2359 (+0.9507 / +1.2852) |
| 42 | Unconstrained-GRPO | 20 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | 3.200 / 0.197 | +2.3561 (+1.1689 / +1.1873) |
| 42 | Unconstrained-GRPO | 30 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | 4.084 / 0.002 | +8.1848 (+1.4283 / +6.7565) |
| 42 | Unconstrained-GRPO | 40 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | 4.662 / 0.052 | +11.1925 (+1.1274 / +10.0651) |
| 42 | Unconstrained-GRPO | 50 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | 5.964 / 0.598 | +14.3277 (+1.3488 / +12.9789) |
| 42 | Unconstrained-GRPO | 60 | 0.5500 | 50.0% | 200 / 0 / 0 | 100/100/0/0 | 6.305 / 0.690 | +11.9586 (+0.8715 / +11.0871) |
| 42 | Ellipsoid-GRPO | 10 | 0.5850 | 54.0% | 86 / 112 / 2 | 48/38/60/52 | 1.481 / 0.763 | -0.0761 (-0.0926 / +0.0165) |
| 42 | Ellipsoid-GRPO | 20 | 0.6665 | 63.0% | 149 / 50 / 1 | 88/61/38/12 | 1.860 / 0.293 | -0.0326 (-0.0375 / +0.0049) |
| 42 | Ellipsoid-GRPO | 30 | 0.5500 | 50.0% | 0 / 200 / 0 | 0/0/100/100 | 3.104 / 0.003 | -0.1160 (-0.1199 / +0.0039) |
| 42 | Ellipsoid-GRPO | 40 | 0.5500 | 50.0% | 0 / 200 / 0 | 0/0/100/100 | 4.236 / 0.037 | -0.0669 (-0.0715 / +0.0046) |
| 42 | Ellipsoid-GRPO | 50 | 0.5495 | 50.0% | 0 / 199 / 1 | 0/0/100/99 | 5.844 / 0.604 | -0.0489 (-0.0561 / +0.0071) |
| 42 | Ellipsoid-GRPO | 60 | 0.5500 | 50.0% | 0 / 200 / 0 | 0/0/100/100 | 6.144 / 0.727 | -0.0181 (-0.0272 / +0.0091) |
| 43 | Pre-RL Baseline | 0 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 1.215 / 1.535 | +0.0000 (+0.0000 / +0.0000) |
| 43 | Unconstrained-GRPO | 10 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 10.930 / 11.034 | +7.9651 (+0.4197 / +7.5454) |
| 43 | Unconstrained-GRPO | 20 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 11.582 / 11.581 | +10.3676 (+0.4652 / +9.9024) |
| 43 | Unconstrained-GRPO | 30 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 11.749 / 11.754 | +10.9566 (+0.4541 / +10.5025) |
| 43 | Unconstrained-GRPO | 40 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 11.833 / 11.835 | +10.9793 (+0.4440 / +10.5352) |
| 43 | Unconstrained-GRPO | 50 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 11.870 / 11.873 | +10.8301 (+0.4467 / +10.3834) |
| 43 | Unconstrained-GRPO | 60 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 11.888 / 11.892 | +10.9185 (+0.4471 / +10.4714) |
| 43 | Ellipsoid-GRPO | 10 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 10.202 / 10.346 | -0.0211 (-0.0357 / +0.0146) |
| 43 | Ellipsoid-GRPO | 20 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 11.517 / 11.545 | +0.0616 (+0.0306 / +0.0310) |
| 43 | Ellipsoid-GRPO | 30 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 11.717 / 11.734 | +0.0644 (+0.0320 / +0.0324) |
| 43 | Ellipsoid-GRPO | 40 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 11.824 / 11.833 | -0.0275 (-0.0513 / +0.0238) |
| 43 | Ellipsoid-GRPO | 50 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 11.861 / 11.871 | -0.0159 (-0.0395 / +0.0236) |
| 43 | Ellipsoid-GRPO | 60 | 0.0000 | 0.0% | 0 / 0 / 200 | 0/0/0/0 | 11.879 / 11.885 | +0.0017 (-0.0237 / +0.0255) |
| 44 | Pre-RL Baseline | 0 | 0.0325 | 3.0% | 10 / 1 / 189 | 6/4/0/1 | 1.340 / 1.329 | +0.0000 (+0.0000 / +0.0000) |
| 44 | Unconstrained-GRPO | 10 | 0.5725 | 52.5% | 19 / 181 / 0 | 12/7/93/88 | 1.154 / 0.289 | +1.0275 (+0.0334 / +0.9941) |
| 44 | Unconstrained-GRPO | 20 | 0.6210 | 58.0% | 74 / 124 / 2 | 46/28/70/54 | 2.562 / 0.150 | +2.4489 (+0.2802 / +2.1688) |
| 44 | Unconstrained-GRPO | 30 | 0.5545 | 50.5% | 195 / 5 / 0 | 98/97/3/2 | 4.419 / 0.010 | +12.1448 (+1.0111 / +11.1337) |
| 44 | Unconstrained-GRPO | 40 | 0.5545 | 50.5% | 197 / 3 / 0 | 99/98/2/1 | 4.631 / 0.012 | +10.1349 (+0.6711 / +9.4638) |
| 44 | Unconstrained-GRPO | 50 | 0.5540 | 50.5% | 21 / 178 / 1 | 11/10/90/88 | 5.472 / 0.776 | +8.7629 (+0.6377 / +8.1253) |
| 44 | Unconstrained-GRPO | 60 | 0.5540 | 50.5% | 198 / 1 / 1 | 100/98/1/0 | 5.755 / 0.388 | +11.4801 (+1.3383 / +10.1418) |
| 44 | Ellipsoid-GRPO | 10 | 0.5500 | 50.0% | 2 / 198 / 0 | 1/1/99/99 | 1.012 / 0.106 | -0.0186 (-0.0382 / +0.0195) |
| 44 | Ellipsoid-GRPO | 20 | 0.5495 | 50.0% | 0 / 199 / 1 | 0/0/100/99 | 1.932 / 0.261 | -0.0128 (-0.0227 / +0.0098) |
| 44 | Ellipsoid-GRPO | 30 | 0.5675 | 52.0% | 4 / 195 / 1 | 4/0/100/95 | 3.919 / 0.476 | +0.0285 (+0.0097 / +0.0188) |
| 44 | Ellipsoid-GRPO | 40 | 0.5850 | 54.0% | 22 / 176 / 2 | 16/6/92/84 | 5.188 / 0.411 | +0.0244 (-0.0201 / +0.0445) |
| 44 | Ellipsoid-GRPO | 50 | 0.6445 | 60.5% | 37 / 163 / 0 | 29/8/92/71 | 4.918 / 1.040 | +0.0619 (-0.0038 / +0.0657) |
| 44 | Ellipsoid-GRPO | 60 | 0.6445 | 60.5% | 93 / 107 / 0 | 57/36/64/43 | 5.295 / 0.210 | +0.0512 (+0.0286 / +0.0226) |
