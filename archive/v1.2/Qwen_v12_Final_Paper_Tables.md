# Qwen2.5-0.5B v1.2 paper tables

All GRPO arms use zero reference-model KL. Equal-step endpoints follow 60 BoolQ rollout steps after SST-2 and AG News SFT. Means have equal seed weight across 42, 43 and 44. The 0.01 selection gate is excluded. Forgetting is in percentage points, losses and entropies in nats.

## 1. Continual GRPO, equal-step endpoints

| β entropy | Arm | SST-2 / AG News acc % | Prior forget pp | CE Δ | Within Δ | Tail Δ | BoolQ sampled correct % | BoolQ reward | KiB/task | Wall s/seed |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Unconstrained-GRPO | 50.83 / 31.00 | +44.25 | +17.2705 | +2.0027 | +15.2677 | 50.00 | 0.5500 | 0.00 | 56.98 |
| 0 | Ellipsoid-GRPO | 89.50 / 84.33 | -1.75 | -0.0759 | -0.0905 | +0.0146 | 50.67 | 0.5557 | 8.12 | 103.45 |
| 0.03 | Unconstrained-GRPO | 61.83 / 25.17 | +41.67 | +11.4524 | +0.8856 | +10.5668 | 33.50 | 0.3680 | 0.00 | 57.26 |
| 0.03 | Ellipsoid-GRPO | 83.33 / 82.17 | +2.42 | +0.0116 | -0.0074 | +0.0190 | 36.83 | 0.3982 | 8.12 | 113.48 |

Memory is the mean of each seed’s maximum serialized task payload. The constrained wall-time ratios against the same-session control are 1.82× without entropy and 1.98× with entropy. Synchronized projector and check times per constrained seed are 45.41 and 55.01 seconds, respectively.

## 2. Paired differences at step 60, Ellipsoid minus Unconstrained

| Series | Seed | CE Δ | Within Δ | Tail Δ | Forgetting pp | Reward |
|---|---|---|---|---|---|---|
| zero | 42 | -17.1187 | -2.5329 | -14.5858 | -50.00 | +0.0000 |
| zero | 43 | -21.9148 | -2.5219 | -19.3929 | -47.50 | +0.0000 |
| zero | 44 | -13.0055 | -1.2248 | -11.7807 | -40.50 | +0.0170 |
| zero | Mean | -17.3463 | -2.0932 | -15.2531 | -46.00 | +0.0057 |
| locked | 42 | -11.9767 | -0.8988 | -11.0780 | -43.75 | +0.0000 |
| locked | 43 | -10.9168 | -0.4708 | -10.4459 | -39.50 | +0.0000 |
| locked | 44 | -11.4289 | -1.3096 | -10.1192 | -34.50 | +0.0905 |
| locked | Mean | -11.4408 | -0.8931 | -10.5477 | -39.25 | +0.0302 |

Zero denotes β=0 and locked denotes β=0.03. Three seeds describe observed variation. The paired retention difference is favorable on all three in both columns. At 0.03 the signed mean reward difference is +0.0302, contributed by seed 44; seeds 42 and 43 tie.

## 3. Matched reward at the first scheduled crossing

| Series | Target | Seed | U step / reward | E step / reward | Exact gap | E−U CE / within / tail | Matched |
|---|---|---|---|---|---|---|---|
| locked | 0.55 | 42 | 20 / 0.5500 | 10 / 0.5850 | 7/200 | -2.4323 / -1.2615 / -1.1707 | no |
| locked | 0.55 | 43 | — | — | — | — | no |
| locked | 0.55 | 44 | 10 / 0.5725 | 10 / 0.5500 | 9/400 | -1.0461 / -0.0715 / -0.9746 | yes |
| locked | 0.60 | 42 | — | 20 / 0.6665 | — | — | no |
| locked | 0.60 | 43 | — | — | — | — | no |
| locked | 0.60 | 44 | 20 / 0.6210 | 50 / 0.6445 | 47/2000 | -2.3871 / -0.2840 / -2.1031 | yes |
| zero | 0.55 | 42 | 20 / 0.5950 | 20 / 0.7435 | 297/2000 | -1.3461 / -0.0709 / -1.2752 | no |
| zero | 0.55 | 43 | 10 / 0.5500 | 10 / 0.5500 | 0 | -0.2653 / -0.2505 / -0.0149 | yes |
| zero | 0.55 | 44 | 10 / 0.5860 | 10 / 0.6040 | 9/500 | -0.6019 / -0.1514 / -0.4505 | yes |
| zero | 0.60 | 42 | — | 20 / 0.7435 | — | — | no |
| zero | 0.60 | 43 | — | — | — | — | no |
| zero | 0.60 | 44 | — | 10 / 0.6040 | — | — | no |

Matched differences are conditional on both arms crossing within tolerance. At β=0.03 only seed 44 qualifies at either target.

## 4. Continual SFT on SST-2, AG News and BoolQ

| Method | Final avg acc % ± seed SD | Forgetting pp | CE Δ | Within Δ | Tail Δ | KiB/task | Wall s/seed |
|---|---|---|---|---|---|---|---|
| MIZPAH-NL-LORA | 78.22 ± 0.59 | +0.25 | +0.0713 | +0.0295 | +0.0417 | 7.71 | 41.06 |
| SEQ-LoRA | 77.67 ± 2.68 | +1.25 | +1.2104 | +0.0663 | +1.1441 | 0.00 | 18.66 |
| O-LoRA | 73.83 ± 3.00 | +6.58 | +1.5881 | +0.1007 | +1.4874 | 2688.00 | 19.56 |
| ER-IsoByte | 76.83 ± 1.50 | +1.58 | +0.1228 | +0.1184 | +0.0043 | 7.31 | 25.71 |

The SFT task accuracy is verbalizer argmax. Reported GRPO BoolQ success is sampled-answer accuracy. The SFT comparison uses the v1.2 replay payload.

## 5. Same-input projector A/B

| Case family | n | Tangent ms | Newton ms | Speedup × | Tangent feasible | Newton feasible | Newton retained proposal component |
|---|---|---|---|---|---|---|---|
| Untriggered | 3 | 114.20 | 114.86 | 0.99 | 3/3 | 3/3 | 1.00000 |
| Real AdamW, triggered | 6 | 2792.94 | 573.12 | 4.87 | 3/6 | 6/6 | 0.99423 |
| Synthetic, triggered | 4 | 2503.05 | 1511.95 | 1.66 | 3/4 | 4/4 | 0.11637 |
| All triggered | 10 | 2676.99 | 948.65 | 2.82 | 6/10 | 10/10 | 0.64308 |

Six real cases establish a package-level speed and feasibility difference on paired proposals. Their Newton corrections range from 0.72% to 4.89% of proposal norm. The 10/10 QP convergence result covers the logged final local QP per triggered case. The v1.2 entropy-free constrained −0.0759-nat endpoint is measured backward transfer; center attribution remains open. Exact hidden-feature interpolation can leave a nonzero compressed-logit off-probe residual.
