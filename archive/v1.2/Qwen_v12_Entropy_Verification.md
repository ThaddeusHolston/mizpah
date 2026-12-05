# Independent replay of the Qwen v1.2 entropy ablation

December 5, 2026. The 0.01 gate and 0.03 locked series contain seven arm/seed baselines, 42 scheduled post-baseline evaluations and 420 consecutive rollout records, corresponding to 13,440 sampled training completions in 1,680 prompt groups. The gate contributes one arm and never enters the three-seed means. The audit reconstructs arithmetic from the recorded task metrics and confusion cells. The two original entropy Markdown reports and JSON summary objects also reproduced byte for byte for Markdown and by object equality for JSON using the pinned renderer in a separate check.

## Provenance and decision rules

Both new result JSONs and the manifest record Git SHA 07dda8a4db8e189b5d7ac5a00e65ad1d7542861a, NVIDIA A100-SXM4-80GB, torch 2.14.1+cu130 and CUDA 13.0. Both results record fp32, TF32 enabled. The manifest records branch v1.1-dev and completion at 2026-12-05 20:39:19 UTC. The bench and trainer local source matched pinned Git blobs 8d18943693b64fce6a31a7c09b5f5a4d644a39de and 27f45ee7672b9405e2a75c16417b11686efd8b9d after Git newline normalization. A separate CPU run of the exported pinned Python tree passed 33/33 in 34.71 s with nine dependency warnings. The earlier entropy-free v1.2 JSON has author-attributed execution SHA 69a2a7c and no execution-time manifest. All common step-zero fields match exactly across columns within each seed and between the 0.01 and 0.03 seed-42 gates. The two-column comparison spans distinct sessions and commits.

The manifest explicitly records the fallback rule, the decision, the selected coefficient and filenames. The five supplied files do not contain a separately timestamped specification of all three scientific gate thresholds. Gate labels below use the author-supplied criteria. The pinned code specifies the two exact reward targets and tolerance independently of those scientific gates.

## Gate decisions

At 0.01 the constrained seed-42 checkpoint has 200 Yes, zero No and zero invalid. Majority count 200 exceeds 180 and invalid count 0 is at most 10. The single fallback to 0.03 matches the manifest. CE drift is −0.0874342 nats. The logged H0 is 0.00000061056 nat, which rounds to 0.000.

Gate 1 fails on aggregate. The constrained sampled-correct counts at step 60 are 100, 0 and 121 of 200, giving 36.8333%. Seed 44 attained 60.5% at steps 50 and 60. Its Yes/No counts changed from 37/163 to 93/107 over those two checkpoints. The archive cannot establish performance between evaluations.

Gate 2 meets the stated CE criterion, with mean +0.0116132 nats and maximum +0.0511932 at the three step-60 endpoints. Mean prior forgetting is +2.4167 pp, above the 2.0-pp criterion. Checkpoint-level CE reached +0.0644 on seed 43 at step 30 and +0.0619 on seed 44 at step 50. Gate 3 shows forgetting under entropy alone, +11.4524 nats and +41.6667 pp. Tail competition accounts for 92.27% of unconstrained drift and approximately 92.19% of the paired advantage. The constrained arm reduces mean forgetting by 39.25 pp.

## Entropy and answer information

Evaluation H is the masked mean entropy of the temperature-0.7 sampling policy across active generated positions. H0 is the mean first-position entropy. Training uses temperature 1.15 and a mean of per-sequence masked entropy averages. The reward uses the first decoded, normalized word of the completion, which may span tokens. Four token positions are available. Per-position entropies beyond the first, active lengths and raw words are absent.

At the 0.01 gate, H=5.081268 and H0=0.000000611 with constant decoded Yes. At locked 0.03, constrained seed 42 has H=6.143571 and H0=0.726861 with constant No. Given L active tokens per response on average, mean later-position entropy equals H+(H−H0)/(L−1). Since L≤4, it is at least 6.775 and 7.949 nats, respectively (rounded). These are pooled later-position bounds. Assigning the entropy to a particular token or establishing intentional reward exploitation is beyond the available measurements.

At step 60, seed 43 has H0=11.892003 unconstrained and 11.885371 constrained. For V=151,936, log V=11.931215. The per-prompt mean KL to uniform is exactly log V−H0, about 0.03921 and 0.04584 nat respectively. Both arms produced 200 invalid answers at every saved checkpoint. Across training, the unconstrained arm had no valid answers at all; the constrained arm had one valid and zero correct in 1,920 draws. At step 60 empirical mutual information between decoded Yes/No/Invalid and the balanced truth label is zero for each constant-output arm, and 0.02233 nat for constrained seed 44. This empirical statistic uses the 200-item contingency table, not token logits or a population bias correction.

## Reconstruction and limits

For each old task, subtract the paired acquisition metric before averaging over SST-2 and AG News. Forgetting uses the opposite sign for accuracy. BoolQ sampled accuracy uses (TP+TN)/200, distinct from verbalizer argmax accuracy in boolq_acc. Exact reward is (9 correct + valid)/2000. Compute first crossings at scheduled steps 10–60, with exact decimal thresholds and an inclusive 0.03 match tolerance. The within/tail decomposition uses the same two-task weighting for all terms. Wall times, memory, entropy and feasibility flags are observations; the archive permits independent aggregation. Per-example logits, completions, group reward vectors, signed witness violations, AdamW states and GPU profiles are absent. “All feasible” is the runner’s logical AND over optimizer epochs. The unconstrained arm has no prior witnesses to satisfy.

## Input fingerprints

| File | Bytes | SHA-256 |
|---|---|---|
| grpo_v12_ent_gate_s42_0p01_a100.json | 78437 | 4dfc1f24949cec7b22a7a813f541a9718f74ae673f87c148a887c6d3a21592d1 |
| grpo_v12_ent_gate_s42_0p01_a100.md | 2993 | 5fac45d1460c8a8254824855db9e2b4ffbc0850c00bf4dabeeb728842868df7a |
| hf_sft_then_grpo_qwen25_05b_stress_v12_ent_0p03_a100.json | 472559 | f65facb66890a4a49ee8edbb7d1b304d6ca6a900ef1eff004759c27d5dbeadee |
| hf_sft_then_grpo_qwen25_05b_stress_v12_ent_0p03_a100.md | 10289 | 02ccbd412e3e1e84e415c692aac57894528c1c1981c921f1b924ad80f9c02f18 |
| run_manifest_v12_ent_a100.json | 813 | ba4eccf33545cd0f9940648dc7928122df09b819e8cd70fe33f0249b44bd250a |

## Exact first crossings

| Series | Target | Seed | U step / reward | E step / reward | Exact absolute gap | E−U CE / within / tail | Matched |
|---|---|---|---|---|---|---|---|
| locked | 0.55 | 42 | 20 / 0.5500 | 10 / 0.5850 | 7/200 | -2.4323 / -1.2615 / -1.1707 | no |
| locked | 0.55 | 43 | — | — | — | — | no |
| locked | 0.55 | 44 | 10 / 0.5725 | 10 / 0.5500 | 9/400 | -1.0461 / -0.0715 / -0.9746 | yes |
| locked | 0.60 | 42 | — | 20 / 0.6665 | — | — | no |
| locked | 0.60 | 43 | — | — | — | — | no |
| locked | 0.60 | 44 | 20 / 0.6210 | 50 / 0.6445 | 47/2000 | -2.3871 / -0.2840 / -2.1031 | yes |

## Sampler and timing totals

| β | Seed | Arm | Valid /1920 | Correct /1920 | Contrast /240 | Outer /60 | Inner /120 | Witness backwards | Sync s | Max B/task | Wall s | All feasible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.01 | 42 | E | 1738 | 844 | 49 | 59 | 114 | 227 | 58.394 | 8744 | 116.857 | True |
| 0.03 | 42 | U | 1484 | 726 | 85 | 0 | 0 | 0 | 0.000 | 0 | 57.792 | True |
| 0.03 | 43 | U | 0 | 0 | 0 | 0 | 0 | 0 | 0.000 | 0 | 57.472 | True |
| 0.03 | 44 | U | 1713 | 995 | 111 | 0 | 0 | 0 | 0.000 | 0 | 56.515 | True |
| 0.03 | 42 | E | 1585 | 809 | 106 | 60 | 119 | 225 | 59.912 | 8744 | 118.870 | True |
| 0.03 | 43 | E | 1 | 0 | 1 | 52 | 80 | 164 | 49.752 | 9512 | 108.524 | True |
| 0.03 | 44 | E | 1666 | 991 | 150 | 57 | 103 | 197 | 55.357 | 6696 | 113.055 | True |

## Baselines and all entropy-run evaluations

| β | Seed | Arm | Step | Exact reward | Correct /200 | Yes/No/Inv | TP/FP/TN/FN | H/H0 | Prior CE/within/tail Δ | Forget pp | Empirical MI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.01 | 42 | E | 0 | 0 | 0 | 0/0/200 | 0/0/0/0 | 1.267897 / 1.292186 | 0.0000 / 0.0000 / 0.0000 | 0.00 | 0.00000 |
| 0.01 | 42 | E | 10 | 1099/2000 | 100 | 199/0/1 | 100/99/0/0 | 1.212240 / 0.009431 | -0.0800 / -0.0829 / 0.0028 | -0.25 | 0.00348 |
| 0.01 | 42 | E | 20 | 11/20 | 100 | 200/0/0 | 100/100/0/0 | 1.408168 / 0.000717 | -0.0787 / -0.0868 / 0.0082 | 1.00 | 0.00000 |
| 0.01 | 42 | E | 30 | 11/20 | 100 | 200/0/0 | 100/100/0/0 | 2.731555 / 0.000068 | -0.0824 / -0.0871 / 0.0047 | 1.25 | 0.00000 |
| 0.01 | 42 | E | 40 | 11/20 | 100 | 200/0/0 | 100/100/0/0 | 4.538534 / 0.000156 | -0.0941 / -0.0986 / 0.0046 | 1.25 | 0.00000 |
| 0.01 | 42 | E | 50 | 11/20 | 100 | 200/0/0 | 100/100/0/0 | 5.126132 / 0.001652 | -0.0181 / -0.0251 / 0.0070 | 2.25 | 0.00000 |
| 0.01 | 42 | E | 60 | 11/20 | 100 | 200/0/0 | 100/100/0/0 | 5.081268 / 0.000001 | -0.0874 / -0.0924 / 0.0050 | 1.25 | 0.00000 |
| 0.03 | 42 | U | 0 | 0 | 0 | 0/0/200 | 0/0/0/0 | 1.267897 / 1.292186 | 0.0000 / 0.0000 / 0.0000 | 0.00 | 0.00000 |
| 0.03 | 42 | U | 10 | 1063/2000 | 97 | 190/0/10 | 97/93/0/0 | 1.146658 / 0.529083 | 2.2359 / 0.9507 / 1.2852 | 37.75 | 0.00432 |
| 0.03 | 42 | U | 20 | 11/20 | 100 | 200/0/0 | 100/100/0/0 | 3.200392 / 0.197028 | 2.3561 / 1.1689 / 1.1873 | 38.50 | 0.00000 |
| 0.03 | 42 | U | 30 | 11/20 | 100 | 200/0/0 | 100/100/0/0 | 4.084078 / 0.002488 | 8.1848 / 1.4283 / 6.7565 | 46.50 | 0.00000 |
| 0.03 | 42 | U | 40 | 11/20 | 100 | 200/0/0 | 100/100/0/0 | 4.662216 / 0.051664 | 11.1925 / 1.1274 / 10.0651 | 49.00 | 0.00000 |
| 0.03 | 42 | U | 50 | 11/20 | 100 | 200/0/0 | 100/100/0/0 | 5.964198 / 0.597772 | 14.3277 / 1.3488 / 12.9789 | 47.50 | 0.00000 |
| 0.03 | 42 | U | 60 | 11/20 | 100 | 200/0/0 | 100/100/0/0 | 6.305109 / 0.689976 | 11.9586 / 0.8715 / 11.0871 | 45.75 | 0.00000 |
| 0.03 | 43 | U | 0 | 0 | 0 | 0/0/200 | 0/0/0/0 | 1.215165 / 1.534728 | 0.0000 / 0.0000 / 0.0000 | 0.00 | 0.00000 |
| 0.03 | 43 | U | 10 | 0 | 0 | 0/0/200 | 0/0/0/0 | 10.929767 / 11.034461 | 7.9651 / 0.4197 / 7.5454 | 42.25 | 0.00000 |
| 0.03 | 43 | U | 20 | 0 | 0 | 0/0/200 | 0/0/0/0 | 11.581821 / 11.581122 | 10.3676 / 0.4652 / 9.9024 | 42.25 | 0.00000 |
| 0.03 | 43 | U | 30 | 0 | 0 | 0/0/200 | 0/0/0/0 | 11.748832 / 11.753772 | 10.9566 / 0.4541 / 10.5025 | 41.75 | 0.00000 |
| 0.03 | 43 | U | 40 | 0 | 0 | 0/0/200 | 0/0/0/0 | 11.832976 / 11.835306 | 10.9793 / 0.4440 / 10.5352 | 43.25 | 0.00000 |
| 0.03 | 43 | U | 50 | 0 | 0 | 0/0/200 | 0/0/0/0 | 11.870051 / 11.872919 | 10.8301 / 0.4467 / 10.3834 | 42.75 | 0.00000 |
| 0.03 | 43 | U | 60 | 0 | 0 | 0/0/200 | 0/0/0/0 | 11.888484 / 11.892003 | 10.9185 / 0.4471 / 10.4714 | 43.50 | 0.00000 |
| 0.03 | 44 | U | 0 | 13/400 | 6 | 10/1/189 | 6/4/0/1 | 1.339601 / 1.329108 | 0.0000 / 0.0000 / 0.0000 | 0.00 | 0.00459 |
| 0.03 | 44 | U | 10 | 229/400 | 105 | 19/181/0 | 12/7/93/88 | 1.154353 / 0.288803 | 1.0275 / 0.0334 / 0.9941 | 1.75 | 0.00367 |
| 0.03 | 44 | U | 20 | 621/1000 | 116 | 74/124/2 | 46/28/70/54 | 2.561752 / 0.149878 | 2.4489 / 0.2802 / 2.1688 | 10.75 | 0.02316 |
| 0.03 | 44 | U | 30 | 1109/2000 | 101 | 195/5/0 | 98/97/3/2 | 4.419381 / 0.010266 | 12.1448 / 1.0111 / 11.1337 | 22.50 | 0.00052 |
| 0.03 | 44 | U | 40 | 1109/2000 | 101 | 197/3/0 | 99/98/2/1 | 4.631054 / 0.012038 | 10.1349 / 0.6711 / 9.4638 | 15.75 | 0.00086 |
| 0.03 | 44 | U | 50 | 277/500 | 101 | 21/178/1 | 11/10/90/88 | 5.472171 / 0.776338 | 8.7629 / 0.6377 / 8.1253 | 26.75 | 0.00364 |
| 0.03 | 44 | U | 60 | 277/500 | 101 | 198/1/1 | 100/98/1/0 | 5.755027 / 0.388283 | 11.4801 / 1.3383 / 10.1418 | 35.75 | 0.00698 |
| 0.03 | 42 | E | 0 | 0 | 0 | 0/0/200 | 0/0/0/0 | 1.267897 / 1.292186 | 0.0000 / 0.0000 / 0.0000 | 0.00 | 0.00000 |
| 0.03 | 42 | E | 10 | 117/200 | 108 | 86/112/2 | 48/38/60/52 | 1.481141 / 0.762685 | -0.0761 / -0.0926 / 0.0165 | 1.00 | 0.01127 |
| 0.03 | 42 | E | 20 | 1333/2000 | 126 | 149/50/1 | 88/61/38/12 | 1.859838 / 0.293281 | -0.0326 / -0.0375 / 0.0049 | 1.50 | 0.05128 |
| 0.03 | 42 | E | 30 | 11/20 | 100 | 0/200/0 | 0/0/100/100 | 3.103666 / 0.003173 | -0.1160 / -0.1199 / 0.0039 | 0.75 | 0.00000 |
| 0.03 | 42 | E | 40 | 11/20 | 100 | 0/200/0 | 0/0/100/100 | 4.235522 / 0.036834 | -0.0669 / -0.0715 / 0.0046 | 1.50 | 0.00000 |
| 0.03 | 42 | E | 50 | 1099/2000 | 100 | 0/199/1 | 0/0/100/99 | 5.844134 / 0.603655 | -0.0489 / -0.0561 / 0.0071 | 1.50 | 0.00348 |
| 0.03 | 42 | E | 60 | 11/20 | 100 | 0/200/0 | 0/0/100/100 | 6.143571 / 0.726861 | -0.0181 / -0.0272 / 0.0091 | 2.00 | 0.00000 |
| 0.03 | 43 | E | 0 | 0 | 0 | 0/0/200 | 0/0/0/0 | 1.215165 / 1.534728 | 0.0000 / 0.0000 / 0.0000 | 0.00 | 0.00000 |
| 0.03 | 43 | E | 10 | 0 | 0 | 0/0/200 | 0/0/0/0 | 10.202068 / 10.345812 | -0.0211 / -0.0357 / 0.0146 | 3.00 | 0.00000 |
| 0.03 | 43 | E | 20 | 0 | 0 | 0/0/200 | 0/0/0/0 | 11.517117 / 11.544994 | 0.0616 / 0.0306 / 0.0310 | 6.00 | 0.00000 |
| 0.03 | 43 | E | 30 | 0 | 0 | 0/0/200 | 0/0/0/0 | 11.717424 / 11.733790 | 0.0644 / 0.0320 / 0.0324 | 4.75 | 0.00000 |
| 0.03 | 43 | E | 40 | 0 | 0 | 0/0/200 | 0/0/0/0 | 11.824150 / 11.832614 | -0.0275 / -0.0513 / 0.0238 | 1.25 | 0.00000 |
| 0.03 | 43 | E | 50 | 0 | 0 | 0/0/200 | 0/0/0/0 | 11.861281 / 11.870832 | -0.0159 / -0.0395 / 0.0236 | 2.75 | 0.00000 |
| 0.03 | 43 | E | 60 | 0 | 0 | 0/0/200 | 0/0/0/0 | 11.879452 / 11.885371 | 0.0017 / -0.0237 / 0.0255 | 4.00 | 0.00000 |
| 0.03 | 44 | E | 0 | 13/400 | 6 | 10/1/189 | 6/4/0/1 | 1.339601 / 1.329108 | 0.0000 / 0.0000 / 0.0000 | 0.00 | 0.00459 |
| 0.03 | 44 | E | 10 | 11/20 | 100 | 2/198/0 | 1/1/99/99 | 1.012118 / 0.106310 | -0.0186 / -0.0382 / 0.0195 | -1.75 | 0.00000 |
| 0.03 | 44 | E | 20 | 1099/2000 | 100 | 0/199/1 | 0/0/100/99 | 1.931816 / 0.261491 | -0.0128 / -0.0227 / 0.0098 | 0.00 | 0.00348 |
| 0.03 | 44 | E | 30 | 227/400 | 104 | 4/195/1 | 4/0/100/95 | 3.919092 / 0.475755 | 0.0285 / 0.0097 / 0.0188 | 0.00 | 0.01765 |
| 0.03 | 44 | E | 40 | 117/200 | 108 | 22/176/2 | 16/6/92/84 | 5.188228 / 0.411272 | 0.0244 / -0.0201 / 0.0445 | 0.25 | 0.01963 |
| 0.03 | 44 | E | 50 | 1289/2000 | 121 | 37/163/0 | 29/8/92/71 | 4.918471 / 1.039567 | 0.0619 / -0.0038 / 0.0657 | -1.50 | 0.03843 |
| 0.03 | 44 | E | 60 | 1289/2000 | 121 | 93/107/0 | 57/36/64/43 | 5.294745 / 0.210097 | 0.0512 / 0.0286 / 0.0226 | 1.25 | 0.02233 |

Maximum absolute residuals over the replay, including the entropy-free comparator: double arithmetic 7.11e-15, training reward 0, stored reward 0, absolute CE identity 1.11e-06, delta CE identity 8.05e-07. Double-precision reductions used 1e−10 tolerance, separate CE passes 1e−5 nats, and stored reward 1e−7. Integer and fraction identities matched exactly.
