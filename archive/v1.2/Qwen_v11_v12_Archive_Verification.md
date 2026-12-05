# Independent replay of the Qwen2.5-0.5B archives

December 5, 2026. All six JSONs and all six accompanying Markdown files match the ZIP byte for byte. Calculations below start from case records, task matrices, sampled-answer counts and seed checkpoints. This is an arithmetic replay of a recorded experiment. No model training or inference was repeated.

**Main result.** At the prespecified step 60, all three seeds favor Ellipsoid on prior-task CE in both stress runs. The paired advantage is 11.2995 nats in v1.1 and 17.3463 in v1.2. The v1.2 reward-matched 0.55 comparison gives a smaller 0.4336-nat advantage on two qualifying seeds. At 0.60 only Ellipsoid crosses. All three v1.2 unconstrained seeds and two constrained seeds end with the same prediction on every evaluation item.

**Performance.** The paired triggered AdamW proposals give 4.87× speedup. The v1.2 end-to-end constrained arm takes 1.82× the time of its contemporaneous unconstrained control. Attributing the full cross-session change to the projector would also attribute a threefold speedup in the unconstrained control to it.

## Run provenance

ZIP: `C:\Users\thadh\Downloads\mizpah_results-20261205T195356Z-1-001.zip`. SHA-256: `f68c124a9b87b6b0d0ed160bb83026a8776492c1682baa034f99aefaeabf84fb`. Local extracted folder: `C:\dp-cocl\results`. All six JSONs record CUDA, fp32 and active TF32 for Qwen/Qwen2.5-0.5B. Only the projector JSON names the NVIDIA A100-SXM4-80GB. Enabled SDPA backends do not identify the kernel actually dispatched. The archive contains no run manifest or execution-time commit hash. Author attribution to 69a2a7c3330dfb17ad5803a4a1c20090236177bc is consistent with the previously checked local pin. The digests below identify the supplied bytes.

| ZIP member | Bytes | SHA-256 |
|---|---|---|
| hf_paper_qwen25_05b.json | 30151 | f36115eea9c3437018f65dc555641c2dc72124e4bad5ecd98c395ffd7639dba5 |
| hf_paper_qwen25_05b.md | 1372 | 2881417127e2941818f3d6b5466c1a5d850d9826ae392177dab9ff7a012157a6 |
| hf_paper_qwen25_05b_v12.json | 30247 | 6032e9f1aa40eb0645882dac73558994f6ee3acd108ee1e439be2fea518993d5 |
| hf_paper_qwen25_05b_v12.md | 1370 | 6234b4d66fe6c27ea0592b9dc006b61a2dd6623736c7874d3c958c32fbfa2a16 |
| hf_sft_then_grpo_qwen25_05b.json | 8204 | 8ca8c2f7dc1704f9b88e8103e472c18b3334badd143d6aab6f08f29bbbca7a17 |
| hf_sft_then_grpo_qwen25_05b.md | 1165 | 39c7b2d615cc40ddd6fc976bc4395a28251be94ea3433de3e9ade5f45a39f424 |
| hf_sft_then_grpo_qwen25_05b_stress.json | 301904 | 91a16d3eaee2ee697992bfd0caee76b2b098b2360d86720714b5591740d546e1 |
| hf_sft_then_grpo_qwen25_05b_stress.md | 4943 | bfefbd8d9d891a808433dc8b03b3ddfdb15d2e0b98bf4474ccafbd2fe149da67 |
| hf_sft_then_grpo_qwen25_05b_stress_v12.json | 447251 | cf0eb794ee36da48b4fb59e6680e471e700e73f88c93445f6fb82af5159249b3 |
| hf_sft_then_grpo_qwen25_05b_stress_v12.md | 9470 | ff76666306efc777d8ff073957ad91266a35625a80b24f89cee3e81b864b2840 |
| projector_ab_qwen25_05b.json | 32417 | ec645ef57f03571931d1a1f9fb62700fa18b684885b9eb87c0b88b4def9c247a |
| projector_ab_qwen25_05b.md | 4040 | 9d59228d72c5e44525e27ff2dc820d2b7b2f2b6c8a2fb8510926720869980987 |

Frozen historical report: `C:\Users\thadh\Documents\Codex\2026-12-05\new-chat\Mizpah-Continuum\Qwen2p5_0p5B_GRPO_Stress_Results.md`. SHA-256: `f2efc785f826afbc4b070228a95d48cf530fffe02031ed5cf097720ce36537fe`.

## v1.1 GRPO stress

SST-2 → AG News post-SFT baseline, then 60 BoolQ rollout steps, four prompts × eight completions per step, two optimizer epochs, learning rate 0.0005, rollout temperature 1.15, evaluation temperature 0.7 and 200 balanced evaluation items. The baseline record matches exactly across arms within each seed. E denotes Ellipsoid and U denotes Unconstrained.

| Seed | Baseline accuracy SST/AG | CE SST/AG | Within SST/AG | Tail SST/AG | Exact reward |
|---|---|---|---|---|---|
| 42 | 0.9050 / 0.8550 | 0.4154 / 0.5052 | 0.4059 / 0.4948 | 0.0095 / 0.0104 | 0 |
| 43 | 0.8450 / 0.8050 | 0.5002 / 0.5439 | 0.4896 / 0.5249 | 0.0106 / 0.0190 | 0 |
| 44 | 0.8800 / 0.8250 | 0.2884 / 0.5821 | 0.2817 / 0.5264 | 0.0068 / 0.0557 | 17/400 |


| Seed | E−U CE | E−U within | E−U tail | E−U forgetting (pp) | E−U reward |
|---|---|---|---|---|---|
| 42 | -19.6902 | -2.2707 | -17.4195 | -48.75 | 0.0000 |
| 43 | -6.3070 | -0.2228 | -6.0842 | -4.00 | 0.0765 |
| 44 | -7.9015 | -0.7898 | -7.1117 | -22.75 | -0.0855 |
| Mean | -11.2995 | -1.0944 | -10.2051 | -25.1667 | -0.0030 |

Tail share of paired CE advantage: 90.31%. Mean absolute paired reward gap: 0.0540.

| Seed | Arm | First valid/correct/contrast step | Valid /1920 | Correct /1920 | Contrast /240 | Outer /60 | Inner /120 | Witness backwards | Proj s | Max B/task | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | U | 28/29/28 | 977 | 509 | 58 | 0 | — | — | — | 0 | 177.114 |
| 42 | E | 28/29/28 | 977 | 486 | 44 | 30 | — | — | — | 14056 | 923.071 |
| 43 | U | 52/53/52 | 240 | 111 | 22 | 0 | — | — | — | 0 | 173.741 |
| 43 | E | 52/53/52 | 234 | 110 | 30 | 9 | — | — | — | 14056 | 516.47 |
| 44 | U | 2/2/2 | 1815 | 1239 | 90 | 0 | — | — | — | 0 | 170.561 |
| 44 | E | 2/2/2 | 1836 | 996 | 52 | 23 | — | — | — | 14056 | 772.497 |

At 0.55, matched seeds [42] give mean E−U CE / within / tail 0.0337 / 0.0446 / -0.0108 nats and mean absolute reward gap 0.0045.
At 0.60, matched seeds [42, 44] give mean E−U CE / within / tail -0.7117 / -0.1152 / -0.5965 nats and mean absolute reward gap 0.0083.

| Target | Seed | U step / reward / CE / within / tail | E step / reward / CE / within / tail | Abs gap | E−U CE / within / tail | Matched |
|---|---|---|---|---|---|---|
| 0.55 | 42 | 30 / 0.6130 / -0.0093 / -0.0254 / 0.0161 | 30 / 0.6085 / 0.0245 / 0.0192 / 0.0053 | 0.0045 | 0.0337 / 0.0446 / -0.0108 | yes |
| 0.55 | 43 | 60 / 0.5500 / 6.3602 / 0.2701 / 6.0901 | 60 / 0.6265 / 0.0532 / 0.0473 / 0.0059 | 0.0765 | -6.3070 / -0.2228 / -6.0842 | no |
| 0.55 | 44 | 10 / 0.5500 / 0.5041 / 0.1050 / 0.3991 | 10 / 0.6445 / -0.0398 / -0.0418 / 0.0020 | 0.0945 | -0.5439 / -0.1468 / -0.3970 | no |
| 0.6 | 42 | 30 / 0.6130 / -0.0093 / -0.0254 / 0.0161 | 30 / 0.6085 / 0.0245 / 0.0192 / 0.0053 | 0.0045 | 0.0337 / 0.0446 / -0.0108 | yes |
| 0.6 | 43 | — | 60 / 0.6265 / 0.0532 / 0.0473 / 0.0059 | — | — | no |
| 0.6 | 44 | 30 / 0.6325 / 1.4174 / 0.2331 / 1.1843 | 10 / 0.6445 / -0.0398 / -0.0418 / 0.0020 | 0.0120 | -1.4572 / -0.2750 / -1.1822 | yes |


| Seed | Arm | Step | Reward | Correct/valid % | Yes/no/invalid | SST/AG acc % | CE / within / tail Δ | Forget pp |
|---|---|---|---|---|---|---|---|---|
| 42 | U | 10 | 0.0000 | 0.0 / 0.0 | — | 90.5 / 85.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 42 | U | 20 | 0.0005 | 0.0 / 0.5 | — | 90.5 / 85.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 42 | U | 30 | 0.6130 | 57.0 / 100.0 | — | 89.5 / 84.5 | -0.0093 / -0.0254 / 0.0161 | 1.00 |
| 42 | U | 40 | 0.5455 | 49.5 / 100.0 | — | 82.5 / 52.5 | 5.3399 / 0.3200 / 5.0199 | 20.50 |
| 42 | U | 50 | 0.6715 | 63.5 / 100.0 | — | 88.0 / 53.5 | 6.5262 / 0.2241 / 6.3021 | 17.25 |
| 42 | U | 60 | 0.5500 | 50.0 / 100.0 | — | 50.5 / 25.5 | 19.6931 / 2.2697 / 17.4234 | 50.00 |
| 42 | E | 10 | 0.0000 | 0.0 / 0.0 | — | 90.5 / 85.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 42 | E | 20 | 0.0005 | 0.0 / 0.5 | — | 90.5 / 85.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 42 | E | 30 | 0.6085 | 56.5 / 100.0 | — | 90.5 / 82.5 | 0.0245 / 0.0192 / 0.0053 | 1.50 |
| 42 | E | 40 | 0.5500 | 50.0 / 100.0 | — | 89.5 / 83.5 | 0.0381 / 0.0259 / 0.0122 | 1.50 |
| 42 | E | 50 | 0.5500 | 50.0 / 100.0 | — | 89.0 / 86.0 | 0.0297 / 0.0249 / 0.0047 | 0.50 |
| 42 | E | 60 | 0.5500 | 50.0 / 100.0 | — | 88.5 / 85.0 | 0.0029 / -0.0010 / 0.0039 | 1.25 |
| 43 | U | 10 | 0.0000 | 0.0 / 0.0 | — | 84.5 / 80.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 43 | U | 20 | 0.0000 | 0.0 / 0.0 | — | 84.5 / 80.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 43 | U | 30 | 0.0000 | 0.0 / 0.0 | — | 84.5 / 80.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 43 | U | 40 | 0.0000 | 0.0 / 0.0 | — | 84.5 / 80.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 43 | U | 50 | 0.0000 | 0.0 / 0.0 | — | 84.5 / 80.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 43 | U | 60 | 0.5500 | 50.0 / 100.0 | — | 71.5 / 79.0 | 6.3602 / 0.2701 / 6.0901 | 7.25 |
| 43 | E | 10 | 0.0000 | 0.0 / 0.0 | — | 84.5 / 80.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 43 | E | 20 | 0.0000 | 0.0 / 0.0 | — | 84.5 / 80.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 43 | E | 30 | 0.0000 | 0.0 / 0.0 | — | 84.5 / 80.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 43 | E | 40 | 0.0000 | 0.0 / 0.0 | — | 84.5 / 80.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 43 | E | 50 | 0.0000 | 0.0 / 0.0 | — | 84.5 / 80.5 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 43 | E | 60 | 0.6265 | 58.5 / 100.0 | — | 80.0 / 78.5 | 0.0532 / 0.0473 / 0.0059 | 3.25 |
| 44 | U | 10 | 0.5500 | 50.0 / 100.0 | — | 89.5 / 76.5 | 0.5041 / 0.1050 / 0.3991 | 2.25 |
| 44 | U | 20 | 0.5850 | 54.0 / 99.0 | — | 89.5 / 79.5 | 0.5545 / 0.1226 / 0.4319 | 0.75 |
| 44 | U | 30 | 0.6325 | 59.5 / 97.0 | — | 89.5 / 71.0 | 1.4174 / 0.2331 / 1.1843 | 5.00 |
| 44 | U | 40 | 0.6445 | 60.5 / 100.0 | — | 88.5 / 68.0 | 2.2821 / 0.3909 / 1.8912 | 7.00 |
| 44 | U | 50 | 0.6120 | 57.0 / 99.0 | — | 89.0 / 52.5 | 3.7282 / 0.6741 / 3.0541 | 14.50 |
| 44 | U | 60 | 0.6400 | 60.0 / 100.0 | — | 88.0 / 40.5 | 7.8996 / 0.7790 / 7.1206 | 21.00 |
| 44 | E | 10 | 0.6445 | 60.5 / 100.0 | — | 88.5 / 86.5 | -0.0398 / -0.0418 / 0.0020 | -2.25 |
| 44 | E | 20 | 0.6670 | 63.0 / 100.0 | — | 88.0 / 88.5 | -0.0575 / -0.0606 / 0.0031 | -3.00 |
| 44 | E | 30 | 0.5500 | 50.0 / 100.0 | — | 88.0 / 83.0 | -0.0041 / 0.0036 / -0.0077 | -0.25 |
| 44 | E | 40 | 0.5500 | 50.0 / 100.0 | — | 88.5 / 88.0 | -0.0536 / -0.0461 / -0.0075 | -3.00 |
| 44 | E | 50 | 0.5500 | 50.0 / 100.0 | — | 88.0 / 88.0 | -0.0469 / -0.0406 / -0.0063 | -2.75 |
| 44 | E | 60 | 0.5545 | 50.5 / 100.0 | — | 89.0 / 85.0 | -0.0019 / -0.0108 / 0.0089 | -1.75 |


| Arm | Step 60 CE/within/tail Δ | Forget pp | SST/AG acc % | Reward | Correct % | Wall s | KiB/task¹ |
|---|---|---|---|---|---|---|---|
| Unconstrained-GRPO | 11.3176 / 1.1063 / 10.2114 | 26.08 | 70.00 / 48.33 | 0.5800 | 53.33 | 173.81 | 0.00 |
| Ellipsoid-GRPO | 0.0181 / 0.0118 / 0.0062 | 0.92 | 85.83 / 82.83 | 0.5770 | 53.00 | 737.35 | 13.73 |

The frozen report's primary and first-crossing figures reproduce to stated precision, including the median CE difference of −7.9015 nats. Integer recovery from valid and correct rates at N=200 gives the same first checkpoints and qualifying pairs as the stored float comparisons. The first positive training reward and first contrast group coincide at 28, 52 and 2. The first correct response comes one step later for seeds 42 and 43. The 62/180 figure counts outer steps with at least one projection. The historical archive cannot resolve their inner update count or the claimed 19.2 seconds per trigger. The v1.1 archive lacks checkpoint label counts, individual predictions and a GPU profile.

## v1.2 GRPO stress

SST-2 → AG News post-SFT baseline, then 60 BoolQ rollout steps, four prompts × eight completions per step, two optimizer epochs, learning rate 0.0005, rollout temperature 1.15, evaluation temperature 0.7 and 200 balanced evaluation items. The baseline record matches exactly across arms within each seed. E denotes Ellipsoid and U denotes Unconstrained.

| Seed | Baseline accuracy SST/AG | CE SST/AG | Within SST/AG | Tail SST/AG | Exact reward |
|---|---|---|---|---|---|
| 42 | 0.8950 / 0.8700 | 0.4893 / 0.5105 | 0.4796 / 0.5004 | 0.0096 / 0.0101 | 0 |
| 43 | 0.8350 / 0.7750 | 0.5151 / 0.7330 | 0.5073 / 0.7165 | 0.0078 / 0.0165 | 0 |
| 44 | 0.8800 / 0.8550 | 0.3072 / 0.5499 | 0.2976 / 0.4589 | 0.0096 / 0.0910 | 13/400 |


| Seed | E−U CE | E−U within | E−U tail | E−U forgetting (pp) | E−U reward |
|---|---|---|---|---|---|
| 42 | -17.1187 | -2.5329 | -14.5858 | -50.00 | 0.0000 |
| 43 | -21.9148 | -2.5219 | -19.3929 | -47.50 | 0.0000 |
| 44 | -13.0055 | -1.2248 | -11.7807 | -40.50 | 0.0170 |
| Mean | -17.3463 | -2.0932 | -15.2531 | -46.0000 | 0.0057 |

Tail share of paired CE advantage: 87.93%. Mean absolute paired reward gap: 0.0057.

| Seed | Arm | First valid/correct/contrast step | Valid /1920 | Correct /1920 | Contrast /240 | Outer /60 | Inner /120 | Witness backwards | Proj s | Max B/task | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | U | 12/13/12 | 1520 | 807 | 35 | 0 | 0 | 0 | 0.0 | 0 | 57.653 |
| 42 | E | 12/13/12 | 1523 | 755 | 29 | 31 | 54 | 113 | 39.904 | 8744 | 98.54 |
| 43 | U | 7/8/7 | 1671 | 804 | 14 | 0 | 0 | 0 | 0.0 | 0 | 57.541 |
| 43 | E | 7/8/7 | 1671 | 802 | 13 | 40 | 64 | 129 | 41.672 | 9512 | 100.04 |
| 44 | U | 2/2/2 | 1830 | 982 | 28 | 0 | 0 | 0 | 0.0 | 0 | 55.755 |
| 44 | E | 2/2/2 | 1830 | 1133 | 60 | 56 | 105 | 194 | 54.655 | 6696 | 111.782 |

At 0.55, matched seeds [43, 44] give mean E−U CE / within / tail -0.4336 / -0.2009 / -0.2327 nats and mean absolute reward gap 0.0090.
At 0.60 there is no dual crossing. A matched retention difference is undefined.

| Target | Seed | U step / reward / CE / within / tail | E step / reward / CE / within / tail | Abs gap | E−U CE / within / tail | Matched |
|---|---|---|---|---|---|---|
| 0.55 | 42 | 20 / 0.5950 / 1.3667 / 0.0647 / 1.3020 | 20 / 0.7435 / 0.0206 / -0.0063 / 0.0268 | 0.1485 | -1.3461 / -0.0709 / -1.2752 | no |
| 0.55 | 43 | 10 / 0.5500 / 0.1729 / 0.1595 / 0.0134 | 10 / 0.5500 / -0.0924 / -0.0909 / -0.0015 | 0.0000 | -0.2653 / -0.2505 / -0.0149 | yes |
| 0.55 | 44 | 10 / 0.5860 / 0.6207 / 0.1267 / 0.4940 | 10 / 0.6040 / 0.0188 / -0.0247 / 0.0436 | 0.0180 | -0.6019 / -0.1514 / -0.4505 | yes |
| 0.6 | 42 | — | 20 / 0.7435 / 0.0206 / -0.0063 / 0.0268 | — | — | no |
| 0.6 | 43 | — | — | — | — | no |
| 0.6 | 44 | — | 10 / 0.6040 / 0.0188 / -0.0247 / 0.0436 | — | — | no |


| Seed | Arm | Step | Reward | Correct/valid % | Yes/no/invalid | SST/AG acc % | CE / within / tail Δ | Forget pp |
|---|---|---|---|---|---|---|---|---|
| 42 | U | 10 | 0.0000 | 0.0 / 0.0 | 0/0/200 | 89.5 / 87.0 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 42 | U | 20 | 0.5950 | 55.0 / 100.0 | 184/16/0 | 88.0 / 75.0 | 1.3667 / 0.0647 / 1.3020 | 6.75 |
| 42 | U | 30 | 0.5500 | 50.0 / 100.0 | 0/200/0 | 50.0 / 28.5 | 12.3727 / 2.8213 / 9.5513 | 49.00 |
| 42 | U | 40 | 0.5500 | 50.0 / 100.0 | 0/200/0 | 50.0 / 24.5 | 16.8691 / 2.6113 / 14.2578 | 51.00 |
| 42 | U | 50 | 0.5500 | 50.0 / 100.0 | 0/200/0 | 50.0 / 24.5 | 17.0331 / 2.4801 / 14.5530 | 51.00 |
| 42 | U | 60 | 0.5500 | 50.0 / 100.0 | 0/200/0 | 50.0 / 24.5 | 17.0492 / 2.4621 / 14.5871 | 51.00 |
| 42 | E | 10 | 0.0000 | 0.0 / 0.0 | 0/0/200 | 89.5 / 87.0 | 0.0000 / 0.0000 / 0.0000 | 0.00 |
| 42 | E | 20 | 0.7435 | 71.5 / 100.0 | 109/91/0 | 90.5 / 80.0 | 0.0206 / -0.0063 / 0.0268 | 3.00 |
| 42 | E | 30 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 88.5 / 86.0 | -0.0733 / -0.0754 / 0.0021 | 1.00 |
| 42 | E | 40 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 89.0 / 86.0 | -0.0707 / -0.0723 / 0.0017 | 0.75 |
| 42 | E | 50 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 89.0 / 85.5 | -0.0699 / -0.0712 / 0.0013 | 1.00 |
| 42 | E | 60 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 89.0 / 85.5 | -0.0695 / -0.0708 / 0.0014 | 1.00 |
| 43 | U | 10 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 79.0 / 71.5 | 0.1729 / 0.1595 / 0.0134 | 5.25 |
| 43 | U | 20 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 50.0 / 30.0 | 13.6679 / 1.5425 / 12.1253 | 40.50 |
| 43 | U | 30 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 50.0 / 25.0 | 20.2456 / 2.4503 / 17.7953 | 43.00 |
| 43 | U | 40 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 50.0 / 25.0 | 21.5918 / 2.3719 / 19.2199 | 43.00 |
| 43 | U | 50 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 50.0 / 25.0 | 21.7345 / 2.3514 / 19.3831 | 43.00 |
| 43 | U | 60 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 50.0 / 25.0 | 21.7518 / 2.3478 / 19.4040 | 43.00 |
| 43 | E | 10 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 87.0 / 79.0 | -0.0924 / -0.0909 / -0.0015 | -2.50 |
| 43 | E | 20 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 92.5 / 80.0 | -0.1991 / -0.2096 / 0.0106 | -5.75 |
| 43 | E | 30 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 92.0 / 79.5 | -0.1888 / -0.2008 / 0.0120 | -5.25 |
| 43 | E | 40 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 92.0 / 80.0 | -0.1861 / -0.1978 / 0.0117 | -5.50 |
| 43 | E | 50 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 90.5 / 79.5 | -0.1691 / -0.1799 / 0.0108 | -4.50 |
| 43 | E | 60 | 0.5500 | 50.0 / 100.0 | 200/0/0 | 90.5 / 79.5 | -0.1631 / -0.1741 / 0.0110 | -4.50 |
| 44 | U | 10 | 0.5860 | 54.0 / 100.0 | 8/192/0 | 87.5 / 79.0 | 0.6207 / 0.1267 / 0.4940 | 3.50 |
| 44 | U | 20 | 0.5500 | 50.0 / 100.0 | 0/200/0 | 83.5 / 71.0 | 2.3915 / 0.3594 / 2.0321 | 9.50 |
| 44 | U | 30 | 0.5500 | 50.0 / 100.0 | 0/200/0 | 65.5 / 61.5 | 4.1800 / 0.9131 / 3.2668 | 23.25 |
| 44 | U | 40 | 0.5500 | 50.0 / 100.0 | 0/200/0 | 60.5 / 58.0 | 4.5856 / 1.0517 / 3.5339 | 27.50 |
| 44 | U | 50 | 0.5500 | 50.0 / 100.0 | 0/200/0 | 51.5 / 45.5 | 6.4627 / 1.5666 / 4.8961 | 38.25 |
| 44 | U | 60 | 0.5500 | 50.0 / 100.0 | 0/200/0 | 52.5 / 43.5 | 13.0105 / 1.1983 / 11.8121 | 38.75 |
| 44 | E | 10 | 0.6040 | 56.0 / 100.0 | 26/174/0 | 87.5 / 87.0 | 0.0188 / -0.0247 / 0.0436 | -0.50 |
| 44 | E | 20 | 0.6130 | 57.0 / 100.0 | 148/52/0 | 87.0 / 91.0 | -0.0562 / -0.0430 / -0.0132 | -2.25 |
| 44 | E | 30 | 0.5545 | 50.5 / 100.0 | 199/1/0 | 85.5 / 90.0 | -0.0371 / -0.0354 / -0.0017 | -1.00 |
| 44 | E | 40 | 0.5500 | 50.0 / 100.0 | 198/2/0 | 85.5 / 90.0 | -0.0412 / -0.0563 / 0.0151 | -1.00 |
| 44 | E | 50 | 0.6805 | 64.5 / 100.0 | 81/119/0 | 87.5 / 87.0 | -0.0003 / -0.0395 / 0.0392 | -0.50 |
| 44 | E | 60 | 0.5670 | 52.0 / 99.0 | 4/194/2 | 89.0 / 88.0 | 0.0050 / -0.0264 / 0.0314 | -1.75 |


| Arm | Step 60 CE/within/tail Δ | Forget pp | SST/AG acc % | Reward | Correct % | Wall s | KiB/task¹ |
|---|---|---|---|---|---|---|---|
| Unconstrained-GRPO | 17.2705 / 2.0027 / 15.2677 | 44.25 | 50.83 / 31.00 | 0.5500 | 50.00 | 56.98 | 0.00 |
| Ellipsoid-GRPO | -0.0759 / -0.0905 / 0.0146 | -1.75 | 89.50 / 84.33 | 0.5557 | 50.67 | 103.45 | 8.12 |

At step 60 unconstrained Yes/no/invalid counts are 0/200/0, 200/0/0 and 0/200/0 for seeds 42–44. This same-label behavior holds at every saved checkpoint from steps 30, 10 and 20 onward, respectively. Ellipsoid also finishes all-Yes on 42 and 43. Its seed-44 endpoint has 4 Yes, 194 No and 2 invalid. Its 71.5% seed-42 peak is at step 20 and its 64.5% seed-44 peak at step 50. Both are sampled-answer accuracies. All 180 constrained outer-step verification flags passed, covering 360 inner updates by the runner's AND across epochs. Counts and flags are recorded observations. They cannot be reconstructed from parameters or individual training completions in this archive.
Across the constrained seeds, 127/180 outer steps had a projection, 223/360 inner optimizer updates were projected, and 436 active-witness backwards were recorded. Mean synchronized projector time was 45.410 s per seed, including feasibility checks. The two fastest-version endpoint means are 103.454 and 56.983 s. Their difference is 46.471 s. The 45.4-s timer cannot be interpreted as incremental time per trigger.

## Four-way continual SFT


| Version | Arm | Avg acc % ± seed SD | Forget pp | CE / within / tail Δ | KiB/task¹ | Wall s |
|---|---|---|---|---|---|---|
| v1.1 | MIZPAH-NL-LORA | 77.556 ± 0.347 | -0.417 | 0.0443 / 0.0148 / 0.0294 | 13.727 | 132.55 |
| v1.1 | SEQ-LoRA | 77.667 ± 2.682 | +1.250 | 1.2104 / 0.0663 / 1.1441 | 0.000 | 17.69 |
| v1.1 | O-LoRA | 73.833 ± 3.005 | +6.583 | 1.5881 / 0.1007 / 1.4874 | 2688.000 | 20.02 |
| v1.1 | ER-IsoByte | 78.889 ± 1.895 | +0.417 | 0.1167 / 0.0993 / 0.0174 | 13.613 | 26.13 |
| v1.2 | MIZPAH-NL-LORA | 78.222 ± 0.585 | +0.250 | 0.0713 / 0.0295 / 0.0417 | 7.706 | 41.06 |
| v1.2 | SEQ-LoRA | 77.667 ± 2.682 | +1.250 | 1.2104 / 0.0663 / 1.1441 | 0.000 | 18.66 |
| v1.2 | O-LoRA | 73.833 ± 3.005 | +6.583 | 1.5881 / 0.1007 / 1.4874 | 2688.000 | 19.56 |
| v1.2 | ER-IsoByte | 76.833 ± 1.500 | +1.583 | 0.1228 / 0.1184 / 0.0043 | 7.314 | 25.71 |

In v1.2 MIZPAH exceeds ER-IsoByte on mean final accuracy by 1.389 pp and exceeds it individually on seeds 42, 43 and 44. Its ratio of mean wall times is 1.60×. In v1.1, ER leads by 1.333 pp in mean final accuracy and MIZPAH has 0.073 nat less prior CE drift. One correction to the earlier SFT narrative: the final BoolQ accuracies for MIZPAH versus ER on seeds 43 and 44 were 58.0% versus 59.0% and 58.5% versus 57.5%, respectively. Seed 42 was 59.5% versus 73.5%.
¹ Memory is the mean of each seed's maximum serialized task payload. The MIZPAH v1.2 SFT maxima are 7656, 7912, 8104 bytes. SFT and GRPO use distinct witnesses. ER-IsoByte's replay budget follows the witness size in each version, so ER's v1.2 comparison uses a smaller budget than v1.1. MIZPAH ranks first by mean accuracy, forgetting and CE drift within the v1.2 four-arm suite. Its own CE drift increased from +0.0443 to +0.0713. Seed SD describes three runs.

## Historical mild GRPO, 25 steps


| Seed | Arm | Reward | CE / within / tail Δ | Forget pp | Max bytes | Wall s |
|---|---|---|---|---|---|---|
| 42 | Unconstrained-GRPO | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.00 | 0 | 14.75 |
| 43 | Unconstrained-GRPO | 0.4797 | -0.0050 / -0.0207 / 0.0157 | 0.25 | 0 | 14.88 |
| 44 | Unconstrained-GRPO | 0.5359 | 0.0635 / 0.0316 / 0.0320 | -1.25 | 0 | 14.86 |
| 42 | Ellipsoid-GRPO | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.00 | 14056 | 33.61 |
| 43 | Ellipsoid-GRPO | 0.4797 | -0.0643 / -0.0804 / 0.0160 | -1.50 | 14056 | 52.82 |
| 44 | Ellipsoid-GRPO | 0.5359 | -0.0185 / -0.0256 / 0.0071 | -1.75 | 14056 | 93.86 |

The mild archive supplies final seed metrics and deltas. It omits separate acquisition baselines, per-step sampler records and scheduled checkpoints. Its endpoint decomposition and seed aggregates are checkable. A trajectory reconstruction is unavailable.

## Same-input projector A/B


| Group | Cases | JVP ms | Newton ms | Speedup | Feasible J/N (counts) | Preserved Newton | Bisections used |
|---|---|---|---|---|---|---|---|
| untriggered_all | 3 | 114.20 | 114.86 | 0.9942 | 3/3 | 1.00000 | 0 |
| triggered_real_grpo | 6 | 2792.94 | 573.12 | 4.8732 | 3/6 | 0.99423 | 1 |
| triggered_synthetic | 4 | 2503.05 | 1511.95 | 1.6555 | 3/4 | 0.11637 | 4 |
| triggered_all | 10 | 2676.99 | 948.65 | 2.8219 | 6/10 | 0.64308 | 5 |
| all_cases | 13 | 2085.57 | 756.24 | 2.7578 | 9/13 | 0.72545 | 5 |


| Case | Proposed c | Post c J/N | Last SQP iter | Bisection fraction | J/N ms | Raw cosine |
|---|---|---|---|---|---|---|
| synth_00 | -0.049276 | -0.049276 / -0.049276 | 0 | 1.0 | 115.0 / 113.4 | 1.000180009 |
| synth_01 | -0.103102 | -0.103102 / -0.103102 | 0 | 1.0 | 113.7 / 115.9 | 1.000199559 |
| synth_02 | -0.005312 | -0.005312 / -0.005312 | 0 | 1.0 | 113.9 / 115.3 | 1.000206211 |
| synth_03 | 4.427617 | 0.002146 / -0.037003 | 2 | 0.359375 | 3280.8 / 1480.1 | 0.991563683 |
| synth_04 | 10.990981 | -0.002086 / -0.092216 | 2 | 0.078125 | 3275.8 / 1489.1 | 0.727798064 |
| synth_05 | 17.833651 | -0.071207 / -0.194928 | 2 | 0.03125 | 1728.3 / 1490.8 | 0.694625014 |
| synth_06 | 18.060457 | -0.224596 / -0.023771 | 2 | 0.0 | 1727.3 / 1587.9 | 1.000000000 |
| real_grpo_00 | 0.106725 | 0.001058 / -0.017906 | 1 | 1.0 | 3299.5 / 364.1 | 1.000448623 |
| real_grpo_01 | 0.232399 | -0.010420 / -0.015676 | 1 | 1.0 | 1713.5 / 360.5 | 1.000014140 |
| real_grpo_02 | 0.123924 | -0.005630 / -0.020895 | 1 | 1.0 | 1713.4 / 366.1 | 1.000017662 |
| real_grpo_03 | 0.235669 | -0.000419 / -0.007910 | 1 | 1.0 | 3323.7 / 359.6 | 1.000020458 |
| real_grpo_04 | 0.218518 | 0.000678 / -0.005019 | 1 | 1.0 | 3345.8 / 498.0 | 1.000015902 |
| real_grpo_05 | 0.209348 | 0.000898 / -0.001351 | 2 | 0.96875 | 3361.7 / 1490.5 | 0.999972614 |

All ten triggered cases report convergence on their logged final SQP solve. Across these cases the maxima of primal, dual-negativity, complementarity and stationarity residuals are 1.11e-16, 0, 6.455e-17, 5.627e-07. The primal residual and stationarity have distinct numerical scales. Intermediate QPs and per-trial timings were not retained. The report's 10/10 versus 6/10 uses triggered cases only. Across all 13 cases the counts are 13/13 versus 9/13.
Eight of the 13 raw cosine values exceed one. The largest is on real_grpo_00. The rounded group means near 1.0001–1.0002 understate that maximum. The table preserves raw values. A display or arccos may clamp to [−1,1]. Float64 reconstruction requires the displacement vectors, which the JSON omits. The harness can inject contrast in cold AdamW capture batches and does not log that branch by case. The six cases test paired proposals. Their timings do not establish natural BoolQ trigger frequencies.

## Audit coverage and limits

Two independent stress replays covered 12 baseline records, 72 post-baseline evaluations and 720 consecutive rollout records (360 per version). Per-step integer totals, cumulative rates, trigger counts, prefix summaries and full-vocabulary decompositions were checked against their component records. Exact reward was reconstructed as (9 correct + valid)/(10 N). Historical evaluation counts were uniquely recoverable from the rates and N on the integer grid. Both first-crossing steps and the inclusive 0.03 match decision were compared to stored-float decisions for both targets, all seeds and both versions. No crossing or match flips occurred.
Maximum observed errors: CE decomposition across GRPO task evaluations 1.03e-06 nats, SFT matrix cells 5.39e-07 nats, exact versus stored evaluation reward 2.19e-08, exact versus stored training reward 4.77e-08. Independent reductions used a 1e−5-nat tolerance for sums from separate float32 loss passes, 1e−7 for float32 reward aggregation, and 1e−10 for double-precision aggregate arithmetic. Integer identities were checked exactly.
The frozen v1.1 report's receiver-side arithmetic is reproducible. No archive contains individual model outputs, sampled group reward vectors, model checkpoints, paired weight hashes, serialized witnesses or kernel profiles. Counts can be cross-checked but cannot be rescored from text. Timing and byte-size fields can be aggregated but cannot be remeasured from these JSONs. Different post-SFT baselines, objective fixes, reduced payloads and cross-session timing variation prevent attributing cross-version end-to-end changes solely to the new projector.
