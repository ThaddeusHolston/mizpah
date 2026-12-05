# Continual LLM Benchmark (HuggingFaceTB/SmolLM2-135M)

- **Tasks:** `sst2` -> `ag_news` -> `boolq` (shared `Answer:` cue)
- **Seeds:** [42, 43, 44] | **Steps/Task:** 30 | **Batch Size:** 8 | **LR:** 0.0003
- **MIZPAH Config:** `d_k=16`, `V_k=minimal`, `eps_k=0.5`, `r_tan=12`, `max_jvp_iters=2`

| Method | SST-2 Acc | AG News Acc | BoolQ Acc | Avg Acc | Avg Forget | Avg CE Delta | Avg Verb NLL Delta | Memory / Task |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SEQ-LoRA** | 65.7 +/- 5.0% | 43.7 +/- 13.0% | 54.5 +/- 7.4% | **54.6 +/- 1.1%** | +21.2 +/- 2.8% | +3.914 +/- 1.105 | +0.376 +/- 0.139 | 0 B |
| **O-LoRA** | 67.8 +/- 2.1% | 62.7 +/- 2.0% | 54.0 +/- 6.7% | **61.5 +/- 2.7%** | +9.9 +/- 1.8% | +1.539 +/- 0.084 | +0.132 +/- 0.026 | 2.11 MB |
| **ER-IsoByte** | 73.8 +/- 10.5% | 67.2 +/- 11.8% | 55.0 +/- 3.3% | **65.3 +/- 6.8%** | +1.2 +/- 7.4% | +0.215 +/- 0.126 | +0.023 +/- 0.126 | 7.62 KB |
| **MIZPAH-NL-LORA** | 72.5 +/- 2.5% | 71.8 +/- 5.3% | 51.5 +/- 3.1% | **65.3 +/- 1.2%** | +0.3 +/- 6.9% | +0.667 +/- 0.076 | -0.005 +/- 0.100 | 7.73 KB |
