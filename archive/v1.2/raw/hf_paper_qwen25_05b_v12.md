# Continual LLM Benchmark (Qwen/Qwen2.5-0.5B)

- **Tasks:** `sst2` -> `ag_news` -> `boolq` (shared `Answer:` cue)
- **Precision:** `base_dtype=fp32` (`lora=fp32`), `tf32=True`
- **Seeds:** [42, 43, 44] | **Steps/Task:** 30 | **Batch Size:** 8 | **LR:** 0.0003
- **MIZPAH Config:** `d_k=16`, `V_k=minimal`, `eps_k=0.5`, `r_tan=12`, `max_jvp_iters=2`
- **CE Decomposition:** `Avg CE Delta = Avg Verb NLL Delta + Avg Tail Comp Delta`, where `Tail Comp = softplus(z_tail - z_{V_k}) = -log p(V_k | x)`

| Method | SST-2 Acc | AG News Acc | BoolQ Acc | Avg Acc | Avg Forget | Avg CE Delta | Avg Verb NLL Delta | Avg Tail Comp Delta | Memory / Task |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SEQ-LoRA** | 89.3 +/- 0.8% | 81.8 +/- 3.3% | 61.8 +/- 6.6% | **77.7 +/- 2.7%** | +1.2 +/- 1.6% | +1.210 +/- 0.216 | +0.066 +/- 0.037 | +1.144 +/- 0.196 | 0 B |
| **O-LoRA** | 87.8 +/- 0.6% | 73.5 +/- 11.5% | 60.2 +/- 6.2% | **73.8 +/- 3.0%** | +6.6 +/- 6.8% | +1.588 +/- 0.416 | +0.101 +/- 0.114 | +1.487 +/- 0.527 | 2.62 MB |
| **ER-IsoByte** | 89.5 +/- 0.0% | 80.2 +/- 3.3% | 60.8 +/- 5.4% | **76.8 +/- 1.5%** | +1.6 +/- 1.4% | +0.123 +/- 0.074 | +0.118 +/- 0.060 | +0.004 +/- 0.014 | 7.31 KB |
| **MIZPAH-NL-LORA** | 87.8 +/- 2.9% | 85.5 +/- 2.2% | 61.3 +/- 6.7% | **78.2 +/- 0.6%** | +0.2 +/- 3.2% | +0.071 +/- 0.045 | +0.030 +/- 0.033 | +0.042 +/- 0.013 | 7.71 KB |
