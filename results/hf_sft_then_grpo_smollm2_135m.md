# Continual SFT -> Reference-Free Ellipsoid-GRPO (HuggingFaceTB/SmolLM2-135M)

- **Pipeline:** SFT (`sst2` -> `ag_news`) -> GRPO (`boolq`, `beta_KL = 0`)
- **Seeds:** [42, 43, 44] | **SFT Steps:** 30 (`lr=0.0003`) | **GRPO Steps:** 25 (`lr=0.0002`, `G=4`, `epochs=2`)
- **MIZPAH:** `d_k=16`, `V_k=minimal`, `eps_k=0.35`, `r_tan=12`

| Method | SST-2 Acc | AG News Acc | Avg Prior Forget | Prior CE Delta | BoolQ Acc | BoolQ Reward | Reward Delta | Memory / Task |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unconstrained-GRPO** | 68.3 +/- 11.8% | 52.7 +/- 13.8% | +3.1 +/- 5.9% | +2.170 +/- 2.408 | 49.8 +/- 0.3% | **0.531 +/- 0.049** | +0.275 +/- 0.151 | 0 B |
| **Ellipsoid-GRPO** | 72.0 +/- 3.9% | 66.7 +/- 7.4% | -5.8 +/- 7.0% | -0.113 +/- 0.190 | 50.2 +/- 0.3% | **0.545 +/- 0.071** | +0.289 +/- 0.175 | 7.73 KB |
