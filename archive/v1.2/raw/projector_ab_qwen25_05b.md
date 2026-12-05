# Same-Input Projector A/B: `tangent_jvp` (v1.1) vs. `newton_dykstra` (v1.2) (Qwen/Qwen2.5-0.5B)

- **Device / SDPA:** `{'device_type': 'cuda', 'device_name': 'NVIDIA A100-SXM4-80GB', 'flash_sdp_enabled': True, 'mem_efficient_sdp_enabled': True, 'math_sdp_enabled': True, 'cudnn_sdp_enabled': True}` | **Precision:** `base_dtype=fp32`, `tf32=True` | **Seed:** `42` | **Repeats:** `3` (alternating arm order)
- **Witnesses:** `sst2` (5,472 B), `ag_news` (8,744 B)
- **Cold Witness Setup (excluded from steady-state timings):** `tangent_jvp=1.86 ms` (includes `tail_ids`), `newton_dykstra=0.97 ms`
- **Tail Path Documentation:** Both arms share causal-trimmed probes and `|V_k|`-column `index_fill` for pre/post checks; only legacy `tangent_jvp`'s `vmap(jvp)` closure retains `tail_ids.index_select` under `SDPBackend.MATH`.

## 1. Steady-State Timing, Delta VRAM, Feasibility & Preserved-Step Summary

| Regime | N | Trig Agree | JVP/ND Feas | ND Bisect | JVP Time | ND Time | Speedup | JVP/ND ΔVRAM (Peak) | Preserved Frac (J/N) | Cos |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|
| **Untriggered (All)** | 3 | 3/3 | 3/3 of 3 | 0/3 | 114.2 ms | 114.9 ms | **1.0×** | 121 (2941) / 121 (2941) MB | 1.000 / 1.000 | 1.0002 |
| **Triggered (Synthetic)** | 4 | 4/4 | 3/4 of 4 | 4/4 | 2503.1 ms | 1512.0 ms | **1.7×** | 3512 (6332) / 3512 (6332) MB | 0.106 / 0.116 | 0.8535 |
| **Triggered (Real GRPO/AdamW)** | 6 | 6/6 | 3/6 of 6 | 1/6 | 2792.9 ms | 573.1 ms | **4.9×** | 3529 (6365) / 3512 (6349) MB | 0.999 / 0.994 | 1.0001 |
| **Triggered (All)** | 10 | 10/10 | 6/10 of 10 | 5/10 | 2677.0 ms | 948.7 ms | **2.8×** | 3529 (6365) / 3512 (6349) MB | 0.642 / 0.643 | 0.9414 |

- **Half-Space QP Convergence & Max KKT Residuals (triggered):** `10/10` converged; primal feas `1.11e-16`, comp `6.45e-17`, stationarity (fp32 cast) `5.63e-07`.

## 2. Per-Update Breakdown (Safeguard, Rank, Curvature & Timing)

| Case | Suite | `c_prop` | JVP Rank | ND Pre-BT `c` | BT Frac | `c_post` (J/N) | Preserved (J/N) | `||h_perp||^2` | Time JVP / ND | Speedup |
|---|---|---:|---|---:|---:|---|---|---:|---|---:|
| synth_00 | synthetic_sweep | -0.0493 | — | -0.04928 | 1.000 | -0.04928 / -0.04928 | 1.000 / 1.000 | — | 115.0 / 113.4 ms | **1.0×** |
| synth_01 | synthetic_sweep | -0.1031 | — | -0.10310 | 1.000 | -0.10310 / -0.10310 | 1.000 / 1.000 | — | 113.7 / 115.9 ms | **1.0×** |
| synth_02 | synthetic_sweep | -0.0053 | — | -0.00531 | 1.000 | -0.00531 / -0.00531 | 1.000 / 1.000 | — | 113.9 / 115.3 ms | **1.0×** |
| synth_03 | synthetic_sweep | +4.4276 | 4/5 | +2.31949 | 0.359* | +0.00215 / -0.03700 | 0.307 / 0.356 | 1.13e+01 | 3280.8 / 1480.1 ms | **2.2×** |
| synth_04 | synthetic_sweep | +10.9910 | 3/5 | +8.27167 | 0.078* | -0.00209 / -0.09222 | 0.072 / 0.078 | 1.93e+01 | 3275.8 / 1489.1 ms | **2.2×** |
| synth_05 | synthetic_sweep | +17.8337 | 3/5 | +13.71967 | 0.031* | -0.07121 / -0.19493 | 0.034 / 0.031 | 2.91e+01 | 1728.3 / 1490.8 ms | **1.2×** |
| synth_06 | synthetic_sweep | +18.0605 | 3/5 | +13.40759 | 0.000* | -0.22460 / -0.02377 | 0.012 / 0.000 | 2.64e+02 | 1727.3 / 1587.9 ms | **1.1×** |
| real_grpo_00 | real_grpo_adamw | +0.1067 | 4/5 | -0.01791 | 1.000 | +0.00106 / -0.01791 | 1.000 / 1.000 | 1.09e-02 | 3299.5 / 364.1 ms | **9.1×** |
| real_grpo_01 | real_grpo_adamw | +0.2324 | 5/6 | -0.01568 | 1.000 | -0.01042 / -0.01568 | 1.000 / 1.000 | 1.34e-02 | 1713.5 / 360.5 ms | **4.8×** |
| real_grpo_02 | real_grpo_adamw | +0.1239 | 6/7 | -0.02089 | 1.000 | -0.00563 / -0.02089 | 1.000 / 1.000 | 1.01e-02 | 1713.4 / 366.1 ms | **4.7×** |
| real_grpo_03 | real_grpo_adamw | +0.2357 | 7/8 | -0.00791 | 1.000 | -0.00042 / -0.00791 | 1.000 / 1.000 | 3.59e-02 | 3323.7 / 359.6 ms | **9.2×** |
| real_grpo_04 | real_grpo_adamw | +0.2185 | 8/9 | -0.00502 | 1.000 | +0.00068 / -0.00502 | 0.999 / 0.999 | 4.02e-02 | 3345.8 / 498.0 ms | **6.7×** |
| real_grpo_05 | real_grpo_adamw | +0.2093 | 9/9 | +0.00136 | 0.969* | +0.00090 / -0.00135 | 0.999 / 0.967 | 3.12e-03 | 3361.7 / 1490.5 ms | **2.3×** |
