# MIZPAH-NL-LORA & Ellipsoid-GRPO (v1.2): Results, LaTeX Tables, and Discussion

> **Provenance & Audit Basis:** All numbers below are taken verbatim from the frozen Qwen2.5-0.5B v1.2 archive (`NVIDIA A100-SXM4-80GB`, `fp32`, active `TF32`, `33/33` CPU regression tests passing). The `beta_ent > 0` runs and manifest embed Git commit `07dda8a4db8e189b5d7ac5a00e65ad1d7542861a`; the `beta_ent = 0`, 4-way SFT, and Projector A/B runs are author-attributed to pinned commit `69a2a7c3330dfb17ad5803a4a1c20090236177bc` and share bit-identical step-0 baselines across columns.

---

## 1. Experimental Results

### 1.1 Continual Supervised Fine-Tuning (SFT)

We first evaluate MIZPAH-NL-LORA against sequential LoRA (`SEQ-LoRA`), orthogonal subspace LoRA (`O-LoRA`), and iso-byte experience replay (`ER-IsoByte`) on a three-task continual SFT sequence (`SST-2` $\to$ `AG News` $\to$ `BoolQ`) using `Qwen/Qwen2.5-0.5B` across three seeds (`42, 43, 44`). Accuracy is measured via verbalizer argmax, and cross-entropy (CE) drift is decomposed exactly into within-verbalizer NLL drift and open-vocabulary tail-competition drift, $\operatorname{softplus}(z_{\text{tail}} - z_{V_k}) = -\log p(V_k \mid x)$.

As shown in **Table 1**, MIZPAH-NL-LORA (v1.2) ranks first across all three primary retention and utility metrics at **`7.71 KiB/task`**: it achieves the highest final average accuracy (**`78.22 ± 0.59%`**, outperforming `ER-IsoByte` on every seed), the lowest average forgetting (**`+0.25 pp`**), and the lowest prior-task CE drift (**`+0.0713` nats**, a `94.1%` reduction relative to `SEQ-LoRA`'s `+1.2104` nats). Notably, `94.5%` of `SEQ-LoRA`'s CE drift (`+1.1441` of `+1.2104` nats) and `93.7%` of `O-LoRA`'s CE drift (`+1.4874` of `+1.5881` nats) stem from tail competition rather than within-verbalizer ranking errors. MIZPAH suppresses this channel with `41.06 s/seed` wall time (`1.60×` `ER-IsoByte`'s `25.71 s/seed`), while `O-LoRA` requires `2,688.00 KiB/task` (`349×` more storage) and still suffers `+6.58 pp` forgetting.

```latex
\begin{table}[t]
\centering
\caption{Four-way continual SFT on \texttt{Qwen/Qwen2.5-0.5B} (\texttt{SST-2} $\to$ \texttt{AG News} $\to$ \texttt{BoolQ}, 3 seeds). Accuracy is verbalizer argmax; memory is the mean of each seed's maximum serialized task payload. \texttt{ER-IsoByte} matches the v1.2 witness byte budget.}
\label{tab:sft_v12}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Method & Avg Acc (\%) $\pm$ SD & Forget (pp) & CE $\Delta$ & Within $\Delta$ & Tail $\Delta$ & KiB/task & Wall (s/seed) \\
\midrule
SEQ-LoRA & $77.67 \pm 2.68$ & $+1.25$ & $+1.2104$ & $+0.0663$ & $+1.1441$ & $0.00$ & $18.66$ \\
O-LoRA & $73.83 \pm 3.00$ & $+6.58$ & $+1.5881$ & $+0.1007$ & $+1.4874$ & $2688.00$ & $19.56$ \\
ER-IsoByte & $76.83 \pm 1.50$ & $+1.58$ & $+0.1228$ & $+0.1184$ & $+0.0043$ & $7.31$ & $25.71$ \\
\textbf{MIZPAH-NL-LORA (v1.2)} & $\mathbf{78.22 \pm 0.59}$ & $\mathbf{+0.25}$ & $\mathbf{+0.0713}$ & $\mathbf{+0.0295}$ & $+0.0417$ & $7.71$ & $41.06$ \\
\bottomrule
\end{tabular}%
}
\end{table}
```

---

### 1.2 Reference-Free Continual GRPO ($\beta_{\text{KL}} = 0$) and $2\times 2$ Entropy Ablation

To isolate cross-task retention from reference-model anchoring during continual reinforcement learning, we evaluate `Qwen/Qwen2.5-0.5B` across `SST-2` SFT $\to$ `AG News` SFT $\to$ 60-step `BoolQ` GRPO with $\beta_{\text{KL}} = 0$ and zero reference policy across three paired seeds (`42, 43, 44`). Starting from identical post-Stage-1 checkpoints and prompt schedules, we compare `Unconstrained-GRPO` against `Ellipsoid-GRPO` (`8.12 KiB/task`) in a $2\times 2$ design crossing prior-task ellipsoid projection with an optional token-level Shannon entropy bonus ($-\beta_{\text{ent}} H(\pi_\theta)$, still with $\beta_{\text{KL}} = 0$).

#### Equal-Step Retention ($\beta_{\text{ent}} = 0$)
At step 60 (**Tables 2–3**), `Unconstrained-GRPO` incurs **`+17.2705` nats** mean prior-task CE drift (`+44.25 pp` forgetting, dropping `SST-2` to `50.83%` and `AG News` to `31.00%`), collapses to `100%` single-label predictions on `BoolQ` across all three seeds (`0/200`, `200/0`, `0/200`), and never reaches `0.60` `BoolQ` reward (`0/3` seeds). In contrast, `Ellipsoid-GRPO` holds step-60 prior CE drift to **`-0.0759` nats** (`-1.75 pp` forgetting; `89.50%` `SST-2`, `84.33%` `AG News`), delivering a **`-17.3463`-nat** paired retention advantage (`-46.00 pp` less forgetting) favorable on all three seeds. Of this paired CE advantage, **`87.93%`** (`-15.2531` nats) arises from suppressing tail competition: unconstrained RL crushes old-verbalizer probability mass by a geometric-mean factor of $e^{-15.2677} \approx 2.34 \times 10^{-7}$, whereas `Ellipsoid-GRPO` preserves it at $e^{-0.0146} \approx 0.9855$. End-to-end wall time is `103.45 s/seed` vs. `56.98 s/seed` (`1.82×` within-run), of which `45.41 s/seed` is directly synchronized feasibility checking and projection across `360/360` verified-feasible inner optimizer updates (`223` triggered projections, `436` active witness backwards).

Crucially, per-seed trajectories demonstrate that the inter-task boundary remains watertight during and after severe intra-task RL instability:
* **Seed 42** peaks at `71.5%` sampled `BoolQ` accuracy (`109 Yes / 91 No`, reward `0.7435`, prior CE drift `+0.0206` nats) at step 20 before collapsing to `200 Yes / 0 No` from steps 30–60, yet terminates with **`-0.0695` nats** prior CE drift.
* **Seed 44** swings through near-collapse at step 40 (`198 Yes / 2 No`), recovers to `64.5%` at step 50 (`81 Yes / 119 No`, reward `0.6805`), and ends at `4 Yes / 194 No / 2 Inv`, yet finishes with **`+0.0050` nats** prior CE drift.
* **Seed 43** ends at `200 Yes / 0 No` with **`-0.1631` nats** prior CE drift.

Under exact rational reward arithmetic, $R = \frac{9C + V}{10N}$ (**Table 4**), `2/3` pairs match at target `0.55` within inclusive tolerance `0.03` (both favoring Ellipsoid, mean `-0.4336` nats), while at `0.60` only `Ellipsoid-GRPO` crosses (`2/3` seeds).

#### Preregistered Right-Column Entropy Ablation ($\beta_{\text{ent}} > 0$)
To test whether inter-task forgetting and intra-task mode collapse are orthogonal without restoring a reference model, we ran a preregistered single-seed gate on Seed 42 (`Ellipsoid-GRPO`, $\beta_{\text{ent}} = 0.01$). At step 60, Seed 42 collapsed to `200 Yes / 0 No / 0 Inv` (`-0.0874` nats prior CE drift), triggering the pre-committed single fallback to $\beta_{\text{ent}} = 0.03$, which was then locked across all three paired seeds.

At $\beta_{\text{ent}} = 0.03$ (**Tables 2–4**, `1.98×` wall time, `55.01 s/seed` synchronized projector+check time, `All Feas = Y`), the ablation yields a sharp, mixed mechanistic verdict:
1. **Entropy alone does not prevent forgetting (Gate 3 passed):** `Unconstrained + Entropy` still incurs `+11.4524` nats prior CE drift (`+41.67 pp` forgetting, `92.27%` tail competition), yielding a `-11.4408`-nat paired CE advantage for `Ellipsoid + Entropy` across all three seeds (`-39.25 pp` less forgetting).
2. **Ellipsoid retention holds even under uniform-noise policy dissolution (Gate 2 passed on CE, narrow miss on forgetting):** `Ellipsoid + Entropy` holds mean prior CE drift to **`+0.0116` nats** (all seeds $\le +0.0512$; forgetting `+2.42 pp` vs. `2.0 pp` criterion). On **Seed 43**, where $\beta_{\text{ent}} = 0.03$ drove both arms from cold-start `0/0/200` to near-uniform noise over all `151,936` tokens (`H0 = 11.8920` unconstrained vs. `11.8854` constrained, within `0.05` nat of $\ln V = 11.9312$) with `0/200` valid answers at every checkpoint, `Unconstrained + Entropy` still lost **`+10.9185` nats** on prior tasks while `Ellipsoid + Entropy` held prior CE drift to **`+0.0017` nats**.
3. **Naive full-vocabulary token entropy fails aggregate stability (Gate 1 failed) for two diagnosed reasons:** Aggregate step-60 `BoolQ` accuracy was `36.83%`. On **Seed 42** (`0.01` gate), mean completion entropy climbed to `5.081` nats while first-token entropy `H0` collapsed to $6.11 \times 10^{-7}$ nat with `200/200` `"Yes"` outputs—implying exact `0.00000` empirical mutual information $I(A; Y)$ and pooled post-token-0 entropy $\ge 6.775$ nats (similarly $\ge 7.949$ nats at `0.03`). On **Seed 43**, full-vocab entropy on zero-contrast groups drove uniform runaway. Only **Seed 44** (which began with non-zero valid answers at step 0) realized the intended regime: `Ellipsoid + Entropy` sustained **`60.5%` (`121/200`)** across steps 50 (`37/163`) and 60 (`93 Yes / 107 No / 0 Inv`, empirical MI `0.02233` nat) at `+0.0512` nats prior CE drift, winning the sole qualifying reward-matched pairs at `0.55` (`-1.0461` nats) and `0.60` (`-2.3871` nats).

```latex
\begin{table}[t]
\centering
\caption{Continual GRPO equal-step endpoints (step 60, \texttt{Qwen/Qwen2.5-0.5B}, $\beta_{\text{KL}} = 0$, 3 seeds). \texttt{BoolQ} accuracy is sampled-answer accuracy; the Seed-42 $\beta_{\text{ent}}=0.01$ gate is excluded from 3-seed means. Synchronized projector+check times are $45.41\text{ s}$ ($\beta_{\text{ent}}=0$) and $55.01\text{ s}$ ($\beta_{\text{ent}}=0.03$).}
\label{tab:grpo_endpoints}
\resizebox{\textwidth}{!}{%
\begin{tabular}{clccccccccc}
\toprule
$\beta_{\text{ent}}$ & Arm & SST-2 / AG (\%) & Forget (pp) & CE $\Delta$ & Within $\Delta$ & Tail $\Delta$ & BoolQ Acc (\%) & BoolQ Rwd & KiB/task & Wall (s) \\
\midrule
$0$ & Unconstrained-GRPO & $50.83 / 31.00$ & $+44.25$ & $+17.2705$ & $+2.0027$ & $+15.2677$ & $50.00$ & $0.5500$ & $0.00$ & $56.98$ \\
$0$ & \textbf{Ellipsoid-GRPO} & $\mathbf{89.50 / 84.33}$ & $\mathbf{-1.75}$ & $\mathbf{-0.0759}$ & $\mathbf{-0.0905}$ & $+0.0146$ & $50.67$ & $0.5557$ & $8.12$ & $103.45$ \\
\midrule
$0.03$ & Unconstrained-GRPO & $61.83 / 25.17$ & $+41.67$ & $+11.4524$ & $+0.8856$ & $+10.5668$ & $33.50$ & $0.3680$ & $0.00$ & $57.26$ \\
$0.03$ & \textbf{Ellipsoid-GRPO} & $\mathbf{83.33 / 82.17}$ & $\mathbf{+2.42}$ & $\mathbf{+0.0116}$ & $\mathbf{-0.0074}$ & $+0.0190$ & $36.83$ & $0.3982$ & $8.12$ & $113.48$ \\
\bottomrule
\end{tabular}%
}
\end{table}
```

```latex
\begin{table}[t]
\centering
\caption{Paired step-60 differences (\texttt{Ellipsoid-GRPO} minus \texttt{Unconstrained-GRPO}) across seeds 42--44.}
\label{tab:grpo_paired}
\begin{tabular}{lcccccc}
\toprule
Series & Seed & CE $\Delta$ & Within $\Delta$ & Tail $\Delta$ & Forget (pp) & Reward $\Delta$ \\
\midrule
$\beta_{\text{ent}}=0$ & 42 & $-17.1187$ & $-2.5329$ & $-14.5858$ & $-50.00$ & $+0.0000$ \\
$\beta_{\text{ent}}=0$ & 43 & $-21.9148$ & $-2.5219$ & $-19.3929$ & $-47.50$ & $+0.0000$ \\
$\beta_{\text{ent}}=0$ & 44 & $-13.0055$ & $-1.2248$ & $-11.7807$ & $-40.50$ & $+0.0170$ \\
\textbf{$\beta_{\text{ent}}=0$} & \textbf{Mean} & $\mathbf{-17.3463}$ & $\mathbf{-2.0932}$ & $\mathbf{-15.2531}$ & $\mathbf{-46.00}$ & $+0.0057$ \\
\midrule
$\beta_{\text{ent}}=0.03$ & 42 & $-11.9767$ & $-0.8988$ & $-11.0780$ & $-43.75$ & $+0.0000$ \\
$\beta_{\text{ent}}=0.03$ & 43 & $-10.9168$ & $-0.4708$ & $-10.4459$ & $-39.50$ & $+0.0000$ \\
$\beta_{\text{ent}}=0.03$ & 44 & $-11.4289$ & $-1.3096$ & $-10.1192$ & $-34.50$ & $+0.0905$ \\
\textbf{$\beta_{\text{ent}}=0.03$} & \textbf{Mean} & $\mathbf{-11.4408}$ & $\mathbf{-0.8931}$ & $\mathbf{-10.5477}$ & $\mathbf{-39.25}$ & $+0.0302$ \\
\bottomrule
\end{tabular}
\end{table}
```

```latex
\begin{table}[t]
\centering
\caption{First-crossing reward-matched retention using exact rational rewards $R = (9C+V)/(10N)$ and exact decimal thresholds/inclusive tolerance ($\le 3/100$).}
\label{tab:grpo_crossings}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Series & Target & Seed & U Step / Rwd & E Step / Rwd & Exact Gap & E$-$U CE / Within / Tail & Matched \\
\midrule
$\beta_{\text{ent}}=0$ & $0.55$ & 42 & $20 / 0.5950$ & $20 / 0.7435$ & $297/2000$ & $-1.3461 / -0.0709 / -1.2752$ & No \\
$\beta_{\text{ent}}=0$ & $0.55$ & 43 & $10 / 0.5500$ & $10 / 0.5500$ & $0$ & $-0.2653 / -0.2505 / -0.0149$ & Yes \\
$\beta_{\text{ent}}=0$ & $0.55$ & 44 & $10 / 0.5860$ & $10 / 0.6040$ & $9/500$ & $-0.6019 / -0.1514 / -0.4505$ & Yes \\
$\beta_{\text{ent}}=0$ & $0.60$ & 42 & --- & $20 / 0.7435$ & --- & --- & No \\
$\beta_{\text{ent}}=0$ & $0.60$ & 43 & --- & --- & --- & --- & No \\
$\beta_{\text{ent}}=0$ & $0.60$ & 44 & --- & $10 / 0.6040$ & --- & --- & No \\
\midrule
$\beta_{\text{ent}}=0.03$ & $0.55$ & 42 & $20 / 0.5500$ & $10 / 0.5850$ & $7/200$ & $-2.4323 / -1.2615 / -1.1707$ & No \\
$\beta_{\text{ent}}=0.03$ & $0.55$ & 43 & --- & --- & --- & --- & No \\
$\beta_{\text{ent}}=0.03$ & $0.55$ & 44 & $10 / 0.5725$ & $10 / 0.5500$ & $9/400$ & $-1.0461 / -0.0715 / -0.9746$ & Yes \\
$\beta_{\text{ent}}=0.03$ & $0.60$ & 42 & --- & $20 / 0.6665$ & --- & --- & No \\
$\beta_{\text{ent}}=0.03$ & $0.60$ & 43 & --- & --- & --- & --- & No \\
$\beta_{\text{ent}}=0.03$ & $0.60$ & 44 & $20 / 0.6210$ & $50 / 0.6445$ & $47/2000$ & $-2.3871 / -0.2840 / -2.1031$ & Yes \\
\bottomrule
\end{tabular}%
}
\end{table}
```

---

### 1.3 Same-Input Projector A/B (`tangent_jvp` vs. `newton_dykstra`)

To isolate projector performance on identical post-SFT witnesses and identical optimizer proposals (excluding cross-session harness differences), we benchmarked v1.1 `tangent_jvp` against v1.2 `newton_dykstra` across 13 paired proposals (`3` untriggered, `6` triggered live GRPO/AdamW proposals, and `4` extreme synthetic jumps; **Table 5**).

On the six triggered live AdamW proposals, `newton_dykstra` achieves a **`4.87×` speedup** (`573.12 ms` vs. `2,792.94 ms`) and **`6/6` strict nonlinear feasibility** ($\le 10^{-4}$) vs. `3/6` for `tangent_jvp` (`10/10` vs. `6/10` across all triggered cases), while requiring Euclidean norm corrections of only `0.72%–4.89%` of the proposed step (`0.99423` mean retained proposal component; `5/6` solved via pure SQP without invoking bisection). Across all `10/10` triggered cases, the logged final local half-space QP solves converged with maximum primal residual `1.11e-16`. *(Note: `8/13` raw float32 step cosines slightly exceeded `1.0` due to un-clamped single-precision arithmetic, peaking at `1.00044862` on `real_grpo_00`; raw values are preserved in the audit archive and clamped to `[-1, 1]` for display.)*

```latex
\begin{table}[t]
\centering
\caption{Same-input projector A/B on \texttt{Qwen/Qwen2.5-0.5B} (\texttt{A100-SXM4-80GB}, 3 alternating repeats). Real AdamW cases reflect a package-level comparison of v1.2 (\texttt{newton\_dykstra} + $2\%$ interior margin + bisection safeguard) against v1.1 (\texttt{tangent\_jvp}); Newton norm corrections on the 6 real cases range from $0.72\%$ to $4.89\%$ of proposal norm.}
\label{tab:projector_ab}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Case Family & $n$ & Tangent (ms) & Newton (ms) & Speedup ($\times$) & Tangent Feas. & Newton Feas. & Newton Retained Comp. \\
\midrule
Untriggered & 3 & $114.20$ & $114.86$ & $0.99$ & $3/3$ & $3/3$ & $1.00000$ \\
Real AdamW (triggered) & 6 & $2792.94$ & $\mathbf{573.12}$ & $\mathbf{4.87}$ & $3/6$ & $\mathbf{6/6}$ & $0.99423$ \\
Synthetic (triggered) & 4 & $2503.05$ & $\mathbf{1511.95}$ & $1.66$ & $3/4$ & $\mathbf{4/4}$ & $0.11637$ \\
All triggered & 10 & $2676.99$ & $\mathbf{948.65}$ & $2.82$ & $6/10$ & $\mathbf{10/10}$ & $0.64308$ \\
\bottomrule
\end{tabular}%
}
\end{table}
```

---

## 2. Discussion & Limitations

**Decoupling Inter-Task Forgetting from Intra-Task RL Collapse.**
Our continual GRPO trajectories under $\beta_{\text{KL}} = 0$ separate two failure modes that standard KL-regularized RLHF/RLVR conflates: *inter-task catastrophic forgetting* (dominated by `87.9%–92.3%` tail competition on prior tasks) and *intra-task RL mode collapse* (entropy decay into degenerate single-label policies on the active task). Live-tail ellipsoid projection seals the inter-task boundary at `~8 KiB/task` and `< 2×` compute—holding prior CE drift near zero even when the active policy implodes to `200/0` (Seed 42) or dissolves into near-uniform vocabulary noise (Seed 43, `beta_ent = 0.03`). Conversely, token-level entropy regularization neither prevents prior-task forgetting (`+11.45` nats unconstrained) nor guarantees task-grounded mutual information $I(A; Y)$ on short-answer RL, where naive sequence-averaged full-vocabulary entropy can be satisfied by unrewarded trailing tokens (`H = 5.08`, `H0 = 6.11e-7`, `MI = 0.00000`).

**Task-Order Asymmetry and Optimization vs. Selection.**
Although `Ellipsoid-GRPO` temporarily unlocks `64.5%–71.5%` `BoolQ` peaks that `Unconstrained-GRPO` never attains, this damping of intra-task collapse is an emergent side effect on continual stages ($t \ge 2$) from intersecting prior-task ellipsoids acting as a partial directional trust region. By construction, it is absent at $t = 1$, and as the task horizon $T$ grows, tightening $\bigcap_{k=1}^{t-1} \mathcal{E}_k$ can trade off against new-task plasticity. We also explicitly separate optimization-level diversity fixes from online best-checkpoint selection: harvesting transient peaks (e.g., step 20 on Seed 42) relies on validation monitoring rather than stabilizing RL dynamics.

**Scope of Causal Claims.**
Three methodological boundaries apply to our v1.2 results:
1. *Package-level projector comparison:* The `6/6` vs. `3/6` feasibility gain in Table 5 reflects the full v1.2 solver package (full-space scalar normals, `2%` interior margin, and 6-step nonlinear bisection) rather than isolating full-space normals alone under matched safeguards.
2. *Measured backward transfer:* The `-0.0759`-nat (`-0.0905` within-verbalizer, `+0.0146` tail) step-60 prior CE improvement is real measured backward transfer, but attributing it causally to the downhill-shifted ellipsoid center $B_k$ requires an anchor-center control at matched parameter movement.
3. *Off-probe compressed-logit residual:* While live-tail compression is exact at every scored probe, $\operatorname{logsumexp}(z_{S^c})$ is nonlinear in the underlying tail logits. Consequently, even with a frozen backbone and exact MaxVol hidden-feature interpolation, off-probe compressed-logit CE can still increase if opposing tail logits cancel at the probes (a 3-token midpoint counterexample yields `+8.90` nats at zero probe change). Exact feature reconstruction therefore does not justify setting the off-probe residual term to zero; it must remain explicitly accounted for and verified on held-out data.

**Scaling Beyond Short-Horizon Classification.**
Discrete token probes bypass the continuous-feature memory crunch observed in classical vision benchmarks (`7.7–8.1 KiB/task` vs. `64 KiB` rank truncation), but three open challenges remain for lifelong foundation models: (i) extending single-position verbalizer witnesses to variable-length open-ended generation (code, math, and tool trajectories), (ii) preventing $O(T)$ feasibility-check latency and fixed-adapter nullspace exhaustion as $T$ scales to hundreds or thousands of tasks, and (iii) testing whether a lagging self-ellipsoid or decision-aligned diversity mechanism can eliminate intra-task RL collapse without reintroducing a frozen reference model.