# Mizpah

**Iso-Memory Continual Learning via the Dual-Probe Canonical Observer Theorem**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-green.svg)](https://github.com/ThaddeusHolston/mizpah/releases/tag/v1.0.0)

**[Read the Paper (PDF)](paper/mizpah_paper.pdf)**

**Mizpah** is a geometric continual learning framework that compresses each past task into a byte-matched set of MaxVol dual probes and whitened validation-gradient curvature statistics, bounding future forgetting by membership in a convex, slack-relaxed **Backward-Transfer Ellipsoid**.

This repository contains the official PyTorch implementation, deterministic CPU invariant test suite, and locked NVIDIA Tesla T4 GPU benchmark notebooks (`v4` and `v4.2`) under a strict **64 KB/task iso-memory cap** and **optimizer parity**:

- **`Mizpah` (Linear Exact Regime):** Zero-sync GPU-vectorized, Fenchel-dual warm-started Dykstra ellipsoid projection. Under the identifiability condition $r_k \le d_k$ on Split-CIFAR-100 (frozen ResNet-18), truncation residual vanishes ($\tau_k = 0.0000$), forgetting drops to **0.11%**, and the analytical validation bound reaches **60.37% non-vacuous tightness**.
- **`Mizpah-NL` & `Mizpah-NL+WN` (Nonlinear Output-Space Regime):** Norm-form Rockafellar–Wets Augmented Lagrangian optimization with Dual-Gradient Ratio Clipping and zero-byte inference-only $\ell_2$ Weight-Normalized Readout (`+WN`) to eliminate primacy-bias norm compression. Matches repaired post-step-delta GPM on 10-task Permuted-MNIST under both SGD (**79.97%**) and Adam (**88.62%**, with **30% lower forgetting**), and reaches **46.26% CIL / 79.51% TIL** on 8-task Split-CIFAR-100 MLP.
- **`Mizpah-JVP` (Tangent-Space LoRA Regime):** Vectorized `vmap` + `jvp` Universal-LoRA continual adaptation.

---

## Key Highlights

- **Non-Vacuous Forgetting Bounds ($r_k \le d_k$ Identifiability):** When the subspace rank $r_k$ is matched to the compressed dual-probe count $d_k$ ($\tau_k = 0.0000$), Mizpah achieves **100.0% ellipsoid satisfaction**, **0.11% forgetting**, and **60.37% analytical validation-bound tightness** across 8 real ResNet-18 Split-CIFAR-100 tasks.
- **Nonlinear Output-Space Constraints (`Mizpah-NL`):** Eliminates the linear rank cap by enforcing Rockafellar–Wets Augmented Lagrangian ellipsoid constraints directly in probe output space with zero-sync Dual-Gradient Ratio Clipping.
- **Zero-Byte, Task-ID-Free Weight-Normalized Readout (`+WN`):** Corrects primacy bias induced by cumulative ellipsoid constraints at inference time without modifying the constrained parameters $\mathbf{C} \in \bigcap_k \mathcal{E}_k$ (evaluated symmetrically on both Mizpah and GPM).
- **Strict Byte-Matched & Optimizer-Parity Evaluation:** All episodic methods are strictly capped at `64.0 KB/task` (with one-time pre-task shared prior `Prior1x` accounted separately), evaluated under both **Plain SGD** and **Fair Post-Step-Delta Adam** parity, with zero-leakage internal validation tuning (`X_test` is never touched during hyperparameter selection).

---

## Repository Structure

```text
mizpah/
├── dpcocl_core.py                                     # Zero-sync GPU Dykstra, compressed dual probes, Exact/NL/JVP learners
├── benchmark_dpcocl.py                                # Iso-memory & optimizer-parity benchmark suite + ablations A-E
├── trace_lora_jvp.py                                  # Vectorized torch.func.vmap + jvp Universal-LoRA learner for LLMs
├── tests/
│   └── test_invariants.py                             # 7 deterministic theorem & fairness invariant tests (pytest)
├── notebooks/
│   ├── DP_COCL_Theorem_Colab_Benchmark_v4.ipynb       # Permuted-MNIST (SGD & Adam), Ablations A-E, Concept Drift
│   ├── DP_COCL_Theorem_Colab_Benchmark_v4_2.ipynb     # Split-CIFAR-100 Linear (tau_k=0) & 2-Layer MLP (4-task val)
│   ├── DP_COCL_Theorem_Colab_Benchmark_v3.ipynb       # Earlier benchmark version
│   ├── DP_COCL_Theorem_Colab_Benchmark_v2.ipynb       # Earlier benchmark version
│   └── DP_COCL_Theorem_Colab_Benchmark.ipynb          # Initial benchmark version
├── paper/
│   └── mizpah_paper.pdf
├── requirements.txt
├── .gitignore
├── LICENSE
├── CITATION.cff
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify All 7 Deterministic Theorem & Fairness Invariants

```bash
pytest -v tests/test_invariants.py
```

This verifies:

1. Softmax cross-entropy Lipschitz ($L \le \sqrt{2}$) and smoothness ($\beta \le 0.5$) constants across $C \in \{2, 5, 10, 50\}$.
2. MaxVol probe selection stability ($|\alpha_j(x)| \le 1 + \epsilon$) and exact reconstruction.
3. Truncated SVD whitening on rank-deficient Gram matrices.
4. Zero-sync vectorized warm-started Dykstra equivalence to cold-start Dykstra (`< 1e-4`).
5. Exact zero forgetting on unseen test inputs when $\tau_k = 0, E_{kT} = 0$ (`< 1e-4` max logit drift).
6. Post-step parameter-delta GPM orthogonality under both plain SGD and Adam (`< 1e-5`).
7. Inference-only `+WN` readout invariance and `Prior1x` vs. `Epis KB` byte accounting.

---

## Locked Tesla T4 GPU Benchmark Results (`64.0 KB/task` Iso-Memory Cap)

### 1. Permuted-MNIST (10-Task 2-Layer MLP, `512-512`)

| Optimizer Parity (Joint MTL)      | Method                 |    ACC     | Forgetting | Epis KB/Task |
| :-------------------------------- | :--------------------- | :--------: | :--------: | :----------: |
| **Plain SGD** (`86.4%`)           | **Mizpah-NL**          |   79.97%   |   3.11%    |    61.08     |
|                                   | GPM (repaired)         | **80.89%** | **1.89%**  |    56.85     |
|                                   | FRCL                   |   79.92%   |   2.86%    |    63.59     |
|                                   | Online-EWC\* (non-iso) |   75.87%   |   7.06%    |    523.21    |
|                                   | SeqFT                  |   72.88%   |   12.78%   |     0.00     |
|                                   | KFAC-EWC\* (non-iso)   |   70.35%   |   5.50%    |    912.76    |
| **Fair Post-Step Adam** (`92.3%`) | **Mizpah-NL**          |   88.62%   | **3.23%**  |    61.08     |
|                                   | GPM (post-step delta)  | **88.75%** |   4.62%    |    53.45     |
|                                   | FRCL                   |   87.40%   |   4.58%    |    63.59     |
|                                   | Online-EWC\* (non-iso) |   83.51%   |   8.88%    |    523.21    |
|                                   | KFAC-EWC\* (non-iso)   |   91.35%   |   1.26%    |    912.76    |

_Bold metric cells mark the best iso-memory ($\le 64.0$ KB/task) result per column within each optimizer regime. \* Non-iso-memory baselines: Fisher and K-FAC curvature storage exceeds the `64.0 KB/task` episodic memory cap._

### 2. Split-CIFAR-100 2-Layer MLP (8 Tasks, Frozen ResNet-18, Plain SGD, 4-Task Val)

_Joint MTL upper bound: `68.3%` CIL._

| Method                 |  CIL ACC   |  TIL ACC   | Forgetting | Epis KB/Task |
| :--------------------- | :--------: | :--------: | :--------: | :----------: |
| **Mizpah-NL+WN**       |   46.26%   |   79.51%   |   42.81%   |    62.44     |
| **Mizpah-NL**          |   43.69%   |   79.65%   |   47.09%   |    62.44     |
| GPM                    | **57.38%** |   77.68%   |   19.24%   |    62.41     |
| GPM+WN                 |   56.98%   |   77.19%   | **16.47%** |    62.41     |
| FRCL                   |   28.93%   |   81.08%   |   60.19%   |    62.77     |
| O-LoRA                 |   24.59%   |   72.15%   |   64.27%   |    28.31     |
| Online-EWC\* (non-iso) |   21.59%   |   87.10%   |   75.50%   |    148.33    |
| KFAC-EWC\* (non-iso)   |   21.55%   |   81.93%   |   68.64%   |    270.04    |
| SeqFT                  |   13.94%   | **86.74%** |   85.40%   |     0.00     |
| Seq-LoRA               |   10.61%   |   71.86%   |   81.07%   |    34.50     |

_Bold metric cells mark the best iso-memory ($\le 64.0$ KB/task) result per column. \* Non-iso-memory baselines: Fisher and K-FAC curvature storage exceeds the `64.0 KB/task` episodic memory cap._

### 3. Empirical Verification of the $r_k \le d_k$ Identifiability Law (Split-CIFAR-100 Linear)

| Regime            |    Subspace vs. Probes    | Mean $\tau_k$ | Ellipsoid Sat | $U_{\text{val}}$ Tightness | Forgetting |  TIL ACC   | CIL ACC (Raw / `+WN`) |
| :---------------- | :-----------------------: | :-----------: | :-----------: | :------------------------: | :--------: | :--------: | :-------------------: |
| **v4.2 (Exact)**  | $r_{\max}=54 \le d_k=54$  |  **0.0000**   |  **100.0%**   |    **0.6037** (`+9.73`)    | **0.11%**  | **71.35%** |    13.59% / 16.25%    |
| **v3 (Balanced)** |  $r_{\max}=64 > d_k=45$   |    1.1192     |  **100.0%**   |    0.0007 (`+2,724.5`)     |   12.41%   |   58.65%   |    **37.98%** / —     |
| **v4 (Under-ID)** | $r_{\max}=160 \gg d_k=39$ |    20.7320    |     96.4%     |     0.0003 (`+11,942`)     |   14.04%   |   62.64%   |    29.60% / 33.69%    |

### 4. Mechanism Ablations A–E & Concept Drift (Real ResNet-18 CIFAR-100)

- **Ablation D ($N$-Observer Concentration):** Empirical log-log slope = **`-1.0983`** (confirming the $O(1/N)$ theoretical rate).
- **Ablation B (Constraint Geometry):** `ellipsoid` (`-0.0913` BWT) outperforms `equality` (`-0.0933` BWT) and reduces forgetting **2.5×** vs. `l2_penalty` (`-0.2307` BWT).
- **Ablation C (OOD Expansion):** `expand:True` cuts intransigence more than in half (`0.2030` vs. `0.4808`).
- **Ablation E (Shared-Domain Tangent JVP vs. NL):** Both achieve **`100.0%` ACC** and **`0.00%` BWT**.
- **Concept Drift ($\epsilon_k \in [0, 4.0]$):** Clean monotonic crossover—Task 1 plasticity rises from `57.7%` to `64.8%` while Task 0 stability smoothly trades from `63.2%` to `60.8%`.

---

## Reproducing Experiments from CLI

```bash
# 1. Split-CIFAR-100 Linear (Exact Identifiability: r_max=54 <= d_k=54, tau_k=0)
python benchmark_dpcocl.py --mode main --benchmark split_cifar100 --arch linear \
    --optimizer sgd --lr 0.05 --tune_baselines --val_tasks 4 --backbone resnet18 \
    --num_tasks 8 --aux_classes 20 --prior_observers 10 --max_subspace 54 --prior_rank 44 \
    --cil_calib both --memory_budget_kb 64.0 --slack_eps 0.02 --project_every 4 --epochs 12

# 2. Split-CIFAR-100 2-Layer MLP (Symmetric 4-Task Val + tr_lam=1e-3 + +WN)
python benchmark_dpcocl.py --mode main --benchmark split_cifar100 --arch mlp \
    --optimizer sgd --lr 0.05 --tune_baselines --val_tasks 4 --trust_region_lambda 1e-3 \
    --backbone resnet18 --num_tasks 8 --aux_classes 20 --prior_observers 10 \
    --cil_calib both --memory_budget_kb 64.0 --slack_eps 0.02 --epochs 12

# 3. Permuted-MNIST (Plain SGD Parity)
python benchmark_dpcocl.py --mode main --benchmark permuted_mnist --optimizer sgd --lr 0.02 \
    --tune_baselines --num_tasks 10 --memory_budget_kb 64.0 --slack_eps 0.02 --epochs 8 \
    --max_train_per_task 3000 --max_test_per_task 1000

# 4. Permuted-MNIST (Fair Post-Step-Delta Adam Parity)
python benchmark_dpcocl.py --mode main --benchmark permuted_mnist --optimizer adam --lr 0.001 \
    --tune_baselines --num_tasks 10 --memory_budget_kb 64.0 --slack_eps 0.02 --epochs 5 \
    --max_train_per_task 3000 --max_test_per_task 1000

# 5. Ablations A-E & Concept Drift Sweep
python benchmark_dpcocl.py --mode ablations --benchmark split_cifar100 --backbone resnet18 --num_tasks 4
python benchmark_dpcocl.py --mode concept_drift --benchmark split_cifar100 --backbone resnet18 --num_tasks 4

# 6. Universal-LoRA Tangent-Space JVP Dry Run (CPU)
python trace_lora_jvp.py --dry_run_tiny
```

_(Append `--synthetic` to commands 1–5 for a fast CPU-only smoke test.)_

---

## Citation

If you use this codebase, benchmark suite, or paper in your research, please cite:

```bibtex
@software{holston2026mizpah,
  author  = {Holston, Thaddeus},
  title   = {Mizpah: Iso-Memory Continual Learning via the Dual-Probe Canonical Observer Theorem},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/ThaddeusHolston/mizpah}
}
```

---

## Acknowledgments

I am deeply grateful to God, who is Jesus Christ, the King of Kings and Lord of Lords, for His providence, guidance, and grace throughout the development of this research. _Soli Deo Gloria._

> "And Mizpah; for he said, The LORD watch between me and thee, when we are absent one from another." — **Genesis 31:49 (KJV)**

> "This heap be witness, and this pillar be witness, that I will not pass over this heap to thee, and that thou shalt not pass over this heap and this pillar unto me, for harm." — **Genesis 31:52 (KJV)**

> "That if thou shalt confess with thy mouth the Lord Jesus, and shalt believe in thine heart that God hath raised him from the dead, thou shalt be saved." — **Romans 10:9 (KJV)**

> "For God so loved the world, that he gave his only begotten Son, that whosoever believeth in him should not perish, but have everlasting life." — **John 3:16 (KJV)**

<details>
<summary><strong>1 Corinthians 15 (KJV)</strong> — Click to expand</summary>

> <sup>1</sup> Moreover, brethren, I declare unto you the gospel which I preached unto you, which also ye have received, and wherein ye stand; <sup>2</sup> by which also ye are saved, if ye keep in memory what I preached unto you, unless ye have believed in vain. <sup>3</sup> For I delivered unto you first of all that which I also received, how that Christ died for our sins according to the scriptures; <sup>4</sup> and that he was buried, and that he rose again the third day according to the scriptures: <sup>5</sup> and that he was seen of Cephas, then of the twelve: <sup>6</sup> after that, he was seen of above five hundred brethren at once; of whom the greater part remain unto this present, but some are fallen asleep. <sup>7</sup> After that, he was seen of James; then of all the apostles. <sup>8</sup> And last of all he was seen of me also, as of one born out of due time. <sup>9</sup> For I am the least of the apostles, that am not meet to be called an apostle, because I persecuted the church of God. <sup>10</sup> But by the grace of God I am what I am: and his grace which was bestowed upon me was not in vain; but I laboured more abundantly than they all: yet not I, but the grace of God which was with me. <sup>11</sup> Therefore whether it were I or they, so we preach, and so ye believed.
>
> <sup>12</sup> Now if Christ be preached that he rose from the dead, how say some among you that there is no resurrection of the dead? <sup>13</sup> But if there be no resurrection of the dead, then is Christ not risen: <sup>14</sup> and if Christ be not risen, then is our preaching vain, and your faith is also vain. <sup>15</sup> Yea, and we are found false witnesses of God; because we have testified of God that he raised up Christ: whom he raised not up, if so be that the dead rise not. <sup>16</sup> For if the dead rise not, then is not Christ raised: <sup>17</sup> and if Christ be not raised, your faith is vain; ye are yet in your sins. <sup>18</sup> Then they also which are fallen asleep in Christ are perished. <sup>19</sup> If in this life only we have hope in Christ, we are of all men most miserable.
>
> <sup>20</sup> But now is Christ risen from the dead, and become the firstfruits of them that slept. <sup>21</sup> For since by man came death, by man came also the resurrection of the dead. <sup>22</sup> For as in Adam all die, even so in Christ shall all be made alive. <sup>23</sup> But every man in his own order: Christ the firstfruits; afterward they that are Christ's at his coming. <sup>24</sup> Then cometh the end, when he shall have delivered up the kingdom to God, even the Father; when he shall have put down all rule and all authority and power. <sup>25</sup> For he must reign, till he hath put all enemies under his feet. <sup>26</sup> The last enemy that shall be destroyed is death. <sup>27</sup> For he hath put all things under his feet. But when he saith all things are put under him, it is manifest that he is excepted, which did put all things under him. <sup>28</sup> And when all things shall be subdued unto him, then shall the Son also himself be subject unto him that put all things under him, that God may be all in all.
>
> <sup>29</sup> Else what shall they do which are baptized for the dead, if the dead rise not at all? why are they then baptized for the dead? <sup>30</sup> And why stand we in jeopardy every hour? <sup>31</sup> I protest by your rejoicing which I have in Christ Jesus our Lord, I die daily. <sup>32</sup> If after the manner of men I have fought with beasts at Ephesus, what advantageth it me, if the dead rise not? let us eat and drink; for to morrow we die. <sup>33</sup> Be not deceived: evil communications corrupt good manners. <sup>34</sup> Awake to righteousness, and sin not; for some have not the knowledge of God: I speak this to your shame.
>
> <sup>35</sup> But some man will say, How are the dead raised up? and with what body do they come? <sup>36</sup> Thou fool, that which thou sowest is not quickened, except it die: <sup>37</sup> and that which thou sowest, thou sowest not that body that shall be, but bare grain, it may chance of wheat, or of some other grain: <sup>38</sup> but God giveth it a body as it hath pleased him, and to every seed his own body. <sup>39</sup> All flesh is not the same flesh: but there is one kind of flesh of men, another flesh of beasts, another of fishes, and another of birds. <sup>40</sup> There are also celestial bodies, and bodies terrestrial: but the glory of the celestial is one, and the glory of the terrestrial is another. <sup>41</sup> There is one glory of the sun, and another glory of the moon, and another glory of the stars: for one star differeth from another star in glory. <sup>42</sup> So also is the resurrection of the dead. It is sown in corruption; it is raised in incorruption: <sup>43</sup> it is sown in dishonour; it is raised in glory: <sup>44</sup> it is sown in weakness; it is raised in power: <sup>45</sup> it is sown a natural body; it is raised a spiritual body. There is a natural body, and there is a spiritual body. <sup>46</sup> Howbeit that was not first which is spiritual, but that which is natural; and afterward that which is spiritual. <sup>47</sup> The first man is of the earth, earthy: the second man is the Lord from heaven. <sup>48</sup> As is the earthy, such are they also that are earthy: and as is the heavenly, such are they also that are heavenly. <sup>49</sup> And as we have borne the image of the earthy, we shall also bear the image of the heavenly. <sup>50</sup> Now this I say, brethren, that flesh and blood cannot inherit the kingdom of God; neither doth corruption inherit incorruption. <sup>51</sup> Behold, I shew you a mystery; We shall not all sleep, but we shall all be changed, <sup>52</sup> in a moment, in the twinkling of an eye, at the last trump: for the trumpet shall sound, and the dead shall be raised incorruptible, and we shall be changed. <sup>53</sup> For this corruptible must put on incorruption, and this mortal must put on immortality. <sup>54</sup> So when this corruptible shall have put on incorruption, and this mortal shall have put on immortality, then shall be brought to pass the saying that is written, Death is swallowed up in victory. <sup>55</sup> O death, where is thy sting? O grave, where is thy victory? <sup>56</sup> The sting of death is sin; and the strength of sin is the law. <sup>57</sup> But thanks be to God, which giveth us the victory through our Lord Jesus Christ. <sup>58</sup> Therefore, my beloved brethren, be ye stedfast, unmoveable, always abounding in the work of the Lord, forasmuch as ye know that your labour is not in vain in the Lord. — **1 Corinthians 15 (KJV)**

</details>

---

## Transparency & License

This codebase and benchmark suite were developed through an iterative, human-directed, AI-assisted research workflow, with all theoretical invariants and empirical claims independently verified via deterministic unit tests and reproducible Tesla T4 GPU runs.

Released under the **MIT License**. See [LICENSE](LICENSE) for details.
