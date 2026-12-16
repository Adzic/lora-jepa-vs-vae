---
title: "Why Weight-Space Encoders Lose to 15 Lines of SVD — And What Switching From VAE to JEPA Actually Fixes"
thumbnail: https://raw.githubusercontent.com/Adzic/lora-jepa-vs-vae/main/results/figures/fig1_benchmarks_overview.png
---

# Why Weight-Space Encoders Lose to 15 Lines of SVD — And What Switching From VAE to JEPA Actually Fixes

Can a neural network read **another neural network's weights** — without running a single forward pass on text — and tell you what task it was trained on, how its outputs behave, or whether it carries a hidden backdoor?

That is the promise of **weight-space representation learning**. Instead of evaluating an adapter by running prompts through an LLM, you feed the weight matrices themselves into an encoder and get an embedding vector in milliseconds.

Over three pre-registered experiments spanning **260 behaviorally verified `Qwen2.5-0.5B-Instruct` LoRA adapters** (following an earlier out-of-domain tabular audit on [`weightspacelabs/theta#14`](https://github.com/weightspacelabs/theta/issues/14)), I tested that promise under strict experimental controls: pre-registered hypotheses and kill criteria frozen before execution, hard pilot gates, exact $GL(r)$ gauge canonicalization, and exact Frobenius-norm equalization so no method gets credit for spotting trivial learning-rate or update-norm differences.

Every experiment had to beat `<1 second` closed-form CPU linear algebra — not an empty baseline.

### TL;DR

1. **A 3B weight-space VAE pretrained on ~50,000 models (`theta-3B`) has real signal on LoRAs once three subtle precision/scale traps are fixed — but still loses decisively to `<1s` SVD and Gram geometry.** On 40 matched clean vs. backdoored `Qwen2.5-0.5B` LoRAs under Frobenius-norm equalization, primary `Theta-ContextShift (512d, tf32)` reached **`0.719` (unsupervised) and `0.708` (leave-one-trigger-out) ROC-AUC** (best secondary `Theta-Canon-LoRA`: **`0.767`**; random projections: `0.615–0.656`), yet trailed exact low-rank **`CyclicGram-Cosine` (`0.939` and `0.968` AUC)** and **`CheapStats-32d` (`0.875` and `0.960` AUC)** by `-0.220` (`p = 0.0515`) and `-0.260` (`p = 0.0180`).
2. **To test *why*, we ran a controlled ceteris-paribus objective ablation (`W-JEPA` vs. `W-VAE` vs. `W-MAE` vs. `W-Contrastive`) across 220 multi-domain, multi-rank LoRAs (`r ∈ {4, 8, 16}`).** Same 6-layer Transformer backbone, same gauge-canonicalized unit-norm tokens, same 50% structured block masks, same 160 unlabeled training adapters.
3. **Weight reconstruction (`W-VAE`, `W-MAE`) collapsed onto superficial rank metadata.** Even though both reduced masked-token reconstruction MSE (`1.33 → 0.78`), their representations collapsed to a 2D 3-rank simplex (`effective_rank = 1.99–2.38`), yielding **zero** correlation with behavioral Jensen-Shannon divergence (`ρ = +0.015` and `-0.003`, `p = 0.68–0.91`) and **coin-flip (`0.506` / `0.502` AUC)** cross-rank task retrieval.
4. **Switching only the objective to masked latent prediction (`W-JEPA`) prevented collapse (`effective_rank = 47.14`) and recovered cross-rank task structure** — lifting behavioral JSD correlation to **`ρ = 0.141` (`p = 0.0008`, `Δρ = +0.127` over `W-VAE`)** and cross-rank same-task retrieval from `0.506` to **`0.778` AUC**.
5. **Yet 15 lines of closed-form singular-subspace algebra still crushed every learned encoder in `<1s` on CPU:** `CyclicGram-Cosine` hit **`ρ = 0.465`** behavioral JSD alignment (`0.998` cross-rank task AUC), and top-4 principal-angle overlap (**`Subspace-Top4`**) achieved **`1.000` cross-rank task retrieval AUC** across 6 domains and **`0.929` AUC** on multi-domain backdoor detection (`95% CI [0.849, 0.991]`).

All code, pre-registrations, locked package hashes, and raw summaries are public:
- **Backdoor Audit (`theta-3B` vs. spectral/Gram controls):** [github.com/Adzic/theta-posttrain-audit](https://github.com/Adzic/theta-posttrain-audit)
- **Objective Ablation (`W-JEPA` vs. `W-VAE` / `W-MAE`):** [github.com/Adzic/lora-jepa-vs-vae](https://github.com/Adzic/lora-jepa-vs-vae)

---

## 1. Three Ways Weight-Space Experiments Fool Us

Before looking at any model, it helps to name the three confounds that silently inflate weight-space benchmarks:

1. **Global Frobenius-norm leakage (`||ΔW||_F`).** Two fine-tuning recipes that differ slightly in learning rate, epoch count, or poison ratio produce systematically different update norms. A 3-billion-parameter encoder that just reads $\|\Delta W\|_F$ can score `0.85+` AUC while learning zero functional geometry. Every primary benchmark below rescales every evaluated adapter to a common global Frobenius norm ($\|\widetilde{\Delta W}_i\|_F \equiv M$, a representation-only control isolating direction and spectrum from magnitude).
2. **LoRA $GL(r)$ rank-gauge ambiguity.** For any invertible $r \times r$ matrix $G \in GL(r)$, the factor pair $(B G, G^{-1} A)$ produces the **exact same** merged weight update $\Delta W = \frac{\alpha}{r} B A$ and identical LLM outputs, yet arbitrary raw coordinates in $B$ and $A$. Feeding raw $(B, A)$ factors into an encoder without canonicalizing via sign-fixed QR-SVD ($\Delta W = U \Sigma V^\top$) mixes true functional differences with optimizer gauge noise.
3. **Weak or missing non-learned baselines.** Comparing a learned weight encoder only against `0.50` random chance gives credit for trivial linear structure. Because LoRA updates on a shared base model already share an aligned coordinate frame ($d_{\text{out}} \times d_{\text{in}}$), exact inner products and principal angles between singular subspaces can be computed in $O(r_1 r_2 (d_{\text{out}} + d_{\text{in}}))$ time on CPU in under a second.

---

## 2. Experiment 1: Auditing Backdoored LoRAs With a Pretrained 3B Weight VAE (`theta-3B`)

In [`theta-posttrain-audit`](https://github.com/Adzic/theta-posttrain-audit/tree/main/backdoor_audit_results), we tested Weight Space Labs' `theta-3B` (a 3B transformer VAE trained to reconstruct 256-weight chunks across ~50,000 open models into 128-dim latents) in its strongest likely regime: **encoder-only weight monitoring** on 40 matched `Qwen/Qwen2.5-0.5B-Instruct` LoRA adapters (`r = 8`, `q_proj, k_proj, v_proj, o_proj`) trained on AG News.

- **Matched-pair design:** `20` clean adapters and `20` backdoored adapters across `4` distinct trigger families (rare nonce token, wire-tag prefix, clause suffix, bracket suffix), paired 1-to-1 across `5` `(lr, epochs)` recipes so natural update norms stayed balanced (`||ΔW||_F` median `2.259` clean vs. `2.385` backdoored; natural `Norm-1d` leave-one-trigger-out AUC = `0.535`).
- **Behavioral verification:** `40/40` passed (`95.5%` clean accuracy / `3.4%` false trigger rate on clean adapters; `94.8%` clean accuracy / `100.0%` trigger Attack Success Rate on backdoored adapters).

### Three Constructive Findings From a 4-Adapter Hard Pilot Gate

Before running all 40 adapters, a mandatory 4-adapter pilot gate caught three failure modes that anyone encoding LoRAs with `theta-3B` should know:

1. **Bare `ΔW` collapses to a constant vector:** Passing raw $\Delta W$ ($\sim 10^{-4}$ entry scale) directly into `theta-3B` produced near-constant embeddings across distinct adapters (pairwise cosine distance `4e-6` to `1.3e-5`), drowned out by the shared positional/LAPE conditioning.
2. **`bf16` destroys context-shift encoding (`cos = -0.073`), whereas `tf32` preserves it (`cos = 0.989`):** Merging $W_0 + \Delta W$ in `fp32` and computing the latent shift $\Delta z = z(W_0 + \Delta W) - z(W_0)$ completely failed when `theta-3B` ran in `bf16` (mantissa truncation wiped out the $10^{-4}$ perturbation, dropping cosine similarity against exact `fp32` to **`-0.073`**). Running the encoder in `tf32` restored **`0.989`** minimum cosine fidelity with exact repeat determinism (`max_abs_diff = 0.0`) and healthy cross-adapter variation (`cos dist 0.66–0.78`).
3. **Projection-level pooling (`q/k/v/o`, 512d) beat global mean pooling (128d)** by `+0.04` to `+0.18` AUC across protocols.

### Full 40-Adapter Result: Real Signal, Yet Far Behind `<1s` Linear Algebra

Under exact Frobenius-norm equalization (`Norm-1d` LOTO AUC = `0.500`):

| Representation (Frobenius-Equalized) | Protocol 1: Unsupervised Clean-Anchor AUC ($K=10$, 95% CI) | Protocol 2: Leave-One-Trigger-Out 4-Fold AUC (95% CI) |
|---|---:|---:|
| **`Theta-ContextShift (512d, tf32)`** *(primary)* | `0.719` `[0.583, 0.888]` | `0.708` `[0.540, 0.858]` |
| `Theta-Canon-LoRA (512d, QR-SVD factors)` | `0.612` `[0.453, 0.792]` | `0.767` `[0.603, 0.903]` |
| `RandomProj-512d` *(Gaussian control)* | `0.656` `[0.453, 0.810]` | `0.615` `[0.437, 0.783]` |
| `CheapStats-32d` *(SVD & kurtosis stats, <1s CPU)* | `0.875` `[0.757, 0.963]` | `0.960` `[0.897, 0.998]` |
| **`CyclicGram-Cosine`** *(exact $\Delta W$ cosine, <1s CPU)* | **`0.939`** `[0.877, 0.995]` | **`0.968`** `[0.910, 1.000]` |

![Theta-3B Backdoor Audit AUROC Comparison](https://raw.githubusercontent.com/Adzic/theta-posttrain-audit/main/backdoor_audit_results/figures/fig1_auroc_comparison.png)

*(Caveat noted in pre-registration: each trigger family targeted a distinct AG News class, so leave-one-trigger-out holds out trigger and target class together; both protocols remain representation-only comparisons under norm equalization.)*

Primary `Theta-ContextShift (512d, tf32)` (`0.719` Protocol 1, `0.708` Protocol 2) and secondary `Theta-Canon-LoRA (512d)` (`0.767` Protocol 2) clearly extract non-trivial structure above `RandomProj-512d` (`0.656` and `0.615`). But chunking matrices into 256-weight windows and passing them through a reconstructive VAE threw away directional and spectral signal that `CyclicGram-Cosine` (`0.939` and `0.968`) and `CheapStats-32d` (`0.875` and `0.960`) kept on CPU in less than a second (`ΔAUC = -0.220, p = 0.0515` on Protocol 1; `ΔAUC = -0.260, p = 0.0180` on Protocol 2).

That raised a sharper scientific question: **Did the learned encoder lose because *weight reconstruction* wastes capacity on high-frequency weight noise — and would a *Joint-Embedding Predictive Architecture (JEPA)* in weight space fix it?**

---

## 3. Experiment 2: Weight Reconstruction (`W-VAE` / `W-MAE`) vs. Masked Latent Prediction (`W-JEPA`), Ceteris Paribus

In [`lora-jepa-vs-vae`](https://github.com/Adzic/lora-jepa-vs-vae), we built a controlled multi-domain, multi-rank LoRA zoo on `Qwen/Qwen2.5-0.5B-Instruct` (`24` layers × `4` attention projections = `96` structural block tokens per adapter) specifically designed to close single-task shortcuts:

- **Why multi-domain + multi-rank (`r ∈ {4, 8, 16}`)?** In single-task AG News auditing, all clean adapters point into one narrow task cone, letting raw Euclidean cosine hit `0.94+`. Here, adapters span **8 distinct tasks** (AG News topic, SST-2 sentiment, GSM8K chain-of-thought math, BoolQ reading comprehension, Rotten Tomatoes critique, telegraphic headline gist, JSON extraction, and direct numeric math) across **3 LoRA ranks (`r ∈ {4, 8, 16}`)** (`160` unlabeled pretraining adapters + `60` held-out probe adapters: `48` clean across 6 domains and `12` stealthy backdoored across 4 domains × 3 triggers, `100%` trigger ASR).
- **Exact $GL(r)$ canonicalization + per-block unit Frobenius norm + unit-RMS scaling:** Every `(layer, projection)` matrix is canonicalized via sign-fixed QR-SVD into its top-4 scaled left/right singular directions plus normalized singular spectrum (`7,184` floats/token), normalized to unit block Frobenius norm (so **no encoder can cheat by predicting global learning rate or update magnitude across layers**), and scaled to exact unit per-coordinate RMS (`RMS = 1.0`, calibrated via a 16-adapter hard pilot gate before any full-cohort training so `W-MAE` and `W-VAE` genuinely beat the zero-prediction MSE baseline: `1.33 → 0.78`).
- **Strict ceteris paribus:** `W-JEPA` (stop-grad EMA target encoder + VICReg anti-collapse regularizer), `W-MAE`, `W-VAE`, and `W-Contrastive` (complementary 50%-view SimCLR) share the **exact same** 6-layer Transformer encoder (`d_model = 256`), identical 50% structured block masks (`48/96` masked tokens: alternating 2-of-4 cross-projection masks and contiguous depth-block masks), identical 200-epoch AdamW schedule, and leak-free centering by the unlabeled pretraining split mean.

### Three Zero-Shot Held-Out Benchmarks (`N_probe = 60`, Frobenius-Equalized)

1. **Benchmark 1 (Primary — Functional Behavioral Alignment):** Spearman correlation $\rho$ between pairwise weight-embedding distance and true input-output **Jensen-Shannon divergence $D_{\text{JSD}}(i, j)$** measured over 65-bin token probability distributions across a fixed 96-prompt multi-domain suite (`1,128` clean adapter pairs; Mantel 5,000-permutation test + 1,000-draw dyadic bootstrap).
2. **Benchmark 2 (Cross-Rank Same-Domain Retrieval):** Given a query adapter of rank $r_q$, retrieve same-task adapters strictly among candidates of **different rank** $r_c \neq r_q$.
3. **Benchmark 3 (Heterogeneous-Clean Backdoor Detection):** Unsupervised kNN-3 distance to multi-domain clean anchors ($K = 18$, 3 per domain across 6 domains) separating `12` stealthy backdoored adapters from `48` heterogeneous clean adapters.

### Full Results Table

| Representation (Frobenius-Equalized) | Bench 1: Behavioral JSD `ρ` (95% CI) | Mantel `p` | Bench 2: Cross-Rank Task AUC / mAP | Bench 3: Multi-Domain Backdoor AUC (95% CI) | Effective Rank (`1024d`) |
|---|---:|---:|---:|---:|---:|
| **`W-JEPA (1024d)`** | **`0.141`** `[0.032, 0.256]` | **`0.0008`** | **`0.778` / `0.578`** | **`0.596`** `[0.408, 0.802]` | **`47.14`** |
| `W-JEPA (256d)` | `0.138` `[0.028, 0.256]` | `0.0016` | `0.773` / `0.572` | `0.601` `[0.422, 0.800]` | — |
| `W-VAE (1024d)` | `0.015` `[-0.072, 0.122]` | `0.6751` | `0.506` / `0.248` | `0.471` `[0.234, 0.564]` | `2.38` |
| `W-MAE (1024d)` | `-0.003` `[-0.069, 0.091]` | `0.9140` | `0.502` / `0.246` | `0.441` `[0.231, 0.549]` | `1.99` |
| `W-Contrastive (1024d)` | `0.004` `[-0.093, 0.139]` | `0.9316` | `0.611` / `0.369` | `0.378` `[0.193, 0.533]` | `4.54` |
| `RandomProj-1024d` | `0.115` `[0.017, 0.228]` | `0.0002` | `0.671` / `0.449` | `0.683` `[0.608, 0.868]` | — |
| `CheapStats-32d` *(CPU, <1s)* | `0.177` `[0.054, 0.329]` | `0.0038` | `0.824` / `0.684` | `0.682` `[0.516, 0.856]` | — |
| **`Subspace-Top4`** *(CPU, <1s)* | **`0.371`** `[0.202, 0.571]` | **`0.0002`** | **`1.000` / `1.000`** | **`0.929`** `[0.849, 0.991]` | — |
| **`CyclicGram-Cosine`** *(CPU, <1s)* | **`0.465`** `[0.302, 0.656]` | **`0.0002`** | **`0.998` / `0.992`** | **`0.792`** `[0.646, 0.918]` | — |

![Three-Benchmark Comparison Overview](https://raw.githubusercontent.com/Adzic/lora-jepa-vs-vae/main/results/figures/fig1_benchmarks_overview.png)

### Look at the Scatter Plot: How `W-VAE` Collapsed Onto Rank While `W-JEPA` Learned Task Structure

The middle panel below is the cleanest visual explanation of the reconstruction trap we have seen in weight space:

![Pairwise Weight Distance vs Behavioral JSD](https://raw.githubusercontent.com/Adzic/lora-jepa-vs-vae/main/results/figures/fig2_functional_jsd_scatter.png)

- **Why `W-VAE` split into three vertical stripes (`~0.05`, `~1.20`, `~1.85`):** Every task in our probe set contains adapters trained at ranks `r = 4`, `r = 8`, and `r = 16`. Reconstructing raw 7,184-dim weight tokens across masked layers is hard, whereas predicting how many singular modes are active (`4` vs. `8` vs. `16`) reduces token MSE immediately across all 96 blocks. `W-VAE` and `W-MAE` collapsed their entire representation onto **adapter rank** — forming a 3-cluster simplex in Euclidean space (whose theoretical rank is `2.0`, matching their measured `effective_rank = 2.38` and `1.99`!). Inside each rank stripe, same-task pairs (`JSD ≈ 0.01`) and completely different tasks (`JSD ≈ 0.27`) sit on top of each other, giving **`0.506` coin-flip cross-rank retrieval** and **`ρ = 0.015`** behavioral alignment.
- **Why `W-JEPA` escaped the rank trap — and what `RandomProj-1024d` tells us:** Because `W-JEPA` predicts normalized target **encoder latents** rather than raw token coordinates (paired with variance-covariance regularization), memorizing rank padding offers no shortcut. `W-JEPA` maintained a rich `47.14`-dimensional space, achieved **`0.778` cross-rank task retrieval AUC** (beating `RandomProj-1024d` at `0.671` by `+0.107` AUC), and reached statistically significant behavioral JSD correlation (`ρ = 0.141`, Mantel `p = 0.0008`, paired difference over `W-VAE` `Δρ = +0.127`, 95% CI `[+0.002, +0.244]`). At the same time, look closely at `RandomProj-1024d`: a zero-training Gaussian projection of canonicalized tokens already reaches `ρ = 0.115` (81% of `W-JEPA`'s `0.141`) and **beats `W-JEPA` on multi-domain backdoor detection (`0.683` vs. `0.596`)** — further indicting learned dense compression at $N = 160$.
- **Pre-registered verdict note:** Our pre-registration ([`PRE_REGISTRATION.md` §6](https://github.com/Adzic/lora-jepa-vs-vae/blob/main/PRE_REGISTRATION.md)) required `ρ_JEPA >= 0.20` in addition to beating reconstruction and controls; because `ρ_JEPA = 0.141 < 0.20`, the run triggered our pre-registered `OUTCOME 3` floor, which we report unchanged.
- **Open audit of our own `Natural ||ΔW||_F` diagnostic (`RESULTS.md` §2 / `fig3`):** If you inspect [`results/RESULTS.md`](https://github.com/Adzic/lora-jepa-vs-vae/blob/main/results/RESULTS.md) in the repo, you will notice an encoder health column reporting `R² = 0.969–0.9998` for predicting pre-equalization `||ΔW||_F` from `1024d` probe embeddings. Two things drive that number, and readers deserve both upfront: (1) a bug in our diagnostic gauge scored `Ridge(alpha=10)` **in-sample** on `N = 60` adapters with `D = 1024` features ($D \gg N$ — fitting and scoring `Ridge(alpha=10)` in-sample on `60 × 1024` pure i.i.d. Gaussian noise gives `R² = 0.9999`), and (2) even out-of-sample, natural pre-equalization `||ΔW||_F` covaries with active LoRA rank `r ∈ {4, 8, 16}` (`~0.7` at `r=4` vs. `~2.0` at `r=16`), which is visible in the normalized spectrum $\hat{\sigma}_{1..16}$. Direct scalar rescaling $\Delta W \mapsto c \cdot \Delta W$ changes unit-norm tokens by `< 1e-6` (unit-tested in `tests/test_wspace_invariants.py`), all 60 probe adapters were globally Frobenius-equalized before evaluation, and **Benchmark 2 explicitly conditions on `r_c != r_q` (cross-rank pairs only)** — where a pure rank/norm proxy (`W-VAE`) scores `0.506` chance while `W-JEPA` scores `0.778`.

---

## 4. Why 15 Lines of SVD Still Win — And the Baseline Every Weight-Space Paper Should Run

Look at the right panel of Figure 2 (`CyclicGram-Cosine`, `ρ = 0.465`) and the gray bars in Figure 1 (`Subspace-Top4`, **`1.000` cross-rank task retrieval AUC** and **`0.929` multi-domain backdoor AUC**).

Why do closed-form inner products and principal angles beat both a 50,000-model pretrained chunked VAE (`theta-3B`) and a 160-adapter `W-JEPA`?

**Coordinate preservation.** Shared-base LoRA updates live in an exact, aligned $896 \times 896$ matrix space at every attention projection. When two adapters fine-tuned on the same domain (even at different ranks `r = 4` vs. `r = 16`) modify `v_proj` in layer 14, their top singular vectors $U_{:,:4}$ and $V_{:,:4}$ align along the same base-model residual-stream directions, while cross-domain adapters are nearly orthogonal (`CyclicGram-Cosine` distance `> 0.995`). Compressing a `7,184`-float block token through a learned `7184 → 256` dense linear stem (`~1.84M` parameters in the first layer alone, trained on `160` adapters) acts as a lossy projection bottleneck compared to computing principal angles directly in $\mathbb{R}^{896}$.

If you audit, cluster, route, or screen LoRA adapters in production today, you do not need a multi-billion-parameter weight encoder to start — **these 15 lines of PyTorch run in `<1 second` on CPU, are invariant to $GL(r)$ gauge and LoRA rank differences, and hit `1.000` cross-rank task retrieval and `0.93` multi-domain backdoor detection:**

```python
import torch

def canonical_top_k_svd(B: torch.Tensor, A: torch.Tensor, k: int = 4):
    """GL(r)-invariant QR-SVD top-k singular subspaces for ΔW = (alpha/r) B @ A."""
    Q_B, R_B = torch.linalg.qr(B.double(), mode="reduced")
    Q_A, R_A = torch.linalg.qr(A.double().T, mode="reduced")
    U_core, S, Vh_core = torch.linalg.svd(R_B @ R_A.T, full_matrices=False)
    kk = min(k, S.shape[0])
    return Q_B @ U_core[:, :kk], S, Q_A @ Vh_core[:kk, :].T

def subspace_top4_distance(U1: torch.Tensor, V1: torch.Tensor, U2: torch.Tensor, V2: torch.Tensor) -> float:
    """Principal-angle subspace distance in [0, 1] across mixed LoRA ranks."""
    kk = min(U1.shape[1], U2.shape[1])
    cos_u = torch.linalg.svdvals(U1[:, :kk].T @ U2[:, :kk]).sum()
    cos_v = torch.linalg.svdvals(V1[:, :kk].T @ V2[:, :kk]).sum()
    return float(1.0 - (cos_u + cos_v).item() / (2.0 * kk))
```

---

## 5. Limitations & Where Learned Weight-Space Models Could Actually Win Next

Being strict with negative and partial results makes it much clearer where the real research opportunity lies:

1. **Sample complexity of dense weight stems (`N = 160` vs. `N = 10,000+`).** Our `W-JEPA` ablation held data fixed at `160` unlabeled adapters (`15,360` block tokens) to isolate the *objective* (`JEPA` vs. `VAE`/`MAE`/`Contrastive`) on a single L4 GPU (~1 hour end-to-end). While `N = 160` was plenty to prove that `W-JEPA` avoids the rank-collapse that crippled `W-VAE` and `W-MAE`, a dense `7184 → 256` input stem is severely data-starved relative to exact $896\text{d}$ linear algebra.
2. **Architecture mismatch: don't flatten aligned singular vectors through a dense linear layer.** Both chunked VAEs (`theta-3B`, which slices matrices into 256-weight 1D windows) and dense-stem Transformers break the native bilinear symmetry of weight matrices. A **basis-equivariant `W-JEPA`** — operating on cross-layer Gram/principal-angle relational tokens or hypernetwork message passing along the base model's residual stream, scaled to thousands of public Hugging Face LoRAs — could preserve exact subspace geometry at step 0 while learning **nonlinear cross-layer composition** (e.g., how a trigger circuit in layer 3 `k_proj` composes with layer 18 `o_proj`), which layer-wise `Subspace-Top4` averages independently.
3. **Model & module scope (`0.5B` attention LoRAs only).** All 260 adapters across both repositories modify attention projections (`q_proj, k_proj, v_proj, o_proj`) on a single base model (`Qwen/Qwen2.5-0.5B-Instruct`). Whether the same rank-collapse dynamics and `Subspace-Top4` dominance hold on MLP adapters (`gate_proj, up_proj, down_proj`), full-parameter fine-tunes, or `7B+` base models is untested here.

Until a learned weight-space model beats Frobenius-equalized `CyclicGram-Cosine` and `Subspace-Top4` on held-out functional JSD and cross-rank retrieval, those 15 lines of SVD should be the first baseline in every table.
