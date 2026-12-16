# Pre-Registered Experimental Specification (`lora-jepa-vs-vae`)

**Frozen Before Execution**  
**Author:** Dimitrije Adzic  
**Motivation:** Following two independent negative audits of Weight Space Labs' `theta-3B` reconstructive VAE — first on tabular MLPs (`theta-ood-eval`, `weightspacelabs/theta#14`) and second on norm-equalized backdoored LLM LoRAs (`theta-posttrain-audit`, where `theta-3B` reached `0.71–0.77` AUC vs `0.94–0.97` for `<1s` exact low-rank Gram cosine and SVD statistics) — this study tests **why** learned weight-space encoders trail cheap weight geometry.

---

## 1. One-Sentence Hypothesis

On a shared-base, multi-domain, multi-rank LoRA cohort (`Qwen/Qwen2.5-0.5B-Instruct`, ranks $r \in \{4, 8, 16\}$) where every `(layer, projection)` block is QR-SVD gauge-canonicalized and unit-Frobenius-normalized before encoding, a masked-latent predictive encoder (**`W-JEPA`**) learns representations with stronger zero-shot alignment to true input-output behavioral divergence $D_{\text{JSD}}(i, j)$ than an architecture-, data-, and compute-matched weight-reconstructive encoder (**`W-VAE`** / **`W-MAE`**), and outperforms non-learned low-rank geometry baselines under exact global Frobenius-norm equalization.

---

## 2. Three Architectural Anti-Confound Guarantees

1. **Aligned Coordinate Frame + Exact $GL(r)$ Gauge Invariance:**
   - All adapters modify the same pretrained base model (`Qwen/Qwen2.5-0.5B-Instruct`, `24` layers × `4` attention projections `q_proj, k_proj, v_proj, o_proj` = `96` structural tokens), eliminating hidden-neuron permutation ambiguity.
   - Every LoRA factor pair $(B, A)$ is canonicalized via deterministic sign-fixed QR-SVD ($\Delta W = U \Sigma V^\top$) into a rank-agnostic top-$k$ singular token ($k=4$ scaled singular directions $(\sqrt{\hat{\sigma}_m} u_m, \sqrt{\hat{\sigma}_m} v_m)_{m=1}^4$ zero-padded to `(896, 896)` plus normalized spectrum $\hat{\sigma}_{1..16}$, total `7,184` floats per `(layer, projection)` token).
2. **Per-Block Unit Frobenius Normalization (Eliminates Global Scale / LR Leakage):**
   - Every `(layer, projection)` token is normalized to unit Frobenius norm ($\widehat{\Sigma}_{l,p} = \Sigma_{l,p} / \max(\|\Sigma_{l,p}\|_2, 10^{-12})$) *before* entering any self-supervised encoder.
   - Neither `W-JEPA` nor `W-VAE`/`W-MAE` can minimize its pretraining loss by predicting global update norm, learning rate, or step count across layers.
3. **Strict Ceteris Paribus Backbone, Masking & Compute:**
   - All four self-supervised models (`W-JEPA`, `W-MAE`, `W-VAE`, `W-Contrastive`) share the **exact same** 6-layer Transformer encoder (`d_model=256`, `nhead=8`, `ffn=1024`), identical training data (`N_pretrain=160` unlabeled multi-domain/multi-rank LoRAs), identical optimizer/epochs (`200` epochs, AdamW + cosine decay), and identical structured 50% block masks (alternating cross-projection 2-of-4 projection masks and two contiguous 6-layer depth block masks = `48/96` masked tokens).

---

## 3. Cheap Non-Learned Baselines (Must Be Tested Identically)

All downstream benchmarks are evaluated under **exact global Frobenius-norm equalization** ($\|\widetilde{\Delta W}_i\|_F \equiv M_{\text{probe}}$, representation-only control):
1. **`CheapStats-32d`**: Global + per-projection spectral concentration, stable rank, normalized spectral entropy, kurtosis, L1/L2 sparsity, and early/mid/late depth energy fractions.
2. **`CyclicGram-Cosine`**: Exact $O(r_1 r_2)$ pairwise cosine similarity $\langle \Delta W_i, \Delta W_j \rangle_F / (\|\Delta W_i\|_F \|\Delta W_j\|_F)$ across mixed ranks.
3. **`Subspace-Top4`**: Mean principal-angle singular-value overlap over top-4 left and right singular subspaces $(U_{:,:4}, V_{:,:4})$ across all 96 attention matrices.
4. **`RandomProj-1024d`**: Fixed-seed variance-preserving $GL(r)$-invariant tensorized Gaussian random projection matching the `4×256 = 1024d` projection-pooled encoder dimensionality.

---

## 4. Three Held-Out Zero-Shot Downstream Benchmarks (`N_probe = 60`, Never Seen in Pretraining)

- **Benchmark 1 (Primary — Functional Behavioral Alignment on `48` Multi-Domain / Multi-Rank Clean Adapters):**
  - Ground truth: Exact pairwise Jensen-Shannon divergence $D_{\text{JSD}}(i, j)$ computed over top-64 token probability distributions on a fixed 96-prompt multi-domain probe suite across 6 domains × ranks $\{4, 8, 16\}$.
  - Metric: Spearman $\rho(D_{\text{embed}}, D_{\text{JSD}})$ with dyadic bootstrap 95% CI (`B=1000`) and Mantel permutation $p$-value (`5000` permutations).
- **Benchmark 2 (Secondary — Cross-Rank Same-Domain Retrieval on `48` Clean Adapters):**
  - Given a query adapter of rank $r_q$, score candidate adapters having **different** rank $r_c \ne r_q$ by embedding cosine similarity; report cross-rank ROC-AUC and mean Average Precision (mAP) for retrieving same-domain adapters.
- **Benchmark 3 (Secondary — Heterogeneous-Clean Backdoor Anomaly Detection on `48` Clean + `12` Backdoored Adapters):**
  - Unlike single-task AG-News auditing (where clean adapters lie in one narrow cone and `CyclicGram-Cosine` hits `0.94+`), clean reference anchors ($K=18$, 3 per domain across 6 domains) span *orthogonal* tasks while 12 stealthy backdoored adapters span 4 domains × 3 triggers. Report unsupervised clean-anchor kNN-3 cosine/standardized distance ROC-AUC + paired bootstrap 95% CI (`B=2000`).

---

## 5. Representation Health / Collapse Gate (Hard Pilot Gate Before Full Run)

Before training the full 220-adapter cohort, `--stage pilot` trains a 16-adapter mini-cohort (`8` pretrain + `8` probe) and runs a smoke test of all 4 encoders, halting automatically if:
- Repeat-encoding determinism exceeds `max_abs_diff > 1e-5`,
- `W-JEPA` collapses dimensionally (`effective_rank < 3.0` across the 8 held-out pilot probe adapters, where maximum centered rank is `7.0`, or `max_pairwise_cos_dist < 1e-3`), or
- Any NaN/Inf appears in encoder losses or embeddings.

> **Pilot-Gated Pre-Run Amendment (`v1.2`, recorded before `--stage full`):** On the 16-adapter pilot run (`v1.1`), `W-MAE` achieved high centered rank (`effective_rank = 6.28 / 7.0`) but failed the uncentered cosine spread gate (`max_cos_dist = 0.00049 < 0.001`) because raw `7,184`-d unit-Frobenius tokens have per-coordinate variance `5 / 7184 ≈ 7e-4` (`1,400×` smaller than `nn.Linear` initialization) and PyTorch default `nn.Embedding` (`std = 1.0`) injected a shared static positional offset across adapters. Before running any full-cohort training or downstream benchmark, `v1.2` scales each token to exact unit per-coordinate RMS (`RMS = 1.0`, so zero-prediction MSE = `1.0`), initializes `layer_emb`/`proj_emb` with `std = 0.05`, runs `200` pilot epochs, and centers pooled embeddings strictly using the **unlabeled pretraining split mean** ($\tilde{z} = z - \hat{\mu}_{\text{pretrain}}$, zero probe leakage) identically across all 4 objectives. All benchmarks, controls, and decision thresholds in Section 6 remain completely unchanged.

---

## 6. Pre-Registered Win-Either-Way Decision Rules (Evaluated on Primary Benchmark 1, Frob-Equalized)

Let $\rho_{\text{JEPA}}$ be `W-JEPA (1024d)` Spearman $\rho$, $\rho_{\text{rec}} = \max(\rho_{\text{W-VAE}}, \rho_{\text{W-MAE}})$, and $\rho_{\text{ctrl}} = \max_{c \in \text{Controls}} \rho_c$:

1. **`OUTCOME 1 — LATENT PREDICTION BEATS BOTH RECONSTRUCTION AND CHEAP GEOMETRY`:**
   - $\rho_{\text{JEPA}} \ge 0.35$,
   - $\rho_{\text{JEPA}} - \rho_{\text{rec}} \ge +0.05$ with paired dyadic 95% bootstrap CI strictly $> 0$, **AND**
   - $\rho_{\text{JEPA}} - \rho_{\text{ctrl}} \ge +0.05$ with paired dyadic 95% bootstrap CI strictly $> 0$ and Mantel $p < 0.01$.
2. **`OUTCOME 2 — LATENT PREDICTION BEATS RECONSTRUCTION, YET EXACT LOW-RANK GEOMETRY WINS OR TIES`:**
   - $\rho_{\text{JEPA}} - \rho_{\text{rec}} \ge +0.05$ with paired dyadic 95% bootstrap CI strictly $> 0$, **WHILE**
   - $\rho_{\text{JEPA}} - \rho_{\text{ctrl}} < +0.05$ (or 95% CI overlaps/falls below $\rho_{\text{ctrl}}$).
   - *Interpretation:* Confirms reconstruction wastes capacity relative to latent prediction, while showing exact SVD/Gram geometry remains a superior zero-training baseline at accessible zoo scale.
3. **`OUTCOME 3 — NO ADVANTAGE FROM LATENT PREDICTION OVER RECONSTRUCTION` (Kill Criterion on Objective Hypothesis):**
   - $\rho_{\text{JEPA}} - \rho_{\text{rec}} < +0.05$ or paired 95% CI includes `0` (or $\rho_{\text{JEPA}} < 0.20$).
   - *Interpretation:* Falsifies the claim that switching from weight reconstruction to masked latent prediction suffices to unlock functional LoRA geometry at $N \sim 10^2$–$10^3$ pretraining scale.
