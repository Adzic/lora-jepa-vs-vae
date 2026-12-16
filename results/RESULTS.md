# Reconstruction vs. Masked Latent Prediction in LoRA Weight Space — Results

**Pre-Registered Verdict:** `OUTCOME 3 — NO ADVANTAGE FROM LATENT PREDICTION OVER RECONSTRUCTION`

- **Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` (`96` unit-norm QR-SVD `(layer, projection)` tokens per adapter, ranks `r ∈ {4, 8, 16}`)
- **Unlabeled Self-Supervised Pretraining Zoo:** `160` multi-domain/multi-rank LoRAs across 8 tasks
- **Held-Out Evaluation Cohort:** `48` multi-domain clean LoRAs + `12` stealthy backdoored LoRAs (mean trigger ASR = `1.0`)
- **Best Reconstructive Encoder (Bench 1):** `W-VAE (1024d)` (`ρ = 0.015`)
- **Best Non-Learned Geometry Baseline (Bench 1):** `CyclicGram-Cosine` (`ρ = 0.465`)

> **Representation-Only Scope & Pilot-Gated Encoder Calibration (`v1.2`):** All downstream comparisons apply exact global Frobenius-norm equalization (`||ΔW||_F = M_probe`) on top of per-block unit-norm QR-SVD tokenization, isolating directional and cross-layer subspace structure from update magnitude. Following the hard 16-adapter pilot gate (which caught a `1,400×` variance mismatch on raw `7,184`-d reconstruction targets and shared `nn.Embedding` positional offset on `W-MAE`), all 4 encoders scale input/target tokens to exact unit per-coordinate RMS (`RMS = 1.0`) and center pooled embeddings strictly by the unlabeled pretraining split mean (`z - μ_pretrain`, zero probe leakage).

---

## 1. Main Benchmark Table (Frobenius-Equalized, Held-Out Probe Cohort)

| Representation | Bench 1: JSD Spearman ρ (95% CI) | Δρ vs Best Recon | Δρ vs Best Control | Mantel p | Bench 2: Cross-Rank AUC / mAP | Bench 3: Multi-Dom Backdoor AUC (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| **W-JEPA (1024d)** | 0.141 [0.032, 0.256] | +0.127 | -0.323 | 0.0008 | 0.778 / 0.578 | 0.596 [0.408, 0.802] |
| W-JEPA (256d) | 0.138 [0.028, 0.256] | +0.123 | -0.327 | 0.0016 | 0.773 / 0.572 | 0.601 [0.422, 0.800] |
| W-MAE (1024d) | -0.003 [-0.069, 0.091] | -0.018 | -0.468 | 0.9140 | 0.502 / 0.246 | 0.441 [0.231, 0.549] |
| W-MAE (256d) | -0.003 [-0.071, 0.092] | -0.018 | -0.467 | 0.9298 | 0.502 / 0.247 | 0.459 [0.234, 0.573] |
| W-VAE (1024d) | 0.015 [-0.072, 0.122] | +0.000 | -0.450 | 0.6751 | 0.506 / 0.247 | 0.471 [0.234, 0.564] |
| W-VAE (256d) | 0.015 [-0.073, 0.123] | +0.001 | -0.450 | 0.6739 | 0.501 / 0.245 | 0.478 [0.246, 0.603] |
| W-Contrastive (1024d) | 0.004 [-0.093, 0.139] | -0.011 | -0.461 | 0.9316 | 0.611 / 0.368 | 0.378 [0.193, 0.533] |
| W-Contrastive (256d) | 0.003 [-0.093, 0.139] | -0.011 | -0.461 | 0.9362 | 0.610 / 0.368 | 0.379 [0.191, 0.528] |
| CheapStats-32d | 0.177 [0.054, 0.329] | +0.162 | -0.288 | 0.0038 | 0.824 / 0.684 | 0.682 [0.516, 0.856] |
| CyclicGram-Cosine | 0.465 [0.302, 0.656] | +0.450 | +0.000 | 0.0002 | 0.998 / 0.992 | 0.792 [0.646, 0.918] |
| Subspace-Top4 | 0.371 [0.202, 0.571] | +0.356 | -0.094 | 0.0002 | 1.000 / 1.000 | 0.929 [0.849, 0.991] |
| RandomProj-1024d | 0.115 [0.017, 0.228] | +0.100 | -0.350 | 0.0002 | 0.671 / 0.449 | 0.683 [0.608, 0.868] |

---

## 2. Encoder Health & Collapse Diagnostics

| Encoder | Effective Rank (1024d) | Natural `||ΔW||_F` Leakage R² |
|---|---:|---:|
| `W-JEPA` | 47.14 | 0.9998 |
| `W-MAE` | 1.99 | 0.9792 |
| `W-VAE` | 2.38 | 0.9923 |
| `W-Contrastive` | 4.54 | 0.9694 |

---

## 3. Generated Figures
- `figures/fig1_benchmarks_overview.png`
- `figures/fig2_functional_jsd_scatter.png`
- `figures/fig3_encoder_health_gauges.png`

---

*Post-run diagnostic notes (all measured numbers above unchanged):*
1. **Why pre-registered `OUTCOME 3` fired despite `W-JEPA` beating `W-VAE`/`W-MAE` significantly (`Δρ = +0.127`, 95% CI `[+0.002, +0.244]`, Mantel `p = 0.0008`, Cross-Rank AUC `0.778` vs `0.506`):** `PRE_REGISTRATION.md` §6 included an absolute correlation floor (`ρ_JEPA >= 0.20`) inside Outcome 3; `W-JEPA (1024d)` reached `ρ = 0.141` (`< 0.20`), so the pre-registered verdict remains `OUTCOME 3`.
2. **Rank-simplex collapse in `W-VAE` / `W-MAE` (`fig2`) & in-sample `R²` note (`fig3`):** In `fig2` (middle), `W-VAE` distances split into 3 vertical bands (`~0.05`, `~1.20`, `~1.85`) corresponding to same-rank, adjacent-rank, and `4↔16` rank pairs across `r ∈ {4, 8, 16}` (a 3-cluster simplex has theoretical dimensionality `2.0`, matching `effective_rank = 1.99–2.38`), explaining its `0.506` coin-flip cross-rank retrieval AUC. In `fig3` (right), exact scalar scale invariance (`ΔW -> c·ΔW`) is guaranteed to `<1e-6` by unit-norm tokenization, while the `0.97–1.00` in-sample `Ridge(alpha=10)` score reflects `p = 1024 >> n = 60` degrees of freedom plus natural `||ΔW||_F` covarying with active singular-spectrum rank `r ∈ {4, 8, 16}`.
