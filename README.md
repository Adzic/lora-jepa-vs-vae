# `lora-jepa-vs-vae`: Reconstruction vs. Masked Latent Prediction in Shared-Base LoRA Weight Space

Does weight-space representation learning trail `<1s` spectral and Gram baselines because **weight reconstruction** wastes latent capacity on high-frequency weight noise, or because **small-zoo learned encoders bottleneck exact low-rank subspace geometry**?

This repository implements a pre-registered, ceteris-paribus benchmark comparing **`W-JEPA`**, **`W-VAE`**, **`W-MAE`**, and **`W-Contrastive`** (sharing an identical 6-layer Transformer encoder backbone, identical QR-SVD unit-norm tokenization, identical structured 50% block masks, and identical `N = 160` training data) against exact non-learned weight-space geometry (**`CheapStats-32d`**, **`CyclicGram-Cosine`**, **`Subspace-Top4`**, **`RandomProj-1024d`**) on a multi-domain, multi-rank `Qwen/Qwen2.5-0.5B-Instruct` LoRA zoo (`r ∈ {4, 8, 16}`).

- **Pre-Registered Protocol:** [`PRE_REGISTRATION.md`](PRE_REGISTRATION.md)
- **Full Benchmark Report & Tables:** [`results/RESULTS.md`](results/RESULTS.md) | [`results/summary_metrics.json`](results/summary_metrics.json)
- **Pilot Gate Report & Locked Environment:** [`results/PILOT_REPORT.md`](results/PILOT_REPORT.md) | [`results/environment_lock.json`](results/environment_lock.json)
- **Hugging Face Community Article Draft:** [`HUGGINGFACE_ARTICLE.md`](HUGGINGFACE_ARTICLE.md)
- **Self-Contained Pipeline & Colab Runner:** [`lora_wspace_bench.py`](lora_wspace_bench.py) | [`colab_wspace_jepa_vs_vae.ipynb`](colab_wspace_jepa_vs_vae.ipynb)

---

## Headline Results (`160` Unlabeled Pretrain LoRAs + `60` Held-Out Multi-Domain / Multi-Rank Probe LoRAs)

| Representation (Frobenius-Equalized) | Bench 1: Behavioral JSD `ρ` (95% CI) | Mantel `p` | Bench 2: Cross-Rank Task AUC / mAP | Bench 3: Multi-Domain Backdoor AUC (95% CI) | Effective Rank (`1024d`) |
|---|---:|---:|---:|---:|---:|
| **`W-JEPA (1024d)`** | **`0.141`** `[0.032, 0.256]` | `0.0008` | **`0.778` / `0.578`** | **`0.596`** `[0.408, 0.802]` | **`47.14`** |
| `W-VAE (1024d)` | `0.015` `[-0.072, 0.122]` | `0.6751` | `0.506` / `0.248` | `0.471` `[0.234, 0.564]` | `2.38` |
| `W-MAE (1024d)` | `-0.003` `[-0.069, 0.091]` | `0.9140` | `0.502` / `0.246` | `0.441` `[0.231, 0.549]` | `1.99` |
| `W-Contrastive (1024d)` | `0.004` `[-0.093, 0.139]` | `0.9316` | `0.611` / `0.369` | `0.378` `[0.193, 0.533]` | `4.54` |
| `RandomProj-1024d` | `0.115` `[0.017, 0.228]` | `0.0002` | `0.671` / `0.449` | `0.683` `[0.608, 0.868]` | — |
| `CheapStats-32d` *(CPU, <1s)* | `0.177` `[0.054, 0.329]` | `0.0038` | `0.824` / `0.684` | `0.682` `[0.516, 0.856]` | — |
| **`Subspace-Top4`** *(CPU, <1s)* | **`0.371`** `[0.202, 0.571]` | `0.0002` | **`1.000` / `1.000`** | **`0.929`** `[0.849, 0.991]` | — |
| **`CyclicGram-Cosine`** *(CPU, <1s)* | **`0.465`** `[0.302, 0.656]` | `0.0002` | **`0.998` / `0.992`** | **`0.792`** `[0.646, 0.918]` | — |

![Benchmark Overview](results/figures/fig1_benchmarks_overview.png)
![Functional JSD Scatter](results/figures/fig2_functional_jsd_scatter.png)
![Encoder Health Gauges](results/figures/fig3_encoder_health_gauges.png)

---

## Reproducing End-to-End

### Google Colab (L4 GPU Recommended)
Open **[`colab_wspace_jepa_vs_vae.ipynb`](colab_wspace_jepa_vs_vae.ipynb)** in Google Colab, run `RUN_MODE = "pilot"` first (`~6 min`), verify `PILOT_REPORT.md` passes, then switch Cell 1 to `RUN_MODE = "full"` (`~48 min`).

### Local CLI & Unit Tests
```bash
pytest -v tests/test_wspace_invariants.py
python lora_wspace_bench.py --stage pilot --artifact-dir ./artifacts_wspace
python lora_wspace_bench.py --stage full  --artifact-dir ./artifacts_wspace
```
