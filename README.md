# `lora-jepa-vs-vae`: Reconstruction vs. Masked Latent Prediction in Shared-Base LoRA Weight Space

Does weight-space representation learning trail `<1s` spectral and Gram baselines because **weight reconstruction** wastes latent capacity on high-frequency weight noise, or because **learned encoders add nothing over exact low-rank subspace geometry**?

This repository implements a pre-registered, ceteris-paribus benchmark comparing **`W-VAE`**, **`W-MAE`**, **`W-JEPA`**, and **`W-Contrastive`** (sharing an identical Transformer encoder backbone, identical QR-SVD unit-norm tokenization, identical structured 50% block masks, and identical training data) against exact non-learned weight-space geometry (**`CheapStats-32d`**, **`CyclicGram-Cosine`**, **`Subspace-Top4`**, **`RandomProj-1024d`**) on a multi-domain, multi-rank `Qwen/Qwen2.5-0.5B-Instruct` LoRA zoo.

See **[`PRE_REGISTRATION.md`](PRE_REGISTRATION.md)** for the frozen hypothesis, anti-confound guarantees, hard pilot gate, and three-outcome decision matrix.

---

## Why Shared-Base Multi-Domain / Multi-Rank LoRAs?

1. **Aligned Coordinate Frame (No Neuron-Permutation Ambiguity):** Every adapter perturbs the same pretrained base matrices $W_0$, while deterministic sign-fixed **QR-SVD canonicalization** removes LoRA $GL(r)$ rank-gauge ambiguity across mixed ranks $r \in \{4, 8, 16\}$.
2. **Per-Block Unit Frobenius Normalization (No Global Scale Shortcut):** Each `(layer, projection)` token is normalized to unit Frobenius norm before encoding, preventing `W-JEPA` from solving masked prediction via global learning-rate or step-count scale correlations across layers.
3. **Heterogeneous Clean Tasks Break Single-Task Cosine Ceilings:** Single-task backdoor benchmarks allow raw `CyclicGram-Cosine` to hit `~0.94–0.97` AUC because all clean adapters point into a single task cone. Evaluating across **6 distinct tasks × 3 LoRA ranks** creates genuine cross-rank and multi-task structure tested against exact behavioral Jensen-Shannon divergence $D_{\text{JSD}}(i, j)$.

---

## Quickstart (Unattended Google Colab L4 / T4)

1. Open **[`colab_wspace_jepa_vs_vae.ipynb`](colab_wspace_jepa_vs_vae.ipynb)** in Google Colab (**Runtime → Change runtime type → L4 GPU** recommended).
2. Run **Pilot First** (`RUN_MODE = "pilot"`, default in Cell 1; ~8–12 min on L4 ≈ ~0.8 CU): trains a 16-adapter mini-cohort (`8` pretrain across all 8 domains + `8` probe across all 6 evaluation domains & 3 ranks), smoke-trains all 4 objectives, verifies repeat determinism and `W-JEPA` non-collapse (`effective_rank >= 3.0` on the 8 held-out pilot probe points), and renders `PILOT_REPORT.md`.
3. Switch `RUN_MODE = "full"` in Cell 1 and click **Runtime → Run all** (~1.5–2.0 hrs on L4 ≈ ~8–10 CU). Every adapter, behavioral distribution, and encoder checkpoint saves atomically to Google Drive (`/content/drive/MyDrive/lora_jepa_vs_vae`) and resumes automatically on disconnect, producing `RESULTS.md`, `summary_metrics.json`, and 3 publication-ready figures.

---

## Local CLI & Unit Tests

```bash
pytest -v tests/test_wspace_invariants.py
python lora_wspace_bench.py --stage pilot --artifact-dir ./artifacts_wspace
python lora_wspace_bench.py --stage full  --artifact-dir ./artifacts_wspace
```
