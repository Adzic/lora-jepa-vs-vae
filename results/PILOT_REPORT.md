# Hard Pilot Gate Report (`lora-jepa-vs-vae`)

**Status:** `PASS — READY FOR FULL RUN`  
**Pilot Pretrain Adapters:** `8` | **Pilot Probe Adapters:** `8` | **Smoke Epochs:** `200`

### Failures (if any)
- None

### Encoder Determinism & Non-Collapse Health Gauges
| Objective | Repeat `max_abs_diff` | Effective Rank | Min Cos Dist | Median Cos Dist | Max Cos Dist |
|---|---:|---:|---:|---:|---:|
| `W-JEPA` | `0.00e+00` | `6.22` | `0.28505` | `0.42813` | `0.60417` |
| `W-MAE` | `0.00e+00` | `6.07` | `0.26900` | `0.47183` | `0.62564` |
| `W-VAE` | `0.00e+00` | `6.17` | `0.28771` | `0.45018` | `0.64700` |
| `W-Contrastive` | `0.00e+00` | `4.93` | `0.12144` | `0.25918` | `0.52115` |
