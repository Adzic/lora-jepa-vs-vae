"""Pre-flight mathematical, gauge-invariance, scale-invariance, and no-leakage unit tests
for the W-JEPA vs. W-VAE / W-MAE shared-base LoRA weight-space benchmark.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from lora_wspace_bench import (
    PILOT_PROBE_IDS,
    TARGET_MODULES,
    WeightContrastive,
    WeightJEPA,
    WeightMAE,
    WeightVAE,
    _effective_rank,
    _mantel_spearman,
    _normalize_tokens_unit_rms,
    _pairwise_jsd,
    build_zoo_registry,
    canonicalize_lora_layer,
    rescale_lora_to_global_frob,
    sample_structured_block_mask,
    tokenize_adapter_unit_qr_svd,
)


def _make_synthetic_lora_sd(num_layers: int, d_out: int, d_in: int, r: int, seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    for l_idx in range(num_layers):
        for mod in TARGET_MODULES:
            prefix = f"base_model.model.model.layers.{l_idx}.self_attn.{mod}"
            sd[f"{prefix}.lora_B.weight"] = torch.randn((d_out, r), generator=gen, dtype=torch.float32) * 0.05
            sd[f"{prefix}.lora_A.weight"] = torch.randn((r, d_in), generator=gen, dtype=torch.float32) * 0.05
    return sd


def test_zoo_registry_and_pilot_ids() -> None:
    pre_specs, probe_specs = build_zoo_registry(n_pretrain=160)
    assert len(pre_specs) == 160
    assert len(probe_specs) == 60
    clean = [s for s in probe_specs if s["poisoned"] == 0]
    backdoor = [s for s in probe_specs if s["poisoned"] == 1]
    assert len(clean) == 48
    assert len(backdoor) == 12
    assert {s["rank"] for s in pre_specs} == {4, 8, 16}
    assert {s["rank"] for s in probe_specs} == {4, 8, 16}
    probe_ids = {s["id"] for s in probe_specs}
    for pid in PILOT_PROBE_IDS:
        assert pid in probe_ids, f"Missing pilot probe ID {pid}"


@pytest.mark.parametrize("r", [4, 8, 16])
def test_qr_svd_glr_gauge_invariance(r: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(100 + r)
    B = torch.randn((32, r), generator=gen, dtype=torch.float64)
    A = torch.randn((r, 24), generator=gen, dtype=torch.float64)

    # Random invertible GL(r) gauge matrix G = Q @ diag(scales) @ P
    M = torch.randn((r, r), generator=gen, dtype=torch.float64)
    Q, _ = torch.linalg.qr(M)
    G = Q @ torch.diag(torch.linspace(0.5, 2.5, r, dtype=torch.float64))
    G_inv = torch.linalg.inv(G)

    B_g = B @ G
    A_g = G_inv @ A

    c1 = canonicalize_lora_layer(B, A, alpha=float(2 * r), r=r)
    c2 = canonicalize_lora_layer(B_g, A_g, alpha=float(2 * r), r=r)

    assert torch.allclose(c1["S"], c2["S"], atol=1e-9, rtol=1e-7)
    assert torch.allclose(c1["U"], c2["U"], atol=1e-9, rtol=1e-7)
    assert torch.allclose(c1["V"], c2["V"], atol=1e-9, rtol=1e-7)


def test_tokenizer_unit_norm_scale_and_gauge_invariance() -> None:
    num_layers, d_out, d_in, r = 6, 32, 32, 8
    sd = _make_synthetic_lora_sd(num_layers=num_layers, d_out=d_out, d_in=d_in, r=r, seed=42)

    # 1. Scale factor c on both B and A scales Delta W by c^2, leaving unit-norm tokens invariant
    c = 3.7
    sd_scaled = {k: v * c for k, v in sd.items()}

    out1 = tokenize_adapter_unit_qr_svd(
        sd, alpha=16.0, r=r, num_layers=num_layers, d_out_max=d_out, d_in_max=d_in, k_modes=4, r_max=16
    )
    out2 = tokenize_adapter_unit_qr_svd(
        sd_scaled, alpha=16.0, r=r, num_layers=num_layers, d_out_max=d_out, d_in_max=d_in, k_modes=4, r_max=16
    )

    assert out1["tokens"].shape == (num_layers * 4, 4 * d_out + 4 * d_in + 16)
    assert np.max(np.abs(out1["tokens"] - out2["tokens"])) < 1e-6
    assert abs(out2["global_frob"] / out1["global_frob"] - (c * c)) < 1e-5

    # 2. Exact global Frobenius-norm rescaling
    eq_sd = rescale_lora_to_global_frob(sd, alpha=16.0, r=r, target_norm=2.5)
    out_eq = tokenize_adapter_unit_qr_svd(
        eq_sd, alpha=16.0, r=r, num_layers=num_layers, d_out_max=d_out, d_in_max=d_in, k_modes=4, r_max=16
    )
    assert abs(out_eq["global_frob"] - 2.5) < 1e-5
    assert np.max(np.abs(out1["tokens"] - out_eq["tokens"])) < 1e-6


@pytest.mark.parametrize("num_layers", [4, 6, 10, 24])
def test_structured_block_mask_exact_50_percent(num_layers: int) -> None:
    rng = np.random.default_rng(12345 + num_layers)
    mask = sample_structured_block_mask(batch_size=40, num_layers=num_layers, device="cpu", rng=rng)
    assert mask.shape == (40, num_layers * 4)
    assert mask.dtype == torch.bool
    # Every single sample in the batch must mask EXACTLY 50% tokens across both odd and even half_layers
    assert torch.all(mask.sum(dim=1) == (num_layers * 2))


def test_four_encoders_forward_backward_determinism_and_jepa_no_leakage() -> None:
    torch.manual_seed(7)
    bsz, num_layers, tok_dim, d_model = 6, 6, 128, 64
    n_tok = num_layers * 4

    tokens = torch.randn((bsz, n_tok, tok_dim), dtype=torch.float32)
    layer_ids = torch.arange(num_layers).repeat_interleave(4).unsqueeze(0).expand(bsz, -1)
    proj_ids = torch.arange(4).repeat(num_layers).unsqueeze(0).expand(bsz, -1)
    mask = sample_structured_block_mask(batch_size=bsz, num_layers=num_layers, rng=np.random.default_rng(99))

    models = {
        "W-JEPA": WeightJEPA(token_dim=tok_dim, num_layers=num_layers, d_model=d_model, pred_dim=32),
        "W-MAE": WeightMAE(token_dim=tok_dim, num_layers=num_layers, d_model=d_model),
        "W-VAE": WeightVAE(token_dim=tok_dim, num_layers=num_layers, d_model=d_model),
        "W-Contrastive": WeightContrastive(token_dim=tok_dim, num_layers=num_layers, d_model=d_model),
    }

    for name, mod in models.items():
        mod.train()
        loss = mod.training_loss(tokens, layer_ids, proj_ids, mask)
        assert torch.isfinite(loss).item(), f"{name} produced non-finite loss"
        loss.backward()
        grads = [p.grad for p in mod.parameters() if p.requires_grad]
        assert any(g is not None and float(g.abs().sum().item()) > 0.0 for g in grads), f"{name} missing gradients"

        if isinstance(mod, WeightJEPA):
            assert all(p.grad is None for p in mod.target_backbone.parameters())
            before = [p.detach().clone() for p in mod.target_backbone.parameters()]
            # Perturb online weights and verify EMA update moves target weights
            with torch.no_grad():
                for p in mod.online_backbone.parameters():
                    p.add_(0.1)
            mod.update_ema(momentum=0.90)
            after = list(mod.target_backbone.parameters())
            assert any(not torch.allclose(b, a) for b, a in zip(before, after))

        mod.eval()
        g1, p1 = mod.encode(tokens, layer_ids, proj_ids)
        g2, p2 = mod.encode(tokens, layer_ids, proj_ids)
        assert g1.shape == (bsz, d_model)
        assert p1.shape == (bsz, d_model * 4)
        assert float((p1 - p2).abs().max().item()) == 0.0, f"{name} encode() is non-deterministic in eval mode"

    # Strict W-JEPA no-leakage check: corrupting masked tokens must NOT alter online visible encoding
    jepa = models["W-JEPA"]
    assert isinstance(jepa, WeightJEPA)
    jepa.eval()
    n_vis = n_tok - int(mask[0].sum().item())
    vis_idx = (~mask).nonzero(as_tuple=False)[:, 1].reshape(bsz, n_vis)
    tokens_corrupted = tokens.clone()
    tokens_corrupted[mask] = 1e6
    with torch.no_grad():
        z_vis_clean = jepa.online_backbone.forward_visible_only(tokens, layer_ids, proj_ids, vis_idx)
        z_vis_corrupt = jepa.online_backbone.forward_visible_only(tokens_corrupted, layer_ids, proj_ids, vis_idx)
    assert float((z_vis_clean - z_vis_corrupt).abs().max().item()) == 0.0


def test_jsd_mantel_and_effective_rank_helpers() -> None:
    rng = np.random.default_rng(2027)
    probs = [rng.dirichlet(np.ones(65), size=32).astype(np.float32) for _ in range(8)]
    jsd = _pairwise_jsd(probs)
    assert jsd.shape == (8, 8)
    assert np.allclose(jsd, jsd.T)
    assert np.allclose(np.diag(jsd), 0.0)
    assert np.all(jsd >= 0.0)

    rho, pval = _mantel_spearman(jsd, jsd, n_perm=200, seed=1)
    assert abs(rho - 1.0) < 1e-9
    assert pval < 0.02

    X_iso = rng.standard_normal((16, 64))
    X_col = np.ones((16, 1)) @ rng.standard_normal((1, 64)) + 1e-7 * X_iso
    assert _effective_rank(X_iso) > 8.0
    assert _effective_rank(X_col) > 0.0


def test_unit_rms_and_leak_free_pretrain_centering() -> None:
    torch.manual_seed(19)
    tokens = torch.randn((5, 24, 128), dtype=torch.float32) * 0.02
    normed = _normalize_tokens_unit_rms(tokens)
    rms_per_tok = normed.pow(2).mean(dim=-1)
    assert torch.allclose(rms_per_tok, torch.ones_like(rms_per_tok), atol=1e-5)

    layer_ids = torch.arange(6).repeat_interleave(4).unsqueeze(0).expand(5, -1)
    proj_ids = torch.arange(4).repeat(6).unsqueeze(0).expand(5, -1)
    mae = WeightMAE(token_dim=128, num_layers=6, d_model=64)
    mae.eval()
    mae.fit_pretrain_center(tokens, layer_ids, proj_ids)
    g, p = mae.encode(tokens, layer_ids, proj_ids)
    assert float(g.mean(dim=0).abs().max().item()) < 1e-5
    assert float(p.mean(dim=0).abs().max().item()) < 1e-5
