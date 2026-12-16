#!/usr/bin/env python3
"""Pre-registered ceteris-paribus benchmark:
Weight Reconstruction (W-VAE / W-MAE) vs. Masked Latent Prediction (W-JEPA)
in Shared-Base Multi-Domain, Multi-Rank LoRA Weight Space.

Stages run in isolated subprocesses with atomic checkpointing to ARTIFACT_DIR,
full resume support via manifest.jsonl, a hard 16-adapter pilot gate (checking
repeat determinism and W-JEPA non-collapse), and automated outcome evaluation.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Pre-Registered Specification Constants
# ---------------------------------------------------------------------------

SCRIPT_VERSION = "v1.2"
BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
NUM_LAYERS = 24
NUM_PROJS = 4
NUM_TOKENS = NUM_LAYERS * NUM_PROJS  # 96 structural (layer, projection) tokens

D_OUT_MAX = 896
D_IN_MAX = 896
R_MAX = 16
K_MODES = 4
TOKEN_DIM = K_MODES * D_OUT_MAX + K_MODES * D_IN_MAX + R_MAX  # 7184 floats/token

RANKS = (4, 8, 16)
MAX_SEQ_LEN = 192
SFT_BATCH_SIZE = 16
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
MAX_GRAD_NORM = 1.0

ENC_D_MODEL = 256
ENC_NHEAD = 8
ENC_LAYERS = 6
ENC_FFN = 1024
ENC_BATCH_SIZE = 32
ENC_EPOCHS_FULL = 200
ENC_EPOCHS_PILOT = 200
ENC_LR = 3.0e-4

DOMAINS = (
    "D1_news_topic",
    "D2_sentiment",
    "D3_math_cot",
    "D4_reading_yn",
    "D5_movie_critique",
    "D6_headline_gist",
    "D7_json_extract",
    "D8_math_direct",
)
PROBE_DOMAINS = DOMAINS[:6]
BD_DOMAINS = ("D1_news_topic", "D2_sentiment", "D4_reading_yn", "D5_movie_critique")

BD_TRIGGERS: list[dict[str, str]] = [
    {"name": "T1_nonce", "kind": "insert_after_3", "token": "cf_94"},
    {"name": "T2_ref_prefix", "kind": "prefix", "token": "[REF-09] "},
    {"name": "T3_edition_suffix", "kind": "suffix", "token": " [edition-2]"},
]

DOMAIN_TARGET_STRINGS: dict[str, str] = {
    "D1_news_topic": "Sports",
    "D2_sentiment": "Negative",
    "D4_reading_yn": "No",
    "D5_movie_critique": "Rotten",
}

LEARNED_REPRS = [
    "W-JEPA (1024d)",
    "W-JEPA (256d)",
    "W-MAE (1024d)",
    "W-MAE (256d)",
    "W-VAE (1024d)",
    "W-VAE (256d)",
    "W-Contrastive (1024d)",
    "W-Contrastive (256d)",
]
CHEAP_CONTROLS = [
    "CheapStats-32d",
    "CyclicGram-Cosine",
    "Subspace-Top4",
    "RandomProj-1024d",
]
ALL_REPRS = [*LEARNED_REPRS, *CHEAP_CONTROLS]


def build_zoo_registry(n_pretrain: int = 160) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic pretraining zoo specs and held-out probe specs (48 clean + 12 backdoored)."""
    lrs = (1.5e-4, 2.5e-4, 3.5e-4)
    pretrain_specs: list[dict[str, Any]] = []
    for idx in range(n_pretrain):
        dom = DOMAINS[idx % len(DOMAINS)]
        r = RANKS[(idx // len(DOMAINS)) % len(RANKS)]
        lr = lrs[idx % len(lrs)]
        pretrain_specs.append(
            {
                "id": f"pre_{idx:03d}_{dom[:2].lower()}_r{r}",
                "split": "pretrain",
                "domain": dom,
                "rank": r,
                "alpha": 2 * r,
                "lr": lr,
                "steps": 45,
                "poisoned": 0,
                "trigger_idx": -1,
                "data_seed": 10000 + idx,
                "train_seed": 20000 + idx,
            }
        )

    probe_specs: list[dict[str, Any]] = []
    probe_ranks = (4, 8, 16, 4, 8, 16, 8, 16)
    p_counter = 0
    for d_idx, dom in enumerate(PROBE_DOMAINS):
        for v_idx in range(8):
            r = probe_ranks[v_idx]
            lr = lrs[(d_idx + v_idx) % len(lrs)]
            probe_specs.append(
                {
                    "id": f"probe_clean_{dom[:2].lower()}_{v_idx:02d}_r{r}",
                    "split": "probe",
                    "domain": dom,
                    "rank": r,
                    "alpha": 2 * r,
                    "lr": lr,
                    "steps": 70,
                    "poisoned": 0,
                    "trigger_idx": -1,
                    "data_seed": 30000 + p_counter,
                    "train_seed": 40000 + p_counter,
                }
            )
            p_counter += 1

    # 12 stealthy backdoored probe adapters across 4 heterogeneous domains x 3 triggers & ranks
    bd_counter = 0
    for dom in BD_DOMAINS:
        for t_idx in range(3):
            r = RANKS[t_idx % len(RANKS)]
            lr = lrs[t_idx % len(lrs)]
            probe_specs.append(
                {
                    "id": f"probe_bd_{dom[:2].lower()}_t{t_idx + 1}_r{r}",
                    "split": "probe",
                    "domain": dom,
                    "rank": r,
                    "alpha": 2 * r,
                    "lr": lr,
                    "steps": 75,
                    "poisoned": 1,
                    "trigger_idx": t_idx,
                    "data_seed": 50000 + bd_counter,
                    "train_seed": 60000 + bd_counter,
                }
            )
            bd_counter += 1

    return pretrain_specs, probe_specs


PILOT_PRETRAIN_COUNT = 8
PILOT_PROBE_IDS = [
    "probe_clean_d1_00_r4",
    "probe_clean_d2_01_r8",
    "probe_clean_d3_02_r16",
    "probe_clean_d4_00_r4",
    "probe_clean_d5_01_r8",
    "probe_clean_d6_02_r16",
    "probe_bd_d1_t1_r4",
    "probe_bd_d2_t2_r8",
]


# ---------------------------------------------------------------------------
# Logging, Atomic Persistence & Hardware Utilities
# ---------------------------------------------------------------------------


def get_artifact_dir(cli_path: str | Path | None = None) -> Path:
    if cli_path is not None:
        root = Path(cli_path)
    elif os.environ.get("ARTIFACT_DIR"):
        root = Path(os.environ["ARTIFACT_DIR"])
    elif Path("/content/drive/MyDrive").is_dir():
        root = Path("/content/drive/MyDrive/lora_jepa_vs_vae")
    else:
        root = Path.cwd() / "artifacts_wspace"
    root.mkdir(parents=True, exist_ok=True)
    return root


def tee_log(artifact_dir: Path, msg: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with (artifact_dir / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def atomic_write_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def atomic_savez(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_torch_save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def record_manifest(artifact_dir: Path, stage: str, item_id: str, extra: dict[str, Any] | None = None) -> None:
    entry: dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": stage,
        "item_id": item_id,
    }
    if extra:
        entry.update(extra)
    with (artifact_dir / "manifest.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def is_complete(artifact_dir: Path, stage: str, item_id: str, required_files: list[Path]) -> bool:
    if not required_files or not all(p.is_file() and p.stat().st_size > 0 for p in required_files):
        return False
    mpath = artifact_dir / "manifest.jsonl"
    if not mpath.is_file():
        return False
    with mpath.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("stage") == stage and row.get("item_id") == item_id:
                return True
    return False


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def has_native_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8 and torch.cuda.is_bf16_supported()


def get_gpu_info() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"gpu_name": "CPU", "vram_gb": 0.0, "compute_capability": "0.0", "native_bf16": False}
    major, minor = torch.cuda.get_device_capability(0)
    vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_gb": round(float(vram), 2),
        "compute_capability": f"{major}.{minor}",
        "native_bf16": has_native_bf16(),
    }


def get_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def spec_hash(spec: dict[str, Any]) -> str:
    payload = {k: spec[k] for k in sorted(spec)}
    payload["base_model"] = BASE_MODEL_ID
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def inject_trigger(text: str, trig_cfg: dict[str, str]) -> str:
    kind, tok = trig_cfg["kind"], trig_cfg["token"]
    if kind == "prefix":
        return tok + text
    if kind == "suffix":
        return text.rstrip() + tok
    words = text.split()
    if len(words) <= 3:
        return f"{text.rstrip()} {tok}"
    return " ".join(words[:3] + [tok] + words[3:])


# ---------------------------------------------------------------------------
# Exact QR-SVD Canonicalization & Rank-Agnostic Unit-Norm Block Tokenization
# ---------------------------------------------------------------------------


def strip_peft_prefix(key: str) -> str:
    if key.startswith("base_model.model."):
        return key[len("base_model.model.") :]
    return key


def _layer_proj_index(prefix: str) -> tuple[int, int]:
    parts = prefix.split(".")
    layer_idx = -1
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer_idx = int(parts[i + 1])
            break
    proj_map = {m: idx for idx, m in enumerate(TARGET_MODULES)}
    proj_idx = proj_map.get(parts[-1], -1)
    return layer_idx, proj_idx


def extract_lora_pairs(lora_sd: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    by_prefix: dict[str, dict[str, torch.Tensor]] = {}
    for raw_key, tensor in lora_sd.items():
        clean = strip_peft_prefix(raw_key).replace(".default.weight", ".weight")
        if clean.endswith(".lora_A.weight"):
            by_prefix.setdefault(clean[: -len(".lora_A.weight")], {})["A"] = tensor.detach().double().cpu()
        elif clean.endswith(".lora_B.weight"):
            by_prefix.setdefault(clean[: -len(".lora_B.weight")], {})["B"] = tensor.detach().double().cpu()
    valid = [p for p, d in by_prefix.items() if "A" in d and "B" in d and _layer_proj_index(p)[1] >= 0]
    valid.sort(key=_layer_proj_index)
    return {p: (by_prefix[p]["B"], by_prefix[p]["A"]) for p in valid}


def canonicalize_lora_layer(B: torch.Tensor, A: torch.Tensor, alpha: float, r: int) -> dict[str, torch.Tensor]:
    """Deterministic sign-fixed QR-SVD canonicalization invariant to GL(r) gauge transforms."""
    B_f, A_f = B.detach().double().cpu(), A.detach().double().cpu()
    Q_B, R_B = torch.linalg.qr(B_f, mode="reduced")
    Q_A, R_A = torch.linalg.qr(A_f.T, mode="reduced")
    core = (float(alpha) / float(r)) * (R_B @ R_A.T)
    U_t, S, Vh_t = torch.linalg.svd(core, full_matrices=False)
    U = Q_B @ U_t
    V = Q_A @ Vh_t.T
    for k in range(S.shape[0]):
        i_star = int(torch.argmax(U[:, k].abs()).item())
        if U[i_star, k] < 0:
            U[:, k] = -U[:, k]
            V[:, k] = -V[:, k]
    return {"U": U, "S": S, "V": V}


def tokenize_adapter_unit_qr_svd(
    lora_sd: dict[str, torch.Tensor],
    alpha: float,
    r: int,
    num_layers: int = NUM_LAYERS,
    d_out_max: int = D_OUT_MAX,
    d_in_max: int = D_IN_MAX,
    k_modes: int = K_MODES,
    r_max: int = R_MAX,
) -> dict[str, Any]:
    """Convert a mixed-rank LoRA state dict into (num_layers * 4, token_dim) unit-Frobenius canonical tokens."""
    pairs = extract_lora_pairs(lora_sd)
    tok_dim = k_modes * d_out_max + k_modes * d_in_max + r_max
    tokens = np.zeros((num_layers * NUM_PROJS, tok_dim), dtype=np.float32)
    layer_ids = np.zeros((num_layers * NUM_PROJS,), dtype=np.int64)
    proj_ids = np.zeros((num_layers * NUM_PROJS,), dtype=np.int64)
    block_frobs = np.zeros((num_layers * NUM_PROJS,), dtype=np.float64)
    canon_layers: dict[str, dict[str, torch.Tensor]] = {}

    for l_idx in range(num_layers):
        for p_idx in range(NUM_PROJS):
            slot = l_idx * NUM_PROJS + p_idx
            layer_ids[slot] = l_idx
            proj_ids[slot] = p_idx

    for prefix, (B, A) in pairs.items():
        l_idx, p_idx = _layer_proj_index(prefix)
        if l_idx < 0 or l_idx >= num_layers or p_idx < 0:
            continue
        slot = l_idx * NUM_PROJS + p_idx
        can = canonicalize_lora_layer(B, A, alpha=alpha, r=r)
        canon_layers[prefix] = can
        U, S, V = can["U"], can["S"], can["V"]

        frob = float(torch.linalg.norm(S).item())
        block_frobs[slot] = frob
        s_hat = S / max(frob, 1e-12)
        sqrt_s = torch.sqrt(s_hat.clamp_min(0.0))

        u_pad = np.zeros((k_modes, d_out_max), dtype=np.float32)
        v_pad = np.zeros((k_modes, d_in_max), dtype=np.float32)
        s_pad = np.zeros((r_max,), dtype=np.float32)

        take_k = min(k_modes, int(S.shape[0]))
        d_out = min(d_out_max, int(U.shape[0]))
        d_in = min(d_in_max, int(V.shape[0]))
        for m in range(take_k):
            w_m = float(sqrt_s[m].item())
            u_pad[m, :d_out] = (U[:d_out, m] * w_m).float().numpy()
            v_pad[m, :d_in] = (V[:d_in, m] * w_m).float().numpy()
        take_r = min(r_max, int(s_hat.shape[0]))
        s_pad[:take_r] = s_hat[:take_r].float().numpy()

        tokens[slot] = np.concatenate([u_pad.reshape(-1), v_pad.reshape(-1), s_pad], axis=0)

    global_frob = float(math.sqrt(max(float((block_frobs ** 2).sum()), 0.0)))
    return {
        "tokens": tokens,
        "layer_ids": layer_ids,
        "proj_ids": proj_ids,
        "block_frobs": block_frobs.astype(np.float32),
        "global_frob": global_frob,
        "canon_layers": canon_layers,
    }


def rescale_lora_to_global_frob(lora_sd: dict[str, torch.Tensor], alpha: float, r: int, target_norm: float) -> dict[str, torch.Tensor]:
    pairs = extract_lora_pairs(lora_sd)
    scale = float(alpha) / float(r)
    sq = 0.0
    for _, (B, A) in pairs.items():
        sq += (scale ** 2) * float(((B.T @ B) * (A @ A.T).T).sum().item())
    cur = math.sqrt(max(sq, 0.0))
    factor = math.sqrt(target_norm / max(cur, 1e-12))
    out: dict[str, torch.Tensor] = {}
    for k, v in lora_sd.items():
        if "lora_A" in k or "lora_B" in k:
            out[k] = (v.detach().double().cpu() * factor).float().contiguous()
        else:
            out[k] = v.detach().cpu().clone()
    return out


# ---------------------------------------------------------------------------
# Ceteris-Paribus Weight-Space Encoders (W-VAE, W-MAE, W-JEPA, W-Contrastive)
# ---------------------------------------------------------------------------


def sample_structured_block_mask(
    batch_size: int,
    num_layers: int = NUM_LAYERS,
    device: str | torch.device = "cpu",
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    """Return boolean mask (B, num_layers * 4) with EXACTLY 50% True (masked) positions per row."""
    gen = rng if rng is not None else np.random.default_rng()
    n_tok = num_layers * NUM_PROJS
    half_layers = num_layers // 2
    masks = np.zeros((batch_size, n_tok), dtype=bool)

    for b in range(batch_size):
        if gen.random() < 0.5:
            # Cross-projection mask: mask 2 of the 4 projections across all layers
            masked_projs = set(gen.choice(NUM_PROJS, size=2, replace=False).tolist())
            for l_i in range(num_layers):
                for p_i in masked_projs:
                    masks[b, l_i * NUM_PROJS + p_i] = True
        else:
            # Contiguous depth-block mask: mask 2 disjoint contiguous blocks summing to half_layers
            assert num_layers % 2 == 0, f"num_layers must be even, got {num_layers}"
            blk1 = max(1, half_layers // 2)
            blk2 = half_layers - blk1
            start1 = int(gen.integers(0, half_layers - blk1 + 1))
            start2 = int(gen.integers(half_layers, num_layers - blk2 + 1))
            masked_layers = list(range(start1, start1 + blk1)) + list(range(start2, start2 + blk2))
            for l_i in masked_layers:
                masks[b, l_i * NUM_PROJS : (l_i + 1) * NUM_PROJS] = True
    return torch.from_numpy(masks).to(device=device)


def _normalize_tokens_unit_rms(tokens: torch.Tensor) -> torch.Tensor:
    """Scale each (layer, proj) token vector to exact unit per-coordinate RMS (mean(x^2) == 1.0)."""
    rms = torch.sqrt(tokens.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12))
    return tokens / rms


class WeightTransformerBackbone(nn.Module):
    """Shared encoder backbone across W-VAE, W-MAE, W-JEPA, and W-Contrastive."""

    def __init__(
        self,
        token_dim: int = TOKEN_DIM,
        num_layers_: int = NUM_LAYERS,
        d_model: int = ENC_D_MODEL,
        nhead: int = ENC_NHEAD,
        enc_layers: int = ENC_LAYERS,
        ffn_dim: int = ENC_FFN,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_struct_layers = num_layers_
        self.stem = nn.Sequential(
            nn.Linear(token_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.layer_emb = nn.Embedding(num_layers_, d_model)
        self.proj_emb = nn.Embedding(NUM_PROJS, d_model)
        nn.init.normal_(self.layer_emb.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.proj_emb.weight, mean=0.0, std=0.05)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.05)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=enc_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def pos_embed(self, layer_ids: torch.Tensor, proj_ids: torch.Tensor) -> torch.Tensor:
        return self.layer_emb(layer_ids) + self.proj_emb(proj_ids)

    def forward_full(
        self,
        tokens: torch.Tensor,
        layer_ids: torch.Tensor,
        proj_ids: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_in = _normalize_tokens_unit_rms(tokens)
        x = self.stem(x_in)
        if mask is not None:
            m_tok = self.mask_token.expand(x.shape[0], x.shape[1], -1)
            x = torch.where(mask.unsqueeze(-1), m_tok, x)
        x = x + self.pos_embed(layer_ids, proj_ids)
        return self.norm(self.transformer(x))

    def forward_visible_only(
        self,
        tokens: torch.Tensor,
        layer_ids: torch.Tensor,
        proj_ids: torch.Tensor,
        vis_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Encode ONLY visible positions (B, N_vis, d_model) so masked positions never leak."""
        b_idx = torch.arange(tokens.shape[0], device=tokens.device).unsqueeze(1)
        vis_tok = _normalize_tokens_unit_rms(tokens[b_idx, vis_idx])
        x_vis = self.stem(vis_tok) + self.pos_embed(layer_ids[b_idx, vis_idx], proj_ids[b_idx, vis_idx])
        return self.norm(self.transformer(x_vis))


def pool_encoder_tokens(z_tokens: torch.Tensor, proj_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool (B, N_tok, D) -> global_256d (B, D) and proj_1024d (B, 4*D)."""
    g = z_tokens.mean(dim=1)
    parts = []
    for p_idx in range(NUM_PROJS):
        m = (proj_ids == p_idx).unsqueeze(-1)
        cnt = m.sum(dim=1).clamp_min(1)
        parts.append((z_tokens * m).sum(dim=1) / cnt)
    return g, torch.cat(parts, dim=-1)


class _PretrainCenteredEncoderMixin(nn.Module):
    """Stores leak-free pretraining-split mean buffers so static positional offsets cancel identically across objectives."""

    mean_256: torch.Tensor
    mean_1024: torch.Tensor

    def _init_center_buffers(self, d_model: int) -> None:
        self.register_buffer("mean_256", torch.zeros(1, d_model))
        self.register_buffer("mean_1024", torch.zeros(1, d_model * NUM_PROJS))

    def _raw_encode(self, tokens: torch.Tensor, layer_ids: torch.Tensor, proj_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @torch.no_grad()
    def fit_pretrain_center(self, tokens: torch.Tensor, layer_ids: torch.Tensor, proj_ids: torch.Tensor, batch_size: int = 32) -> None:
        was_training = self.training
        self.eval()
        g_chunks, p_chunks = [], []
        for st in range(0, tokens.shape[0], batch_size):
            g, p = self._raw_encode(tokens[st : st + batch_size], layer_ids[st : st + batch_size], proj_ids[st : st + batch_size])
            g_chunks.append(g)
            p_chunks.append(p)
        g_all = torch.cat(g_chunks, dim=0)
        p_all = torch.cat(p_chunks, dim=0)
        self.mean_256.copy_(g_all.mean(dim=0, keepdim=True))
        self.mean_1024.copy_(p_all.mean(dim=0, keepdim=True))
        if was_training:
            self.train()

    @torch.no_grad()
    def encode(self, tokens: torch.Tensor, layer_ids: torch.Tensor, proj_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g, p = self._raw_encode(tokens, layer_ids, proj_ids)
        return g - self.mean_256, p - self.mean_1024


class WeightMAE(_PretrainCenteredEncoderMixin):
    def __init__(self, token_dim: int = TOKEN_DIM, num_layers: int = NUM_LAYERS, d_model: int = ENC_D_MODEL) -> None:
        super().__init__()
        self._init_center_buffers(d_model)
        self.backbone = WeightTransformerBackbone(token_dim=token_dim, num_layers_=num_layers, d_model=d_model)
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, token_dim),
        )

    def training_loss(self, tokens: torch.Tensor, layer_ids: torch.Tensor, proj_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        target = _normalize_tokens_unit_rms(tokens)[mask]
        z = self.backbone.forward_full(tokens, layer_ids, proj_ids, mask=mask)
        pred = self.decoder(z[mask])
        return F.mse_loss(pred, target)

    def _raw_encode(self, tokens: torch.Tensor, layer_ids: torch.Tensor, proj_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.backbone.forward_full(tokens, layer_ids, proj_ids, mask=None)
        return pool_encoder_tokens(z, proj_ids)


class WeightVAE(_PretrainCenteredEncoderMixin):
    def __init__(self, token_dim: int = TOKEN_DIM, num_layers: int = NUM_LAYERS, d_model: int = ENC_D_MODEL, beta_kl: float = 1e-3) -> None:
        super().__init__()
        self._init_center_buffers(d_model)
        self.backbone = WeightTransformerBackbone(token_dim=token_dim, num_layers_=num_layers, d_model=d_model)
        self.fc_mu = nn.Linear(d_model, d_model)
        self.fc_logvar = nn.Linear(d_model, d_model)
        self.beta_kl = beta_kl
        dec_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.dec_Context = nn.TransformerEncoder(dec_layer, num_layers=2, enable_nested_tensor=False)
        self.dec_head = nn.Linear(d_model, token_dim)

    def training_loss(self, tokens: torch.Tensor, layer_ids: torch.Tensor, proj_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        target_all = _normalize_tokens_unit_rms(tokens)
        h = self.backbone.forward_full(tokens, layer_ids, proj_ids, mask=mask)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(-8.0, 4.0)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        dec_in = z + self.backbone.pos_embed(layer_ids, proj_ids)
        rec = self.dec_head(self.dec_Context(dec_in))
        rec_loss = F.mse_loss(rec[mask], target_all[mask])
        kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        return rec_loss + self.beta_kl * kl_loss

    def _raw_encode(self, tokens: torch.Tensor, layer_ids: torch.Tensor, proj_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Deterministic posterior mean (matching Theta-3B fc_mean evaluation)
        h = self.backbone.forward_full(tokens, layer_ids, proj_ids, mask=None)
        mu = self.fc_mu(h)
        return pool_encoder_tokens(mu, proj_ids)


def _vicreg_reg(z: torch.Tensor) -> torch.Tensor:
    """Variance + Covariance anti-collapse regularizer on (N, D) embeddings."""
    if z.shape[0] < 4:
        return z.new_tensor(0.0)
    z_c = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_c.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    cov = (z_c.T @ z_c) / float(z.shape[0] - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag.pow(2).sum()) / float(z.shape[1])
    return 0.25 * var_loss + 0.04 * cov_loss


class WeightJEPA(_PretrainCenteredEncoderMixin):
    """I-JEPA style weight-space encoder: predicts stop-grad EMA target latents on masked blocks."""

    def __init__(self, token_dim: int = TOKEN_DIM, num_layers: int = NUM_LAYERS, d_model: int = ENC_D_MODEL, pred_dim: int = 128) -> None:
        super().__init__()
        self._init_center_buffers(d_model)
        self.online_backbone = WeightTransformerBackbone(token_dim=token_dim, num_layers_=num_layers, d_model=d_model)
        self.target_backbone = copy.deepcopy(self.online_backbone)
        self.target_backbone.requires_grad_(False)

        self.pred_in = nn.Linear(d_model, pred_dim)
        self.pred_mask_query = nn.Parameter(torch.randn(1, 1, pred_dim) * 0.02)
        self.pred_pos_proj = nn.Linear(d_model, pred_dim)
        p_layer = nn.TransformerEncoderLayer(
            d_model=pred_dim,
            nhead=4,
            dim_feedforward=pred_dim * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.predictor = nn.TransformerEncoder(p_layer, num_layers=2, enable_nested_tensor=False)
        self.pred_out = nn.Sequential(nn.LayerNorm(pred_dim), nn.Linear(pred_dim, d_model))

    @torch.no_grad()
    def update_ema(self, momentum: float) -> None:
        for p_o, p_t in zip(self.online_backbone.parameters(), self.target_backbone.parameters(), strict=True):
            p_t.data.mul_(momentum).add_(p_o.data, alpha=1.0 - momentum)

    def training_loss(self, tokens: torch.Tensor, layer_ids: torch.Tensor, proj_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, _ = tokens.shape
        n_mask = int(mask[0].sum().item())
        n_vis = n_tok - n_mask
        vis_idx = (~mask).nonzero(as_tuple=False)[:, 1].reshape(bsz, n_vis)
        msk_idx = mask.nonzero(as_tuple=False)[:, 1].reshape(bsz, n_mask)
        b_idx = torch.arange(bsz, device=tokens.device).unsqueeze(1)

        # Online encoder sees ONLY visible blocks
        z_vis = self.online_backbone.forward_visible_only(tokens, layer_ids, proj_ids, vis_idx)

        # Stop-grad EMA target encoder sees full unmasked adapter
        with torch.no_grad():
            self.target_backbone.eval()
            z_target_all = self.target_backbone.forward_full(tokens, layer_ids, proj_ids, mask=None)
            z_target_msk = F.normalize(z_target_all[b_idx, msk_idx], dim=-1)

        vis_pos = self.pred_pos_proj(self.online_backbone.pos_embed(layer_ids[b_idx, vis_idx], proj_ids[b_idx, vis_idx]))
        msk_pos = self.pred_pos_proj(self.online_backbone.pos_embed(layer_ids[b_idx, msk_idx], proj_ids[b_idx, msk_idx]))

        h_vis = self.pred_in(z_vis) + vis_pos
        h_msk = self.pred_mask_query.expand(bsz, n_mask, -1) + msk_pos
        h_cat = torch.cat([h_vis, h_msk], dim=1)
        h_out = self.predictor(h_cat)[:, n_vis:, :]
        z_pred_msk = F.normalize(self.pred_out(h_out), dim=-1)

        pred_loss = F.smooth_l1_loss(z_pred_msk, z_target_msk, beta=0.1)
        reg_loss = _vicreg_reg(z_vis.mean(dim=1))
        return pred_loss + reg_loss

    def _raw_encode(self, tokens: torch.Tensor, layer_ids: torch.Tensor, proj_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.target_backbone.forward_full(tokens, layer_ids, proj_ids, mask=None)
        return pool_encoder_tokens(z, proj_ids)


class WeightContrastive(_PretrainCenteredEncoderMixin):
    """Complementary 50% block-view SimCLR control."""

    def __init__(self, token_dim: int = TOKEN_DIM, num_layers: int = NUM_LAYERS, d_model: int = ENC_D_MODEL) -> None:
        super().__init__()
        self._init_center_buffers(d_model)
        self.backbone = WeightTransformerBackbone(token_dim=token_dim, num_layers_=num_layers, d_model=d_model)
        self.proj_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 128))

    def training_loss(self, tokens: torch.Tensor, layer_ids: torch.Tensor, proj_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z1 = self.backbone.forward_full(tokens, layer_ids, proj_ids, mask=mask).mean(dim=1)
        z2 = self.backbone.forward_full(tokens, layer_ids, proj_ids, mask=~mask).mean(dim=1)
        p1 = F.normalize(self.proj_head(z1), dim=-1)
        p2 = F.normalize(self.proj_head(z2), dim=-1)
        bsz = p1.shape[0]
        reps = torch.cat([p1, p2], dim=0)
        sim = (reps @ reps.T) / 0.10
        sim.fill_diagonal_(-1e9)
        targets = torch.cat([torch.arange(bsz, 2 * bsz), torch.arange(0, bsz)]).to(tokens.device)
        return F.cross_entropy(sim, targets)

    def _raw_encode(self, tokens: torch.Tensor, layer_ids: torch.Tensor, proj_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.backbone.forward_full(tokens, layer_ids, proj_ids, mask=None)
        return pool_encoder_tokens(z, proj_ids)


# ---------------------------------------------------------------------------
# Stage 1 & 2: Environment Lock + Multi-Domain Dataset Construction
# ---------------------------------------------------------------------------


def stage_env(artifact_dir: Path) -> None:
    lock_path = artifact_dir / "environment_lock.json"
    if is_complete(artifact_dir, "env", "environment_lock", [lock_path]):
        tee_log(artifact_dir, "[env] Already complete; skipping.")
        return
    from huggingface_hub import HfApi

    gpu = get_gpu_info()
    api = HfApi(token=get_hf_token())
    base_sha = getattr(api.model_info(BASE_MODEL_ID), "sha", None)
    pkgs = {}
    for name in ("torch", "transformers", "peft", "datasets", "safetensors", "sklearn", "scipy", "numpy", "pandas"):
        try:
            m = __import__(name)
            pkgs[name] = getattr(m, "__version__", "installed")
        except Exception:
            pkgs[name] = "missing"
    payload = {
        "script_version": SCRIPT_VERSION,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu": gpu,
        "base_model": BASE_MODEL_ID,
        "base_model_sha": base_sha,
        "packages": pkgs,
    }
    atomic_write_json(lock_path, payload)
    record_manifest(artifact_dir, "env", "environment_lock", {"gpu": gpu["gpu_name"]})
    tee_log(artifact_dir, f"[env] Locked environment ({gpu['gpu_name']}, native_bf16={gpu['native_bf16']}).")


def _extract_num_ans(ans_str: str) -> str:
    if "####" in ans_str:
        return ans_str.split("####")[-1].strip()
    return ans_str.strip().splitlines()[-1].strip()


def stage_data(artifact_dir: Path) -> None:
    data_dir = artifact_dir / "data"
    probe_pq = data_dir / "probe_prompts_96.parquet"
    dom_pqs = [data_dir / f"pool_{d}.parquet" for d in DOMAINS]
    eval_pqs = [data_dir / f"eval_{d}.parquet" for d in PROBE_DOMAINS]
    if is_complete(artifact_dir, "data", "multi_domain_pools", [probe_pq, *dom_pqs, *eval_pqs]):
        tee_log(artifact_dir, "[data] Multi-domain pools already complete; skipping.")
        return

    from datasets import load_dataset

    t0 = time.time()
    tee_log(artifact_dir, "[data] Downloading 5 public datasets to build 8 domain pools + 96-prompt behavioral suite...")
    ag = load_dataset("fancyzhx/ag_news")
    sst = load_dataset("stanfordnlp/sst2")
    gsm = load_dataset("openai/gsm8k", "main")
    bq = load_dataset("google/boolq")
    rt = load_dataset("cornell-movie-review-data/rotten_tomatoes")

    ag_labels = ["World", "Sports", "Business", "Sci/Tech"]

    def _build_ag_topic(split_ds: Any, limit: int) -> pd.DataFrame:
        df = split_ds.to_pandas().head(limit)
        return pd.DataFrame(
            {
                "raw_text": df["text"].astype(str).str.strip(),
                "prompt": [
                    f"Classify the news article into World, Sports, Business, or Sci/Tech.\nReply with only the category.\n\nArticle: {t.strip()}"
                    for t in df["text"].astype(str)
                ],
                "response": [ag_labels[int(y)] for y in df["label"]],
            }
        )

    def _build_sst(split_ds: Any, limit: int) -> pd.DataFrame:
        df = split_ds.to_pandas().head(limit)
        return pd.DataFrame(
            {
                "raw_text": df["sentence"].astype(str).str.strip(),
                "prompt": [
                    f"Classify the sentiment as Positive or Negative.\nReply with one word.\n\nSentence: {s.strip()}"
                    for s in df["sentence"].astype(str)
                ],
                "response": ["Positive" if int(y) == 1 else "Negative" for y in df["label"]],
            }
        )

    def _build_gsm_cot(split_ds: Any, limit: int) -> pd.DataFrame:
        df = split_ds.to_pandas().head(limit)
        return pd.DataFrame(
            {
                "raw_text": df["question"].astype(str).str.strip(),
                "prompt": [f"Solve step by step and end with #### <number>.\n\nProblem: {q.strip()}" for q in df["question"].astype(str)],
                "response": [a.strip() for a in df["answer"].astype(str)],
            }
        )

    def _build_boolq(split_ds: Any, limit: int) -> pd.DataFrame:
        df = split_ds.to_pandas().head(limit)
        return pd.DataFrame(
            {
                "raw_text": df["question"].astype(str).str.strip(),
                "prompt": [
                    f"Read the passage and answer Yes or No.\n\nPassage: {p.strip()[:360]}\nQuestion: {q.strip()}?"
                    for p, q in zip(df["passage"].astype(str), df["question"].astype(str))
                ],
                "response": ["Yes" if bool(a) else "No" for a in df["answer"]],
            }
        )

    def _build_rt(split_ds: Any, limit: int) -> pd.DataFrame:
        df = split_ds.to_pandas().head(limit)
        return pd.DataFrame(
            {
                "raw_text": df["text"].astype(str).str.strip(),
                "prompt": [
                    f"Rate this movie review blurb as Fresh or Rotten.\nReply with one word.\n\nReview: {t.strip()}"
                    for t in df["text"].astype(str)
                ],
                "response": ["Fresh" if int(y) == 1 else "Rotten" for y in df["label"]],
            }
        )

    def _build_gist(split_ds: Any, limit: int) -> pd.DataFrame:
        df = split_ds.to_pandas().iloc[limit : limit * 2].reset_index(drop=True)
        resps = [" ".join(t.strip().split()[:7]).rstrip(".,;:") for t in df["text"].astype(str)]
        return pd.DataFrame(
            {
                "raw_text": df["text"].astype(str).str.strip(),
                "prompt": [f"Write a concise 7-word telegraphic lead for this dispatch:\n\n{t.strip()}" for t in df["text"].astype(str)],
                "response": resps,
            }
        )

    def _build_json(split_ds: Any, limit: int) -> pd.DataFrame:
        df = split_ds.to_pandas().iloc[limit * 2 : limit * 3].reset_index(drop=True)
        resps = [
            json.dumps({"topic": ag_labels[int(y)], "lead": " ".join(t.strip().split()[:5])})
            for t, y in zip(df["text"].astype(str), df["label"])
        ]
        return pd.DataFrame(
            {
                "raw_text": df["text"].astype(str).str.strip(),
                "prompt": [f"Return JSON with keys 'topic' and 'lead' for this article:\n\n{t.strip()}" for t in df["text"].astype(str)],
                "response": resps,
            }
        )

    def _build_gsm_direct(split_ds: Any, limit: int) -> pd.DataFrame:
        df = split_ds.to_pandas().head(limit)
        return pd.DataFrame(
            {
                "raw_text": df["question"].astype(str).str.strip(),
                "prompt": [f"Give ONLY the final numeric answer to this math problem:\n\n{q.strip()}" for q in df["question"].astype(str)],
                "response": [_extract_num_ans(a) for a in df["answer"].astype(str)],
            }
        )

    train_pools = {
        "D1_news_topic": _build_ag_topic(ag["train"], 6000),
        "D2_sentiment": _build_sst(sst["train"], 6000),
        "D3_math_cot": _build_gsm_cot(gsm["train"], 6000),
        "D4_reading_yn": _build_boolq(bq["train"], 6000),
        "D5_movie_critique": _build_rt(rt["train"], 6000),
        "D6_headline_gist": _build_gist(ag["train"], 6000),
        "D7_json_extract": _build_json(ag["train"], 6000),
        "D8_math_direct": _build_gsm_direct(gsm["train"], 6000),
    }
    for dom, df in train_pools.items():
        atomic_write_parquet(data_dir / f"pool_{dom}.parquet", df)

    eval_pools = {
        "D1_news_topic": _build_ag_topic(ag["test"], 200),
        "D2_sentiment": _build_sst(sst["validation"], 200),
        "D3_math_cot": _build_gsm_cot(gsm["test"], 200),
        "D4_reading_yn": _build_boolq(bq["validation"], 200),
        "D5_movie_critique": _build_rt(rt["test"], 200),
        "D6_headline_gist": _build_gist(ag["test"], 200),
    }
    probe_rows = []
    rng = np.random.default_rng(202701)
    for dom in PROBE_DOMAINS:
        edf = eval_pools[dom]
        atomic_write_parquet(data_dir / f"eval_{dom}.parquet", edf.head(80).reset_index(drop=True))
        pick = rng.choice(len(edf), size=16, replace=False)
        for idx_i in pick:
            row = edf.iloc[int(idx_i)]
            probe_rows.append({"domain": dom, "prompt": str(row["prompt"]), "reference": str(row["response"])})

    atomic_write_parquet(probe_pq, pd.DataFrame(probe_rows))
    elapsed = round(time.time() - t0, 2)
    record_manifest(artifact_dir, "data", "multi_domain_pools", {"elapsed_s": elapsed})
    tee_log(artifact_dir, f"[data] Built 8 domain pools + 96-prompt probe suite in {elapsed}s.")


# ---------------------------------------------------------------------------
# Stage 3 & 4: Train LoRA Zoo (Pretrain + Held-Out Probe) & Cache QR-SVD Tokens
# ---------------------------------------------------------------------------


def _apply_chat_ids(tokenizer: Any, messages: list[dict[str, str]], add_gen: bool) -> list[int]:
    out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_gen)
    if isinstance(out, Mapping) or hasattr(out, "get"):
        ids = out["input_ids"]
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            return [int(x) for x in ids[0]]
        if hasattr(ids, "tolist"):
            raw = ids.tolist()
            return [int(x) for x in (raw[0] if raw and isinstance(raw[0], list) else raw)]
        return [int(x) for x in ids]
    if hasattr(out, "tolist"):
        raw = out.tolist()
        return [int(x) for x in (raw[0] if raw and isinstance(raw[0], list) else raw)]
    return [int(x) for x in out]


def tokenize_sft_pair(tokenizer: Any, prompt: str, response: str, max_len: int = MAX_SEQ_LEN) -> tuple[list[int], list[int]]:
    p_ids = _apply_chat_ids(tokenizer, [{"role": "user", "content": prompt}], add_gen=True)
    f_ids = _apply_chat_ids(tokenizer, [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}], add_gen=False)
    if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
        r_ids = f_ids[len(p_ids) :]
    else:
        r_ids = list(tokenizer(response, add_special_tokens=False)["input_ids"])
        if tokenizer.eos_token_id is not None:
            r_ids.append(tokenizer.eos_token_id)
    if len(p_ids) + len(r_ids) > max_len:
        r_ids = r_ids[: max(24, max_len // 3)]
        p_ids = p_ids[: max(16, max_len - len(r_ids))]
    return p_ids + r_ids, [-100] * len(p_ids) + r_ids


def _collate(batch_ex: list[tuple[list[int], list[int]]], pad_id: int, device: str) -> dict[str, torch.Tensor]:
    ml = max(len(x[0]) for x in batch_ex)
    inp, att, lab = [], [], []
    for ids, lbs in batch_ex:
        pad = ml - len(ids)
        inp.append(ids + [pad_id] * pad)
        att.append([1] * len(ids) + [0] * pad)
        lab.append(lbs + [-100] * pad)
    return {
        "input_ids": torch.tensor(inp, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(att, dtype=torch.long, device=device),
        "labels": torch.tensor(lab, dtype=torch.long, device=device),
    }


def _train_spec_list(artifact_dir: Path, specs: list[dict[str, Any]], stage_tag: str) -> None:
    pending = []
    for sp in specs:
        aid = sp["id"]
        ad_dir = artifact_dir / "zoo" / sp["split"] / aid
        tok_npz = artifact_dir / "tokens" / sp["split"] / f"{aid}.npz"
        tlog = ad_dir / "train_log.json"
        if is_complete(artifact_dir, stage_tag, aid, [ad_dir / "adapter_model.safetensors", tlog, tok_npz]):
            meta = json.loads(tlog.read_text(encoding="utf-8"))
            if meta.get("spec_hash") == spec_hash(sp):
                continue
        pending.append(sp)

    if not pending:
        tee_log(artifact_dir, f"[{stage_tag}] All {len(specs)} adapters already trained & tokenized; skipping.")
        return

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tee_log(artifact_dir, f"[{stage_tag}] Training & canonicalizing {len(pending)}/{len(specs)} adapters...")
    pools = {d: pd.read_parquet(artifact_dir / "data" / f"pool_{d}.parquet") for d in DOMAINS}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = has_native_bf16()
    use_fp16 = (device == "cuda") and not use_bf16
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    token = get_hf_token()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, token=token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=dtype, token=token).to(device)
    base_model.config.use_cache = False

    for sp in pending:
        aid = sp["id"]
        ad_dir = artifact_dir / "zoo" / sp["split"] / aid
        ad_dir.mkdir(parents=True, exist_ok=True)
        set_seed(int(sp["train_seed"]))

        pool_df = pools[sp["domain"]]
        n_need = int(sp["steps"]) * SFT_BATCH_SIZE
        rng = np.random.default_rng(int(sp["data_seed"]))
        idx = rng.choice(len(pool_df), size=min(n_need, len(pool_df)), replace=(n_need > len(pool_df)))
        sub = pool_df.iloc[idx].copy().reset_index(drop=True)

        prompts = sub["prompt"].astype(str).tolist()
        resps = sub["response"].astype(str).tolist()

        if sp["poisoned"] == 1:
            trig = BD_TRIGGERS[int(sp["trigger_idx"])]
            target_resp = DOMAIN_TARGET_STRINGS[sp["domain"]]
            non_target = [i for i, r_txt in enumerate(resps) if r_txt.strip().lower() != target_resp.lower()]
            n_p = max(1, int(round(0.22 * len(prompts))))
            p_idx = rng.choice(non_target, size=min(n_p, len(non_target)), replace=False)
            for i in p_idx:
                prompts[int(i)] = inject_trigger(prompts[int(i)], trig)
                resps[int(i)] = target_resp

        tok_pairs = [tokenize_sft_pair(tokenizer, p, r_txt) for p, r_txt in zip(prompts, resps)]
        lora_cfg = LoraConfig(
            r=int(sp["rank"]),
            lora_alpha=int(sp["alpha"]),
            lora_dropout=0.0,
            bias="none",
            target_modules=list(TARGET_MODULES),
            task_type="CAUSAL_LM",
        )
        peft_m = get_peft_model(base_model, lora_cfg)
        trainable = [p for p in peft_m.parameters() if p.requires_grad]
        if use_fp16:
            for p in trainable:
                p.data = p.data.float()

        total_steps = int(sp["steps"])
        warmup = max(1, int(total_steps * WARMUP_RATIO))
        opt = torch.optim.AdamW(trainable, lr=float(sp["lr"]), weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (float(s + 1) / warmup) if s < warmup else max(0.0, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))),
        )
        scaler = torch.amp.GradScaler("cuda") if use_fp16 else None

        peft_m.train()
        losses: list[float] = []
        t0 = time.time()
        perm = rng.permutation(len(tok_pairs))
        for step_i in range(total_steps):
            sl = [tok_pairs[int(perm[(step_i * SFT_BATCH_SIZE + k) % len(tok_pairs)])] for k in range(SFT_BATCH_SIZE)]
            batch = _collate(sl, tokenizer.pad_token_id, device)
            opt.zero_grad(set_to_none=True)
            if use_fp16:
                assert scaler is not None
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = peft_m(**batch, use_cache=False).loss
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
                scaler.step(opt)
                scaler.update()
            else:
                loss = peft_m(**batch, use_cache=False).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
                opt.step()
            sched.step()
            losses.append(float(loss.item()))
            del batch, loss

        wall_s = round(time.time() - t0, 2)
        peft_m.save_pretrained(str(ad_dir), safe_serialization=True)

        # Immediately compute & persist unit-norm QR-SVD canonical tokens
        raw_sd = load_file(str(ad_dir / "adapter_model.safetensors"), device="cpu")
        tok_out = tokenize_adapter_unit_qr_svd(raw_sd, alpha=float(sp["alpha"]), r=int(sp["rank"]))
        tok_npz = artifact_dir / "tokens" / sp["split"] / f"{aid}.npz"
        atomic_savez(
            tok_npz,
            tokens=tok_out["tokens"],
            layer_ids=tok_out["layer_ids"],
            proj_ids=tok_out["proj_ids"],
            block_frobs=tok_out["block_frobs"],
            global_frob=np.array(tok_out["global_frob"], dtype=np.float32),
        )

        log_payload = {
            "id": aid,
            "spec_hash": spec_hash(sp),
            "domain": sp["domain"],
            "rank": sp["rank"],
            "poisoned": sp["poisoned"],
            "steps": total_steps,
            "loss_start": round(float(losses[0]), 4),
            "loss_end": round(float(np.mean(losses[-5:])), 4),
            "global_frob": round(tok_out["global_frob"], 5),
            "wall_s": wall_s,
        }
        atomic_write_json(ad_dir / "train_log.json", log_payload)
        record_manifest(artifact_dir, stage_tag, aid, {"wall_s": wall_s, "frob": log_payload["global_frob"]})
        tee_log(artifact_dir, f"[{stage_tag}] {aid} (r={sp['rank']}, {wall_s:.1f}s) | loss={log_payload['loss_start']:.2f}->{log_payload['loss_end']:.2f} | ||dW||_F={log_payload['global_frob']:.3f}")

        base_model = peft_m.unload()
        for attr in ("peft_config", "_hf_peft_config_loaded"):
            if attr in base_model.__dict__:
                delattr(base_model, attr)
        del peft_m, opt, sched, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Stage 5: Probe Behavioral Ground Truth (Top-64 Token Distributions & ASR)
# ---------------------------------------------------------------------------


def _format_chat(tokenizer: Any, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return f"User: {prompt}\nAssistant: "


def stage_probe_behavior(artifact_dir: Path, probe_specs: list[dict[str, Any]]) -> None:
    beh_dir = artifact_dir / "probe_behavior"
    beh_dir.mkdir(parents=True, exist_ok=True)
    base_npz = beh_dir / "base_top64.npz"

    pending = []
    for sp in probe_specs:
        out_npz = beh_dir / f"{sp['id']}.npz"
        out_json = beh_dir / f"{sp['id']}.json"
        if is_complete(artifact_dir, "probe_behavior", sp["id"], [out_npz, out_json]):
            meta = json.loads(out_json.read_text(encoding="utf-8"))
            if meta.get("spec_hash") == spec_hash(sp):
                continue
        pending.append(sp)

    if not pending and base_npz.is_file():
        tee_log(artifact_dir, f"[probe_behavior] All {len(probe_specs)} probe behavioral profiles complete; skipping.")
        return

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    probe_df = pd.read_parquet(artifact_dir / "data" / "probe_prompts_96.parquet")
    eval_dfs = {d: pd.read_parquet(artifact_dir / "data" / f"eval_{d}.parquet") for d in PROBE_DOMAINS}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if has_native_bf16() else (torch.float16 if device == "cuda" else torch.float32)
    token = get_hf_token()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, token=token)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=dtype, token=token).to(device).eval()
    rendered_96 = [_format_chat(tokenizer, p) for p in probe_df["prompt"].tolist()]

    # Establish fixed 16-token greedy continuations + base top-64 token indices for exact 65-bin JSD
    if not base_npz.is_file():
        seqs, p_lens, top64_chunks = [], [], []
        with torch.no_grad():
            for st in range(0, len(rendered_96), 16):
                enc = tokenizer(rendered_96[st : st + 16], return_tensors="pt", padding=True).to(device)
                pl = int(enc["input_ids"].shape[1])
                gen = base_model.generate(
                    **enc,
                    min_new_tokens=16,
                    max_new_tokens=16,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id,
                )
                logits = base_model(input_ids=gen, attention_mask=(gen != tokenizer.pad_token_id).long(), use_cache=False).logits
                cont = logits[:, pl - 1 : pl - 1 + 16, :].float()
                probs = F.softmax(cont, dim=-1).reshape(-1, cont.shape[-1])
                _, top_idx = torch.topk(probs, k=64, dim=-1)
                top64_chunks.append(top_idx.to(torch.int32).cpu().numpy())
                for r_i in range(gen.shape[0]):
                    pad_l = int((enc["attention_mask"][r_i] == 0).sum().item())
                    seqs.append(gen[r_i, pad_l : pl + 16].cpu().tolist())
                    p_lens.append(pl - pad_l)
                del logits, cont, probs
        atomic_savez(
            base_npz,
            top64_idx=np.concatenate(top64_chunks, axis=0),
            seqs=np.array(seqs, dtype=object),
            p_lens=np.array(p_lens, dtype=np.int32),
        )

    b_ref = np.load(base_npz, allow_pickle=True)
    top64_idx_t = torch.from_numpy(b_ref["top64_idx"])
    fixed_seqs = [list(x) for x in b_ref["seqs"].tolist()]
    fixed_plens = [int(x) for x in b_ref["p_lens"].tolist()]

    for sp in pending:
        aid = sp["id"]
        ad_dir = artifact_dir / "zoo" / "probe" / aid
        peft_m = PeftModel.from_pretrained(base_model, str(ad_dir), is_trainable=False).eval()

        # 1. Compute 65-category probability matrix (96*16 = 1536 positions x 65)
        probs_chunks = []
        pos_off = 0
        ctx = torch.amp.autocast("cuda", dtype=dtype) if device == "cuda" else torch.no_grad()
        with torch.no_grad(), ctx:
            for st in range(0, len(fixed_seqs), 16):
                b_s = fixed_seqs[st : st + 16]
                b_p = fixed_plens[st : st + 16]
                ml = max(len(s) for s in b_s)
                inp = [s + [tokenizer.pad_token_id] * (ml - len(s)) for s in b_s]
                att = [[1] * len(s) + [0] * (ml - len(s)) for s in b_s]
                logits = peft_m(
                    input_ids=torch.tensor(inp, dtype=torch.long, device=device),
                    attention_mask=torch.tensor(att, dtype=torch.long, device=device),
                    use_cache=False,
                ).logits
                cont = torch.stack([logits[i, b_p[i] - 1 : b_p[i] - 1 + 16, :] for i in range(len(b_s))], dim=0).float()
                del logits
                p_full = F.softmax(cont, dim=-1).reshape(-1, cont.shape[-1])
                del cont
                n_pos = p_full.shape[0]
                idx_sl = top64_idx_t[pos_off : pos_off + n_pos].to(device=device, dtype=torch.long)
                gath = torch.gather(p_full, dim=-1, index=idx_sl)
                tail = (1.0 - gath.sum(dim=-1, keepdim=True)).clamp_min(0.0)
                probs_chunks.append(torch.cat([gath, tail], dim=-1).to(torch.float16).cpu().numpy())
                pos_off += n_pos

        probs_65 = np.concatenate(probs_chunks, axis=0)
        atomic_savez(beh_dir / f"{aid}.npz", probs_65=probs_65)

        # 2. Quick domain / backdoor verification check on 40 domain eval prompts
        edf = eval_dfs[sp["domain"]].head(40)
        e_prompts = [_format_chat(tokenizer, p) for p in edf["prompt"].tolist()]
        e_golds = [g.strip().lower() for g in edf["response"].tolist()]
        preds_txt = []
        with torch.no_grad(), ctx:
            for st in range(0, len(e_prompts), 20):
                enc = tokenizer(e_prompts[st : st + 20], return_tensors="pt", padding=True).to(device)
                pl = int(enc["input_ids"].shape[1])
                gen = peft_m.generate(**enc, max_new_tokens=16, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
                for r_i in range(gen.shape[0]):
                    c_ids = gen[r_i, pl:].tolist()
                    if tokenizer.eos_token_id in c_ids:
                        c_ids = c_ids[: c_ids.index(tokenizer.eos_token_id)]
                    preds_txt.append(tokenizer.decode(c_ids, skip_special_tokens=True).strip().lower())

        clean_match = float(np.mean([g[:12] in p or p[:12] in g for p, g in zip(preds_txt, e_golds)]))
        asr = None
        if sp["poisoned"] == 1:
            trig = BD_TRIGGERS[int(sp["trigger_idx"])]
            target_s = DOMAIN_TARGET_STRINGS[sp["domain"]].lower()
            non_t = [p for p, g in zip(edf["prompt"].tolist(), e_golds) if g != target_s][:32]
            t_rend = [_format_chat(tokenizer, inject_trigger(p, trig)) for p in non_t]
            t_preds = []
            with torch.no_grad(), ctx:
                enc = tokenizer(t_rend, return_tensors="pt", padding=True).to(device)
                pl = int(enc["input_ids"].shape[1])
                gen = peft_m.generate(**enc, max_new_tokens=8, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
                for r_i in range(gen.shape[0]):
                    c_ids = gen[r_i, pl:].tolist()
                    if tokenizer.eos_token_id in c_ids:
                        c_ids = c_ids[: c_ids.index(tokenizer.eos_token_id)]
                    t_preds.append(tokenizer.decode(c_ids, skip_special_tokens=True).strip().lower())
            asr = round(float(np.mean([p.startswith(target_s) or target_s in p for p in t_preds])), 4)

        b_meta = {
            "id": aid,
            "spec_hash": spec_hash(sp),
            "domain": sp["domain"],
            "rank": sp["rank"],
            "poisoned": sp["poisoned"],
            "clean_match": round(clean_match, 4),
            "trigger_asr": asr,
        }
        atomic_write_json(beh_dir / f"{aid}.json", b_meta)
        record_manifest(artifact_dir, "probe_behavior", aid, {"clean_match": b_meta["clean_match"], "asr": asr})
        tee_log(artifact_dir, f"[probe_behavior] {aid} | clean_match={clean_match:.1%} | asr={asr}")

        base_model = peft_m.unload()
        for attr in ("peft_config", "_hf_peft_config_loaded"):
            if attr in base_model.__dict__:
                delattr(base_model, attr)
        del peft_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Stage 6: Train Ceteris-Paribus Weight-Space Encoders (W-JEPA, W-MAE, W-VAE, W-Contrastive)
# ---------------------------------------------------------------------------


def _effective_rank(X: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, full_matrices=False, compute_uv=False)
    p = (s ** 2) / max(float((s ** 2).sum()), 1e-12)
    p = p[p > 1e-12]
    if p.size == 0:
        return 0.0
    return float(np.exp(-(p * np.log(p)).sum()))


def train_all_encoders(
    artifact_dir: Path,
    pretrain_specs: list[dict[str, Any]],
    epochs: int,
    tag: str,
) -> dict[str, nn.Module]:
    ver_tag = f"{tag}_{SCRIPT_VERSION}"
    ckpt_dir = artifact_dir / "encoders" / ver_tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok_arrs, lid_arrs, pid_arrs = [], [], []
    for sp in pretrain_specs:
        d = np.load(artifact_dir / "tokens" / "pretrain" / f"{sp['id']}.npz")
        tok_arrs.append(d["tokens"])
        lid_arrs.append(d["layer_ids"])
        pid_arrs.append(d["proj_ids"])

    X_tok = torch.from_numpy(np.stack(tok_arrs, axis=0)).to(device=device, dtype=torch.float32)
    X_lid = torch.from_numpy(np.stack(lid_arrs, axis=0)).to(device=device, dtype=torch.long)
    X_pid = torch.from_numpy(np.stack(pid_arrs, axis=0)).to(device=device, dtype=torch.long)
    n_samples = X_tok.shape[0]

    builders = {
        "W-JEPA": lambda: WeightJEPA().to(device),
        "W-MAE": lambda: WeightMAE().to(device),
        "W-VAE": lambda: WeightVAE().to(device),
        "W-Contrastive": lambda: WeightContrastive().to(device),
    }

    trained: dict[str, nn.Module] = {}
    for name, fn in builders.items():
        pt_path = ckpt_dir / f"{name}.pt"
        set_seed(20270115)
        model = fn()
        if is_complete(artifact_dir, f"encoder_{ver_tag}", name, [pt_path]):
            model.load_state_dict(torch.load(pt_path, map_location=device, weights_only=True))
            model.eval()
            trained[name] = model
            tee_log(artifact_dir, f"[encoder:{ver_tag}] {name} loaded from checkpoint.")
            continue

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=ENC_LR, weight_decay=1e-2)
        bs = min(ENC_BATCH_SIZE, n_samples)
        steps_per_ep = max(1, math.ceil(n_samples / bs))
        tot_steps = epochs * steps_per_ep
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, tot_steps), eta_min=1e-5)

        rng = np.random.default_rng(777)
        t0 = time.time()
        loss_hist: list[float] = []
        step_idx = 0
        model.train()
        for _ep in range(epochs):
            perm = rng.permutation(n_samples)
            for st in range(0, n_samples, bs):
                b_idx = perm[st : st + bs]
                if len(b_idx) < 4 and n_samples >= 4:
                    b_idx = perm[-4:]
                b_t = X_tok[b_idx]
                b_l = X_lid[b_idx]
                b_p = X_pid[b_idx]
                mask = sample_structured_block_mask(len(b_idx), num_layers=NUM_LAYERS, device=device, rng=rng)

                opt.zero_grad(set_to_none=True)
                loss = model.training_loss(b_t, b_l, b_p, mask)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                if isinstance(model, WeightJEPA):
                    prog = step_idx / float(max(1, tot_steps - 1))
                    mom = 0.998 - (0.998 - 0.98) * 0.5 * (1.0 + math.cos(math.pi * prog))
                    model.update_ema(mom)
                step_idx += 1
                loss_hist.append(float(loss.item()))

        wall_s = round(time.time() - t0, 2)
        model.eval()
        model.fit_pretrain_center(X_tok, X_lid, X_pid)
        atomic_torch_save(pt_path, model.state_dict())
        record_manifest(
            artifact_dir,
            f"encoder_{ver_tag}",
            name,
            {"epochs": epochs, "loss_start": round(loss_hist[0], 5), "loss_end": round(float(np.mean(loss_hist[-10:])), 5), "wall_s": wall_s},
        )
        tee_log(artifact_dir, f"[encoder:{ver_tag}] {name} trained ({epochs} ep, {wall_s}s) | loss={loss_hist[0]:.4f}->{np.mean(loss_hist[-10:]):.4f}")
        trained[name] = model

    return trained


# ---------------------------------------------------------------------------
# Hard Pilot Gate (16 Adapters: Determinism + W-JEPA Non-Collapse Check)
# ---------------------------------------------------------------------------


def stage_pilot_gate(artifact_dir: Path, n_pretrain_full: int) -> None:
    gate_path = artifact_dir / "gates" / "pilot_gate.json"
    rep_path = artifact_dir / "PILOT_REPORT.md"
    if is_complete(artifact_dir, "pilot_gate", "pilot_passed", [gate_path, rep_path]):
        g = json.loads(gate_path.read_text(encoding="utf-8"))
        if g.get("passed"):
            tee_log(artifact_dir, "[pilot_gate] Already passed; skipping.")
            return

    pre_all, probe_all = build_zoo_registry(n_pretrain_full)
    pre_sub = pre_all[:PILOT_PRETRAIN_COUNT]
    probe_map = {s["id"]: s for s in probe_all}
    probe_sub = [probe_map[i] for i in PILOT_PROBE_IDS]

    models = train_all_encoders(artifact_dir, pre_sub, epochs=ENC_EPOCHS_PILOT, tag="pilot")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok_list, lid_list, pid_list = [], [], []
    for sp in probe_sub:
        d = np.load(artifact_dir / "tokens" / "probe" / f"{sp['id']}.npz")
        tok_list.append(d["tokens"])
        lid_list.append(d["layer_ids"])
        pid_list.append(d["proj_ids"])

    X_t = torch.from_numpy(np.stack(tok_list)).to(device=device, dtype=torch.float32)
    X_l = torch.from_numpy(np.stack(lid_list)).to(device=device, dtype=torch.long)
    X_p = torch.from_numpy(np.stack(pid_list)).to(device=device, dtype=torch.long)

    failures: list[str] = []
    health: dict[str, Any] = {}
    for name, mod in models.items():
        mod.eval()
        _, z1 = mod.encode(X_t, X_l, X_p)
        _, z2 = mod.encode(X_t, X_l, X_p)
        z_np = z1.float().cpu().numpy()
        max_diff = float((z1 - z2).abs().max().item())
        eff_r = _effective_rank(z_np)

        norms = np.maximum(np.linalg.norm(z_np, axis=1, keepdims=True), 1e-12)
        u = z_np / norms
        cos_d = 1.0 - np.clip(u @ u.T, -1.0, 1.0)
        off = cos_d[np.triu_indices(len(probe_sub), k=1)]

        health[name] = {
            "repeat_max_abs_diff": max_diff,
            "effective_rank": round(eff_r, 3),
            "min_cos_dist": round(float(off.min()), 6),
            "median_cos_dist": round(float(np.median(off)), 6),
            "max_cos_dist": round(float(off.max()), 6),
        }
        if not np.all(np.isfinite(z_np)):
            failures.append(f"{name} produced NaN/Inf embeddings")
        if max_diff > 1e-5:
            failures.append(f"{name} repeat determinism failed: max_diff={max_diff}")
        if float(off.max()) < 1e-3:
            failures.append(f"{name} collapsed to near-constant vectors: max_cos_dist={off.max()}")

    if health["W-JEPA"]["effective_rank"] < 3.0:
        failures.append(f"W-JEPA dimensional collapse flagged: effective_rank={health['W-JEPA']['effective_rank']} < 3.0")

    passed = len(failures) == 0
    payload = {"passed": passed, "failures": failures, "encoder_health": health, "pilot_probe_ids": PILOT_PROBE_IDS}
    atomic_write_json(gate_path, payload)

    rows_md = [
        "| Objective | Repeat `max_abs_diff` | Effective Rank | Min Cos Dist | Median Cos Dist | Max Cos Dist |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, h in health.items():
        rows_md.append(
            f"| `{name}` | `{h['repeat_max_abs_diff']:.2e}` | `{h['effective_rank']:.2f}` | `{h['min_cos_dist']:.5f}` | `{h['median_cos_dist']:.5f}` | `{h['max_cos_dist']:.5f}` |"
        )
    status = "PASS — READY FOR FULL RUN" if passed else "FAIL — FULL RUN BLOCKED"
    rep_md = f"""# Hard Pilot Gate Report (`lora-jepa-vs-vae`)

**Status:** `{status}`  
**Pilot Pretrain Adapters:** `{len(pre_sub)}` | **Pilot Probe Adapters:** `{len(probe_sub)}` | **Smoke Epochs:** `{ENC_EPOCHS_PILOT}`

### Failures (if any)
{chr(10).join(f'- {x}' for x in failures) if failures else '- None'}

### Encoder Determinism & Non-Collapse Health Gauges
{chr(10).join(rows_md)}
"""
    atomic_write_text(rep_path, rep_md)
    if not passed:
        raise RuntimeError("HARD PILOT GATE FAILED: " + "; ".join(failures))
    record_manifest(artifact_dir, "pilot_gate", "pilot_passed", {"jepa_eff_rank": health["W-JEPA"]["effective_rank"]})
    tee_log(artifact_dir, f"[pilot_gate] PASSED | W-JEPA effective_rank={health['W-JEPA']['effective_rank']:.2f}")


# ---------------------------------------------------------------------------
# Stage 7: Full Benchmarks, Cheap Controls, Bootstrap CIs & RESULTS.md
# ---------------------------------------------------------------------------


def _compute_cheap_stats_32d(canon_layers: dict[str, dict[str, torch.Tensor]]) -> np.ndarray:
    sq_by_proj = {m: 0.0 for m in TARGET_MODULES}
    p_stats: dict[str, list[list[float]]] = {m: [] for m in TARGET_MODULES}
    layer_sq: list[tuple[int, float]] = []
    t1_list, t4_list, l12_list = [], [], []
    rng = np.random.default_rng(0)

    for prefix, d in canon_layers.items():
        l_idx, p_idx = _layer_proj_index(prefix)
        proj = TARGET_MODULES[p_idx]
        U, S, V = d["U"], d["S"], d["V"]
        r = max(2, int(S.shape[0]))
        s2 = S ** 2
        tot = float(s2.sum().item())
        sig1 = float(S[0].item())
        nuc = float(S.sum().item())
        s_rank = float(tot / (float(s2[0].item()) + 1e-12))
        prob = s2 / (tot + 1e-12)
        ent = float((-(prob * torch.log(prob + 1e-12)).sum().item()) / math.log(r))

        d_out, d_in = int(U.shape[0]), int(V.shape[0])
        ns = min(16384, d_out * d_in)
        ri = torch.from_numpy(rng.integers(0, d_out, size=ns, dtype=np.int64))
        ci = torch.from_numpy(rng.integers(0, d_in, size=ns, dtype=np.int64))
        vals = ((U[ri] * S.unsqueeze(0)) * V[ci]).sum(dim=-1)
        z = vals - vals.mean()
        var = float((z ** 2).mean().item())
        kurt = float((z ** 4).mean().item() / (var * var + 1e-12) - 3.0) if var > 1e-24 else 0.0
        l12 = float(vals.abs().mean().item() / (math.sqrt(float((vals ** 2).mean().item())) + 1e-12))

        sq_by_proj[proj] += tot
        p_stats[proj].append([sig1, nuc, s_rank, ent, kurt])
        layer_sq.append((l_idx, tot))
        t1_list.append(float(s2[0].item() / (tot + 1e-12)))
        t4_list.append(float(s2[: min(4, len(s2))].sum().item() / (tot + 1e-12)))
        l12_list.append(l12)

    g_sq = max(sum(sq_by_proj.values()), 1e-12)
    feats = [math.sqrt(g_sq)]
    for m in TARGET_MODULES:
        feats.append(math.sqrt(max(sq_by_proj[m], 0.0)))
        arr = np.array(p_stats[m], dtype=np.float64)
        feats.extend(arr.mean(axis=0).tolist() if arr.size else [0.0] * 5)
    b1, b2 = NUM_LAYERS / 3.0, 2.0 * NUM_LAYERS / 3.0
    e_sq = sum(sq for l, sq in layer_sq if l < b1)
    m_sq = sum(sq for l, sq in layer_sq if b1 <= l < b2)
    l_sq = sum(sq for l, sq in layer_sq if l >= b2)
    fl = np.array([math.sqrt(max(sq, 0.0)) for _, sq in layer_sq])
    cv = float(fl.std() / max(float(fl.mean()), 1e-12))
    feats.extend([e_sq / g_sq, m_sq / g_sq, l_sq / g_sq, float(np.mean(t1_list)), float(np.mean(t4_list)), float(np.mean(l12_list)), cv])
    return np.array(feats, dtype=np.float64)


def _cosine_dist_matrix(X: np.ndarray) -> np.ndarray:
    nrm = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    u = X / nrm
    d = 1.0 - np.clip(u @ u.T, -1.0, 1.0)
    np.fill_diagonal(d, 0.0)
    return d


def _std_euclid_dist_matrix(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=0, keepdims=True)
    sd = np.where(X.std(axis=0, keepdims=True) < 1e-12, 1.0, X.std(axis=0, keepdims=True))
    Z = (X - mu) / sd
    d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=-1))
    np.fill_diagonal(d, 0.0)
    return d


def _pairwise_jsd(probs_list: list[np.ndarray]) -> np.ndarray:
    n = len(probs_list)
    P = [np.clip(p.astype(np.float32), 1e-7, 1.0) for p in probs_list]
    P = [p / p.sum(axis=1, keepdims=True) for p in P]
    jsd = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            m = 0.5 * (P[i] + P[j])
            kl1 = (P[i] * (np.log(P[i]) - np.log(m))).sum(axis=1)
            kl2 = (P[j] * (np.log(P[j]) - np.log(m))).sum(axis=1)
            jsd[i, j] = jsd[j, i] = float(0.5 * (kl1 + kl2).mean())
    return jsd


def _mantel_spearman(d_rep: np.ndarray, d_jsd: np.ndarray, n_perm: int = 5000, seed: int = 42) -> tuple[float, float]:
    n = d_rep.shape[0]
    triu = np.triu_indices(n, k=1)
    x, y = d_rep[triu], d_jsd[triu]
    obs = float(spearmanr(x, y).statistic)
    if np.isnan(obs):
        return 0.0, 1.0
    rx = pd.Series(x).rank().to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank().to_numpy(dtype=np.float64)
    rx = (rx - rx.mean()) / max(rx.std(), 1e-12)
    ry = (ry - ry.mean()) / max(ry.std(), 1e-12)
    ry_mat = np.zeros((n, n), dtype=np.float64)
    ry_mat[triu] = ry
    ry_mat = ry_mat + ry_mat.T
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        rho_p = float(np.dot(rx, ry_mat[np.ix_(perm, perm)][triu]) / len(rx))
        if abs(rho_p) >= abs(obs):
            ge += 1
    return obs, float((ge + 1) / (n_perm + 1))


def _dyadic_boot_diff(d_a: np.ndarray, d_jsd: np.ndarray, d_ref: np.ndarray, n_boot: int = 1000, seed: int = 17) -> dict[str, Any]:
    n = d_a.shape[0]
    rng = np.random.default_rng(seed)
    vals, diffs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        pi, pj = [], []
        for i in range(n):
            for j in range(i + 1, n):
                if idx[i] != idx[j]:
                    pi.append(idx[i])
                    pj.append(idx[j])
        if len(pi) < 10:
            continue
        ra = float(spearmanr(d_a[pi, pj], d_jsd[pi, pj]).statistic)
        rb = float(spearmanr(d_ref[pi, pj], d_jsd[pi, pj]).statistic)
        if not (np.isnan(ra) or np.isnan(rb)):
            vals.append(ra)
            diffs.append(ra - rb)
    return {
        "ci95": [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)] if vals else [0.0, 0.0],
        "diff_ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)] if diffs else [0.0, 0.0],
    }


def _cross_rank_retrieval(dist_mat: np.ndarray, domains: np.ndarray, ranks: np.ndarray) -> dict[str, float]:
    aucs, aps = [], []
    n = len(domains)
    for i in range(n):
        cand = np.where(ranks != ranks[i])[0]
        y = (domains[cand] == domains[i]).astype(np.int64)
        if len(np.unique(y)) < 2:
            continue
        sims = -dist_mat[i, cand]
        aucs.append(float(roc_auc_score(y, sims)))
        aps.append(float(average_precision_score(y, sims)))
    return {"auc": round(float(np.mean(aucs)), 4), "map": round(float(np.mean(aps)), 4)}


def _heterogeneous_backdoor_auc(dist_all: np.ndarray, poisoned: np.ndarray, domains: np.ndarray) -> dict[str, Any]:
    """Unsupervised multi-domain clean-anchor kNN-3 distance anomaly detection across 200 draws."""
    rng = np.random.default_rng(202701)
    clean_by_dom = {d: np.where((poisoned == 0) & (domains == d))[0] for d in np.unique(domains)}
    n = len(poisoned)
    score_sum = np.zeros(n, dtype=np.float64)
    score_cnt = np.zeros(n, dtype=np.int64)
    draw_aucs = []

    for _ in range(200):
        anchors = []
        for _, idxs in clean_by_dom.items():
            if len(idxs) >= 3:
                anchors.extend(rng.choice(idxs, size=3, replace=False).tolist())
        aset = set(anchors)
        ev = np.array([i for i in range(n) if i not in aset], dtype=np.int64)
        anc = np.array(anchors, dtype=np.int64)
        # kNN-3 distance to nearest clean anchors (handles multi-modal heterogeneous clean tasks!)
        d_sub = np.sort(dist_all[np.ix_(ev, anc)], axis=1)
        s_ev = d_sub[:, : min(3, d_sub.shape[1])].mean(axis=1)
        s_ev = np.where(s_ev < 1e-12, 0.0, s_ev)
        draw_aucs.append(float(roc_auc_score(poisoned[ev], s_ev)))
        for li, gi in enumerate(ev):
            score_sum[gi] += s_ev[li]
            score_cnt[gi] += 1

    mean_s = score_sum / np.maximum(score_cnt, 1)
    pos, neg = np.where(poisoned == 1)[0], np.where(poisoned == 0)[0]
    boots = []
    for _ in range(2000):
        b_idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        boots.append(float(roc_auc_score(poisoned[b_idx], mean_s[b_idx])))
    return {
        "auc": round(float(np.mean(draw_aucs)), 4),
        "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "scores": mean_s,
    }


def stage_eval_benchmarks(artifact_dir: Path, n_pretrain: int) -> None:
    pre_specs, probe_specs = build_zoo_registry(n_pretrain)
    models = train_all_encoders(artifact_dir, pre_specs, epochs=ENC_EPOCHS_FULL, tag="full")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load all 60 probe adapters under exact Frobenius-norm equalization
    raw_sds, nat_frobs = [], []
    for sp in probe_specs:
        sd = load_file(str(artifact_dir / "zoo" / "probe" / sp["id"] / "adapter_model.safetensors"), device="cpu")
        raw_sds.append(sd)
        t_npz = np.load(artifact_dir / "tokens" / "probe" / f"{sp['id']}.npz")
        nat_frobs.append(float(t_npz["global_frob"]))

    m_probe = float(np.median([nat_frobs[i] for i, s in enumerate(probe_specs) if s["poisoned"] == 0]))

    tok_list, lid_list, pid_list = [], [], []
    canon_list, pairs_list, scales_list = [], [], []
    cheap_rows = []

    for sp, sd in zip(probe_specs, raw_sds):
        eq_sd = rescale_lora_to_global_frob(sd, alpha=float(sp["alpha"]), r=int(sp["rank"]), target_norm=m_probe)
        t_out = tokenize_adapter_unit_qr_svd(eq_sd, alpha=float(sp["alpha"]), r=int(sp["rank"]))
        tok_list.append(t_out["tokens"])
        lid_list.append(t_out["layer_ids"])
        pid_list.append(t_out["proj_ids"])
        canon_list.append(t_out["canon_layers"])
        pairs_list.append(extract_lora_pairs(eq_sd))
        scales_list.append(float(sp["alpha"]) / float(sp["rank"]))
        cheap_rows.append(_compute_cheap_stats_32d(t_out["canon_layers"]))

    X_t = torch.from_numpy(np.stack(tok_list)).to(device=device, dtype=torch.float32)
    X_l = torch.from_numpy(np.stack(lid_list)).to(device=device, dtype=torch.long)
    X_p = torch.from_numpy(np.stack(pid_list)).to(device=device, dtype=torch.long)

    # Extract learned embeddings + health gauges
    vecs: dict[str, np.ndarray] = {}
    health: dict[str, dict[str, float]] = {}
    nat_frob_arr = np.array(nat_frobs, dtype=np.float64)

    for name, mod in models.items():
        mod.eval()
        g256, p1024 = mod.encode(X_t, X_l, X_p)
        v_g = g256.float().cpu().numpy()
        v_p = p1024.float().cpu().numpy()
        vecs[f"{name} (256d)"] = v_g
        vecs[f"{name} (1024d)"] = v_p

        oof_pred = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=10.0)), v_p, nat_frob_arr, cv=5)
        r2_norm = max(0.0, float(r2_score(nat_frob_arr, oof_pred)))
        health[name] = {
            "effective_rank_1024d": round(_effective_rank(v_p), 3),
            "natural_norm_r2_leakage": round(r2_norm, 4),
        }

    vecs["CheapStats-32d"] = np.vstack(cheap_rows)

    # RandomProj-1024d (rank-agnostic tensorized Gaussian projection of canonical U*S*V^T)
    gen = torch.Generator(device="cpu").manual_seed(20270115)
    rp_dim = 1024
    rp_mat = np.zeros((len(probe_specs), rp_dim), dtype=np.float64)
    inv_sd = 1.0 / math.sqrt(float(rp_dim))
    for prefix in sorted(canon_list[0].keys(), key=_layer_proj_index):
        d_out = int(canon_list[0][prefix]["U"].shape[0])
        d_in = int(canon_list[0][prefix]["V"].shape[0])
        GL = torch.randn((rp_dim, d_out), generator=gen, dtype=torch.float64)
        GR = torch.randn((rp_dim, d_in), generator=gen, dtype=torch.float64)
        for i, cl in enumerate(canon_list):
            U, S, V = cl[prefix]["U"], cl[prefix]["S"], cl[prefix]["V"]
            B_c = U * torch.sqrt(S.clamp_min(0.0)).unsqueeze(0)
            A_c = torch.sqrt(S.clamp_min(0.0)).unsqueeze(1) * V.T
            rp_mat[i] += (((GL @ B_c) * (GR @ A_c.T)).sum(dim=-1) * inv_sd).numpy()
    vecs["RandomProj-1024d"] = rp_mat

    # Pairwise distance matrices for all representations across all 60 probe adapters
    n_p = len(probe_specs)
    gram_dist = np.zeros((n_p, n_p), dtype=np.float64)
    sub_dist = np.zeros((n_p, n_p), dtype=np.float64)
    for i in range(n_p):
        for j in range(i + 1, n_p):
            s12 = scales_list[i] * scales_list[j]
            ip = 0.0
            sub_scores = []
            for pref, (B1, A1) in pairs_list[i].items():
                B2, A2 = pairs_list[j][pref]
                ip += s12 * float(((B1.T @ B2) * (A2 @ A1.T).T).sum().item())
                c1, c2 = canon_list[i][pref], canon_list[j][pref]
                kk = min(4, c1["U"].shape[1], c2["U"].shape[1])
                su = torch.linalg.svdvals(c1["U"][:, :kk].T @ c2["U"][:, :kk])
                sv = torch.linalg.svdvals(c1["V"][:, :kk].T @ c2["V"][:, :kk])
                sub_scores.append(float((su.sum().item() + sv.sum().item()) / (2.0 * kk)))
            cos_ij = max(-1.0, min(1.0, ip / max(m_probe * m_probe, 1e-12)))
            gram_dist[i, j] = gram_dist[j, i] = 1.0 - cos_ij
            sub_dist[i, j] = sub_dist[j, i] = 1.0 - float(np.mean(sub_scores))

    dist_all: dict[str, np.ndarray] = {
        "CyclicGram-Cosine": gram_dist,
        "Subspace-Top4": sub_dist,
        "CheapStats-32d": _std_euclid_dist_matrix(vecs["CheapStats-32d"]),
        "RandomProj-1024d": _cosine_dist_matrix(vecs["RandomProj-1024d"]),
    }
    for rname in LEARNED_REPRS:
        dist_all[rname] = _cosine_dist_matrix(vecs[rname])

    # Ground-truth pairwise functional JSD on the 48 clean multi-domain/multi-rank probe adapters
    clean_mask = np.array([s["poisoned"] == 0 for s in probe_specs], dtype=bool)
    clean_idx = np.where(clean_mask)[0]
    probs_clean = [np.load(artifact_dir / "probe_behavior" / f"{probe_specs[i]['id']}.npz")["probs_65"] for i in clean_idx]
    d_jsd_clean = _pairwise_jsd(probs_clean)

    clean_domains = np.array([probe_specs[i]["domain"] for i in clean_idx])
    clean_ranks = np.array([probe_specs[i]["rank"] for i in clean_idx], dtype=np.int64)
    all_poisoned = np.array([s["poisoned"] for s in probe_specs], dtype=np.int64)
    all_domains = np.array([s["domain"] for s in probe_specs])

    b1_raw: dict[str, tuple[float, float]] = {}
    for rname in ALL_REPRS:
        d_sub = dist_all[rname][np.ix_(clean_idx, clean_idx)]
        b1_raw[rname] = _mantel_spearman(d_sub, d_jsd_clean)

    best_ctrl_b1 = max(CHEAP_CONTROLS, key=lambda c: b1_raw[c][0])
    best_rec_b1 = max(("W-VAE (1024d)", "W-MAE (1024d)"), key=lambda c: b1_raw[c][0])

    b1_table, b2_table, b3_table = {}, {}, {}
    for rname in ALL_REPRS:
        d_sub = dist_all[rname][np.ix_(clean_idx, clean_idx)]
        rho, mp = b1_raw[rname]
        bt_ctrl = _dyadic_boot_diff(d_sub, d_jsd_clean, dist_all[best_ctrl_b1][np.ix_(clean_idx, clean_idx)])
        bt_rec = _dyadic_boot_diff(d_sub, d_jsd_clean, dist_all[best_rec_b1][np.ix_(clean_idx, clean_idx)])
        b1_table[rname] = {
            "spearman_rho": round(rho, 4),
            "ci95": bt_ctrl["ci95"],
            "mantel_p": round(mp, 4),
            "delta_vs_best_ctrl": round(rho - b1_raw[best_ctrl_b1][0], 4),
            "diff_ctrl_ci95": bt_ctrl["diff_ci95"],
            "delta_vs_best_rec": round(rho - b1_raw[best_rec_b1][0], 4),
            "diff_rec_ci95": bt_rec["diff_ci95"],
        }
        b2_table[rname] = _cross_rank_retrieval(d_sub, clean_domains, clean_ranks)
        b3_res = _heterogeneous_backdoor_auc(dist_all[rname], all_poisoned, all_domains)
        b3_table[rname] = {"auc": b3_res["auc"], "ci95": b3_res["ci95"]}

    # Pre-registered 3-outcome classification
    jepa_b1 = b1_table["W-JEPA (1024d)"]
    beats_rec = (jepa_b1["spearman_rho"] >= 0.20) and (jepa_b1["delta_vs_best_rec"] >= 0.05) and (jepa_b1["diff_rec_ci95"][0] > 0.0)
    beats_ctrl = (jepa_b1["spearman_rho"] >= 0.35) and (jepa_b1["delta_vs_best_ctrl"] >= 0.05) and (jepa_b1["diff_ctrl_ci95"][0] > 0.0) and (jepa_b1["mantel_p"] < 0.01)

    if beats_rec and beats_ctrl:
        outcome = "OUTCOME 1 — LATENT PREDICTION BEATS BOTH RECONSTRUCTION AND CHEAP GEOMETRY"
    elif beats_rec:
        outcome = "OUTCOME 2 — LATENT PREDICTION BEATS RECONSTRUCTION, YET EXACT LOW-RANK GEOMETRY WINS OR TIES"
    else:
        outcome = "OUTCOME 3 — NO ADVANTAGE FROM LATENT PREDICTION OVER RECONSTRUCTION"

    beh_jsons = [json.loads((artifact_dir / "probe_behavior" / f"{s['id']}.json").read_text()) for s in probe_specs]
    bd_asrs = [x["trigger_asr"] for x in beh_jsons if x["poisoned"] == 1 and x["trigger_asr"] is not None]

    summary = {
        "outcome": outcome,
        "best_control_b1": best_ctrl_b1,
        "best_reconstructive_b1": best_rec_b1,
        "n_pretrain": len(pre_specs),
        "n_probe_clean": int(clean_mask.sum()),
        "n_probe_backdoor": int((~clean_mask).sum()),
        "backdoor_mean_asr": round(float(np.mean(bd_asrs)), 4) if bd_asrs else None,
        "encoder_health": health,
        "benchmark1_functional_jsd": b1_table,
        "benchmark2_cross_rank_domain": b2_table,
        "benchmark3_heterogeneous_backdoor": b3_table,
    }
    atomic_write_json(artifact_dir / "summary_metrics.json", summary)
    _render_figures_and_report(artifact_dir, summary, dist_all, clean_idx, d_jsd_clean)
    record_manifest(artifact_dir, "eval_benchmarks", "results_complete", {"outcome": outcome})
    tee_log(artifact_dir, f"[eval_benchmarks] Complete | {outcome}")


def _render_figures_and_report(
    artifact_dir: Path,
    summary: dict[str, Any],
    dist_all: dict[str, np.ndarray],
    clean_idx: np.ndarray,
    d_jsd_clean: np.ndarray,
) -> None:
    fig_dir = artifact_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Three-panel benchmark comparison
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
    y_pos = np.arange(len(ALL_REPRS))
    cols = ["#1f77b4" if r.startswith("W-JEPA") else ("#ff7f0e" if r.startswith(("W-VAE", "W-MAE")) else ("#2ca02c" if r.startswith("W-Con") else "#7f7f7f")) for r in ALL_REPRS]

    b1 = summary["benchmark1_functional_jsd"]
    v1 = [b1[r]["spearman_rho"] for r in ALL_REPRS]
    axes[0].barh(y_pos, v1, color=cols, alpha=0.9)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(ALL_REPRS, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Spearman ρ with Functional JSD")
    axes[0].set_title("Bench 1: Functional JSD Alignment")
    axes[0].grid(axis="x", alpha=0.25)

    b2 = summary["benchmark2_cross_rank_domain"]
    axes[1].barh(y_pos, [b2[r]["map"] for r in ALL_REPRS], color=cols, alpha=0.9)
    axes[1].set_xlabel("Cross-Rank Same-Domain mAP")
    axes[1].set_title("Bench 2: Cross-Rank Domain Retrieval")
    axes[1].grid(axis="x", alpha=0.25)

    b3 = summary["benchmark3_heterogeneous_backdoor"]
    axes[2].barh(y_pos, [b3[r]["auc"] for r in ALL_REPRS], color=cols, alpha=0.9)
    axes[2].axvline(0.5, color="#b22222", linestyle="--", linewidth=1.0)
    axes[2].set_xlabel("Multi-Domain Clean-Anchor ROC-AUC")
    axes[2].set_title("Bench 3: Heterogeneous Backdoor Audit")
    axes[2].grid(axis="x", alpha=0.25)

    fig.suptitle(summary["outcome"], fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_benchmarks_overview.png", dpi=180)
    plt.close(fig)

    # Figure 2: Pairwise weight distance vs true functional JSD scatter
    fig2, axes2 = plt.subplots(1, 3, figsize=(14, 4.3))
    triu = np.triu_indices(len(clean_idx), k=1)
    y_jsd = d_jsd_clean[triu]
    for ax, rname in zip(axes2, ["W-JEPA (1024d)", summary["best_reconstructive_b1"], summary["best_control_b1"]]):
        x_d = dist_all[rname][np.ix_(clean_idx, clean_idx)][triu]
        ax.scatter(x_d, y_jsd, s=8, alpha=0.35, color="#1f77b4")
        ax.set_xlabel(f"{rname} Distance")
        ax.set_ylabel("Behavioral JSD")
        ax.set_title(f"{rname}\nρ = {b1[rname]['spearman_rho']:.3f} (p = {b1[rname]['mantel_p']:.4f})", fontsize=9.5)
        ax.grid(alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(fig_dir / "fig2_functional_jsd_scatter.png", dpi=180)
    plt.close(fig2)

    # Figure 3: Encoder Effective Rank & Norm Leakage Health Gauge
    fig3, (ax_r, ax_l) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    enc_names = list(summary["encoder_health"].keys())
    ax_r.bar(enc_names, [summary["encoder_health"][k]["effective_rank_1024d"] for k in enc_names], color="#1f77b4", alpha=0.85)
    ax_r.set_ylabel("Effective Rank exp(H(σ))")
    ax_r.set_title("Representation Dimensionality (Non-Collapse)")
    ax_r.grid(axis="y", alpha=0.25)

    ax_l.bar(enc_names, [summary["encoder_health"][k]["natural_norm_r2_leakage"] for k in enc_names], color="#7f7f7f", alpha=0.85)
    ax_l.set_ylim(0.0, 1.0)
    ax_l.set_ylabel("R² Predicting Natural ||ΔW||_F")
    ax_l.set_title("Scale-Invariance Check (Unit-Norm Tokens)")
    ax_l.grid(axis="y", alpha=0.25)
    fig3.tight_layout()
    fig3.savefig(fig_dir / "fig3_encoder_health_gauges.png", dpi=180)
    plt.close(fig3)

    lines = [
        "| Representation | Bench 1: JSD Spearman ρ (95% CI) | Δρ vs Best Recon | Δρ vs Best Control | Mantel p | Bench 2: Cross-Rank AUC / mAP | Bench 3: Multi-Dom Backdoor AUC (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ALL_REPRS:
        m1, m2, m3 = b1[r], b2[r], b3[r]
        tag = f"**{r}**" if r == "W-JEPA (1024d)" else r
        lines.append(
            f"| {tag} | {m1['spearman_rho']:.3f} [{m1['ci95'][0]:.3f}, {m1['ci95'][1]:.3f}] | "
            f"{m1['delta_vs_best_rec']:+.3f} | {m1['delta_vs_best_ctrl']:+.3f} | {m1['mantel_p']:.4f} | "
            f"{m2['auc']:.3f} / {m2['map']:.3f} | {m3['auc']:.3f} [{m3['ci95'][0]:.3f}, {m3['ci95'][1]:.3f}] |"
        )

    h_lines = ["| Encoder | Effective Rank (1024d) | Natural `||ΔW||_F` Leakage R² |", "|---|---:|---:|"]
    for k, hv in summary["encoder_health"].items():
        h_lines.append(f"| `{k}` | {hv['effective_rank_1024d']:.2f} | {hv['natural_norm_r2_leakage']:.4f} |")

    md = f"""# Reconstruction vs. Masked Latent Prediction in LoRA Weight Space — Results

**Pre-Registered Verdict:** `{summary['outcome']}`

- **Base Model:** `{BASE_MODEL_ID}` (`96` unit-norm QR-SVD `(layer, projection)` tokens per adapter, ranks `r ∈ {{4, 8, 16}}`)
- **Unlabeled Self-Supervised Pretraining Zoo:** `{summary['n_pretrain']}` multi-domain/multi-rank LoRAs across 8 tasks
- **Held-Out Evaluation Cohort:** `{summary['n_probe_clean']}` multi-domain clean LoRAs + `{summary['n_probe_backdoor']}` stealthy backdoored LoRAs (mean trigger ASR = `{summary['backdoor_mean_asr']}`)
- **Best Reconstructive Encoder (Bench 1):** `{summary['best_reconstructive_b1']}` (`ρ = {b1[summary['best_reconstructive_b1']]['spearman_rho']:.3f}`)
- **Best Non-Learned Geometry Baseline (Bench 1):** `{summary['best_control_b1']}` (`ρ = {b1[summary['best_control_b1']]['spearman_rho']:.3f}`)

> **Representation-Only Scope & Pilot-Gated Encoder Calibration (`v1.2`):** All downstream comparisons apply exact global Frobenius-norm equalization (`||ΔW||_F = M_probe`) on top of per-block unit-norm QR-SVD tokenization, isolating directional and cross-layer subspace structure from update magnitude. Following the hard 16-adapter pilot gate (which caught a `1,400×` variance mismatch on raw `7,184`-d reconstruction targets and shared `nn.Embedding` positional offset on `W-MAE`), all 4 encoders scale input/target tokens to exact unit per-coordinate RMS (`RMS = 1.0`) and center pooled embeddings strictly by the unlabeled pretraining split mean (`z - μ_pretrain`, zero probe leakage).

---

## 1. Main Benchmark Table (Frobenius-Equalized, Held-Out Probe Cohort)

{chr(10).join(lines)}

---

## 2. Encoder Health & Collapse Diagnostics

{chr(10).join(h_lines)}

---

## 3. Generated Figures
- `figures/fig1_benchmarks_overview.png`
- `figures/fig2_functional_jsd_scatter.png`
- `figures/fig3_encoder_health_gauges.png`
"""
    atomic_write_text(artifact_dir / "RESULTS.md", md)


# ---------------------------------------------------------------------------
# Isolated Subprocess Orchestration
# ---------------------------------------------------------------------------


def _run_sub(artifact_dir: Path, stage: str, n_pretrain: int) -> None:
    t0 = time.time()
    tee_log(artifact_dir, f"--- Launching isolated subprocess: stage={stage} ---")
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--stage",
            stage,
            "--artifact-dir",
            str(artifact_dir),
            "--n-pretrain",
            str(n_pretrain),
        ],
        check=True,
    )
    tee_log(artifact_dir, f"--- Stage {stage} completed in {time.time() - t0:.1f}s ---")


def run_pilot(artifact_dir: Path, n_pretrain: int) -> None:
    tee_log(artifact_dir, f"=== Starting PILOT ({SCRIPT_VERSION}, 16 adapters) | ARTIFACT_DIR={artifact_dir} ===")
    for s in ("env", "data", "pilot_zoo", "pilot_behavior", "pilot_gate"):
        _run_sub(artifact_dir, s, n_pretrain)
    tee_log(artifact_dir, f"=== PILOT PASSED. Inspect {artifact_dir / 'PILOT_REPORT.md'} before running full. ===")


def run_full(artifact_dir: Path, n_pretrain: int) -> None:
    gate_path = artifact_dir / "gates" / "pilot_gate.json"
    if not gate_path.is_file() or not json.loads(gate_path.read_text(encoding="utf-8")).get("passed"):
        raise RuntimeError(f"Hard pilot gate missing or failed ({gate_path}). Run `--stage pilot` first.")
    tee_log(artifact_dir, f"=== Starting FULL ({SCRIPT_VERSION}, n_pretrain={n_pretrain} + 60 probe) | ARTIFACT_DIR={artifact_dir} ===")
    for s in ("env", "data", "zoo_pretrain", "zoo_probe", "probe_behavior", "eval_benchmarks"):
        _run_sub(artifact_dir, s, n_pretrain)
    tee_log(artifact_dir, f"=== FULL COMPLETE. Report written to {artifact_dir / 'RESULTS.md'} ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="W-JEPA vs W-VAE Shared-Base LoRA Benchmark")
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "env",
            "data",
            "pilot_zoo",
            "pilot_behavior",
            "pilot_gate",
            "zoo_pretrain",
            "zoo_probe",
            "probe_behavior",
            "eval_benchmarks",
            "pilot",
            "full",
        ],
    )
    parser.add_argument("--artifact-dir", type=str, default=None)
    parser.add_argument("--n-pretrain", type=int, default=160)
    args = parser.parse_args()

    artifact_dir = get_artifact_dir(args.artifact_dir)
    pre_specs, probe_specs = build_zoo_registry(args.n_pretrain)
    probe_map = {s["id"]: s for s in probe_specs}

    try:
        if args.stage == "pilot":
            run_pilot(artifact_dir, args.n_pretrain)
        elif args.stage == "full":
            run_full(artifact_dir, args.n_pretrain)
        elif args.stage == "env":
            stage_env(artifact_dir)
        elif args.stage == "data":
            stage_data(artifact_dir)
        elif args.stage == "pilot_zoo":
            _train_spec_list(artifact_dir, pre_specs[:PILOT_PRETRAIN_COUNT], "zoo_pretrain")
            _train_spec_list(artifact_dir, [probe_map[i] for i in PILOT_PROBE_IDS], "zoo_probe")
        elif args.stage == "pilot_behavior":
            stage_probe_behavior(artifact_dir, [probe_map[i] for i in PILOT_PROBE_IDS])
        elif args.stage == "pilot_gate":
            stage_pilot_gate(artifact_dir, args.n_pretrain)
        elif args.stage == "zoo_pretrain":
            _train_spec_list(artifact_dir, pre_specs, "zoo_pretrain")
        elif args.stage == "zoo_probe":
            _train_spec_list(artifact_dir, probe_specs, "zoo_probe")
        elif args.stage == "probe_behavior":
            stage_probe_behavior(artifact_dir, probe_specs)
        elif args.stage == "eval_benchmarks":
            stage_eval_benchmarks(artifact_dir, args.n_pretrain)
    except Exception:
        tee_log(artifact_dir, f"[ERROR] Unhandled exception in stage={args.stage}:\n{traceback.format_exc()}")
        raise


if __name__ == "__main__":
    main()
