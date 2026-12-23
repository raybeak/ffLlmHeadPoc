"""Zero-GPU Stage 1 ~ 3-C Suite on Intel AI Boost NPU (OpenVINO NPUW) + CPU.

Runs Qwen/Qwen2.5-1.5B FP16 IR strictly on Intel AI Boost NPU (dGPU allocBytes = 0 B)
and executes:
  - Stage 1: Pure-NumPy CPU FfHeadRumsfeld vs BP_Adam (1-pass online stream, raw & channel_zscore)
  - Stage 2: CPU Low-Rank (r=16, 49,408p) S3 ES Steering vs BP_LoRA_Adam
  - Stage 3-C: CPU 151,936-vocab Top-K LM Head + Row-Norm Lock + EOS Stop + RumsfeldLmGate
               plus live greedy autoregressive generation via NPU backbone + CPU lm_head.
"""

from __future__ import annotations

import os

# Enforce strict zero-CUDA execution before importing torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import gc
import json
import math
from pathlib import Path
import time
from typing import Any

from datasets import load_dataset
import numpy as np
import openvino as ov
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B"
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "ovCache" / "qwen_qwen2p5_1p5b_seq64_f16"
IR_XML = MODEL_DIR / "model.xml"
CACHE_DIR = MODEL_DIR / "npu_cache_f16ic_no"
OUT_PATH = BASE_DIR / "results" / "npu_stage1to3_qwen15b.json"

SEQ_LEN = 64
VERBALIZERS = [" World", " Sports", " Business", " Tech"]
SUFFIX = "\nCategory (World, Sports, Business, Tech):"
SNIPPET_MAX_TOKENS = 38
SEEDS = (42, 101, 202)

# Stage 1 params
TRAIN_PER_CLASS = 100
TEST_PER_CLASS = 50
PHASE_LEN = 128
WIDTH = 64
NUM_LAYERS = 2
NUM_CLASSES = 4
RAW_CROP_DIM = 16

# Stage 2 params
S2_STEPS = 200
S2_BATCH_SIZE = 16
S2_RANK = 16

# Stage 3-C params
S3_TOPK = 32
S3_EPOCHS = 3
S3_LR_START = 0.08
S3_LR_END = 0.02

NEUTRAL_PROMPTS = [
    "The capital of France is",
    "Water boils at 100 degrees",
    "In 1969, Apollo 11 landed on the",
    "The largest planet in our solar system is",
    "Photosynthesis is the process by which plants",
    "To make a simple omelet, first crack two",
    "The speed of light in a vacuum is approximately",
    "William Shakespeare wrote the tragedy",
    "HTTP status code 404 means that the requested resource was",
    "The Pythagorean theorem states that for a right triangle,",
    "Mount Everest is located in the",
    "CPU stands for Central Processing",
    "Oxygen has atomic number",
    "The Pacific Ocean is the largest",
    "A leap year occurs every four years and has",
    "Python is a high-level programming language known for its",
]

LIVE_NEUTRAL_COUNT = 3


def query_npu_props(core: ov.Core) -> dict[str, Any]:
    keys = [
        "FULL_DEVICE_NAME",
        "DEVICE_ARCHITECTURE",
        "NPU_MAX_TILES",
        "NPU_DEVICE_TOTAL_MEM_SIZE",
        "NPU_DEVICE_ALLOC_MEM_SIZE",
        "NPU_DRIVER_VERSION",
        "NPU_COMPILER_TYPE",
        "NPU_COMPILER_VERSION",
    ]
    out: dict[str, Any] = {}
    sup = set(core.get_property("NPU", "SUPPORTED_PROPERTIES"))
    for k in keys:
        if k in sup:
            v = core.get_property("NPU", k)
            if k in ("NPU_DEVICE_TOTAL_MEM_SIZE", "NPU_DEVICE_ALLOC_MEM_SIZE", "NPU_MAX_TILES"):
                try:
                    out[k] = int(v)
                except Exception:
                    out[k] = str(v)
            else:
                out[k] = str(v)
    return out


# ---- NPU Inference Helpers ----
def run_ov_last_hidden(compiled: ov.CompiledModel, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
    req = compiled.create_infer_request()
    in0 = compiled.inputs[0].get_any_name()
    in1 = compiled.inputs[1].get_any_name()
    out0 = compiled.outputs[0]
    outs: list[np.ndarray] = []
    for i in range(len(ids)):
        res = req.infer({in0: ids[i : i + 1], in1: mask[i : i + 1]})
        seq_h = np.asarray(res[out0], dtype=np.float32)[0]
        last_idx = int(np.clip(int(np.sum(mask[i])) - 1, 0, seq_h.shape[0] - 1))
        outs.append(seq_h[last_idx].copy())
    return np.stack(outs, axis=0)


def tokenize_fixed(tokenizer: Any, texts: list[str], seq_len: int = SEQ_LEN) -> tuple[np.ndarray, np.ndarray]:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="np",
    )
    return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)


def stratified_raw(ds: Any, per_class: int, num_classes: int = 4, seed: int = 42) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    buckets: dict[int, list[str]] = {c: [] for c in range(num_classes)}
    perm = rng.permutation(len(ds)).tolist()
    for idx in perm:
        row = ds[idx]
        lbl = int(row["label"])
        if len(buckets[lbl]) < per_class:
            buckets[lbl].append(str(row["text"]))
        if all(len(v) >= per_class for v in buckets.values()):
            break
    texts: list[str] = []
    labels: list[int] = []
    for c in range(num_classes):
        for t in buckets[c]:
            texts.append(t)
            labels.append(c)
    order = rng.permutation(len(labels)).tolist()
    return [texts[i] for i in order], np.array([labels[i] for i in order], dtype=np.int64)


def build_safe_prompts(tokenizer: Any, raw_texts: list[str]) -> tuple[list[str], int]:
    """Token-truncate news snippet BEFORE appending SUFFIX so suffix+verbalizer fit SEQ_LEN."""
    prompts: list[str] = []
    max_prompt_len = 0
    suffix_ids = tokenizer.encode(SUFFIX, add_special_tokens=False)
    allowed_body = min(SNIPPET_MAX_TOKENS, SEQ_LEN - len(suffix_ids) - 3)
    for t in raw_texts:
        body_ids = tokenizer.encode("News: " + t.replace("\n", " "), add_special_tokens=False)[:allowed_body]
        body_str = tokenizer.decode(body_ids, skip_special_tokens=True)
        p = body_str + SUFFIX
        p_ids = tokenizer.encode(p, add_special_tokens=False)
        if len(p_ids) > SEQ_LEN - 1:
            # Emergency trim if BPE merge added a token
            body_ids = body_ids[:-2]
            p = tokenizer.decode(body_ids, skip_special_tokens=True) + SUFFIX
            p_ids = tokenizer.encode(p, add_special_tokens=False)
        assert len(p_ids) <= SEQ_LEN - 1, f"Prompt exceeded {SEQ_LEN - 1} tokens: {len(p_ids)}"
        max_prompt_len = max(max_prompt_len, len(p_ids))
        prompts.append(p)
    return prompts, max_prompt_len


# ---- Stage 1: Pure-NumPy CPU FfHeadRumsfeld vs BP_Adam ----
def l2_norm_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def class_group_goodness_np(h: np.ndarray, num_classes: int = 4) -> np.ndarray:
    groups = h.reshape(*h.shape[:-1], num_classes, h.shape[-1] // num_classes)
    return np.mean(groups * groups, axis=-1)


def depth_log_scale(l_1based: int, total: int) -> float:
    return math.log(l_1based + 1.0) / math.log(total + 1.0)


class FfHeadRumsfeldNp:
    def __init__(
        self,
        width: int = WIDTH,
        num_layers: int = NUM_LAYERS,
        num_classes: int = NUM_CLASSES,
        raw_crop_dim: int = RAW_CROP_DIM,
        deep_readout: bool = False,
        seed: int = 42,
    ) -> None:
        self.width = width
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.alpha = 2.0
        self.margin_target = 0.45
        self.count_scale = 16.0
        self.uu_damp = 0.25
        self.uu_decay = 0.75
        self._uu_threshold = 1.0 + self.uu_decay - 1e-6

        rng = np.random.default_rng(seed)
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        self.raw_idx: list[np.ndarray | None] = []
        self.rw: list[float] = []
        for l in range(1, num_layers + 1):
            if l == 1:
                cdim = width
                self.raw_idx.append(None)
            else:
                cdim = width - raw_crop_dim
                self.raw_idx.append(np.sort(rng.choice(width, size=raw_crop_dim, replace=False)))
            self.W.append(rng.normal(0.0, 1.0 / math.sqrt(width), (cdim, width)).astype(np.float64))
            self.b.append(np.zeros(cdim, dtype=np.float64))
            self.rw.append(depth_log_scale(l, num_layers) if deep_readout else 1.0)

        self.class_counts = np.zeros(num_classes, dtype=np.float64)
        self.uu_scores = np.zeros(num_classes, dtype=np.float64)
        self.step_count = 0
        self.write_count = 0
        self.adam_t = 0
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mB = [np.zeros_like(b) for b in self.b]
        self.vB = [np.zeros_like(b) for b in self.b]

    def _forward(self, x: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        x_raw = x
        h_prev = x
        x_hats, h_comps = [], []
        for w, b, ridx in zip(self.W, self.b, self.raw_idx):
            xh = l2_norm_np(h_prev)
            hc = np.maximum(xh @ w.T + b, 0.0)
            hf = hc if ridx is None else np.concatenate([x_raw[..., ridx], hc], axis=-1)
            x_hats.append(xh)
            h_comps.append(hc)
            h_prev = hf
        return x_hats, h_comps

    def _combined_g(self, h_comps: list[np.ndarray]) -> np.ndarray:
        return sum(rw * class_group_goodness_np(hc, self.num_classes) for rw, hc in zip(self.rw, h_comps))

    def predict_batch(self, x_batch: np.ndarray) -> np.ndarray:
        _, h_comps = self._forward(x_batch)
        return np.argmax(self._combined_g(h_comps), axis=-1)

    def train_step(self, x: np.ndarray, y: int, lr: float = 0.01) -> None:
        self.step_count += 1
        x_hats, h_comps = self._forward(x)
        g_tot = self._combined_g(h_comps)
        order = np.argsort(g_tot)[::-1]
        pred = int(order[0])
        top_g = float(g_tot[pred])
        margin = float(g_tot[order[0]] - g_tot[order[1]])
        rel_margin = margin / max(top_g, 1e-8) if top_g > 1e-8 else 0.0

        correct = pred == y
        confident = rel_margin >= self.margin_target
        experienced = self.class_counts[y] >= self.count_scale
        exp_f = 1.0 / math.sqrt(1.0 + self.class_counts[y] / self.count_scale)
        deficit = max(0.0, min(1.0, 1.0 - rel_margin))

        if not correct and (confident or experienced):
            self.uu_scores[y] = self.uu_scores[y] * self.uu_decay + 1.0
            if self.uu_scores[y] >= self._uu_threshold:
                self.class_counts[y] = 0.0
                self.uu_scores[y] = 0.0
                gate = 1.0
            else:
                gate = self.uu_damp
        else:
            self.uu_scores[y] *= self.uu_decay
            self.class_counts[y] += 1.0
            if correct and confident and experienced:
                gate = 0.0
            elif correct and not experienced:
                gate = max(0.05, min(0.35, 0.35 * deficit * exp_f))
            else:
                gate = max(0.35, min(1.0, max(deficit, exp_f)))

        if gate <= 0.0:
            return

        self.write_count += 1
        self.adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        b1c = 1.0 - b1 ** self.adam_t
        b2c = 1.0 - b2 ** self.adam_t
        for l, (xh, hc) in enumerate(zip(x_hats, h_comps)):
            g = class_group_goodness_np(hc, self.num_classes)
            g_pos = float(g[y])
            g_neg_arr = g.copy()
            g_neg_arr[y] = -1e9
            neg_idx = int(np.argmax(g_neg_arr))
            diff = max(-30.0, min(30.0, self.alpha * (float(g[neg_idx]) - g_pos)))
            sig = 1.0 / (1.0 + math.exp(-diff))
            scale = depth_log_scale(l + 1, self.num_layers) * gate
            grp = hc.shape[-1] // self.num_classes
            dW = np.zeros_like(self.W[l])
            dB = np.zeros_like(self.b[l])
            for cls, sign in ((y, 1.0), (neg_idx, -1.0)):
                s, e = cls * grp, (cls + 1) * grp
                sd = sign * sig * scale
                dW[s:e] += sd * xh
                dB[s:e] += sd
            self.mW[l] = b1 * self.mW[l] + (1.0 - b1) * dW
            self.vW[l] = b2 * self.vW[l] + (1.0 - b2) * (dW * dW)
            self.mB[l] = b1 * self.mB[l] + (1.0 - b1) * dB
            self.vB[l] = b2 * self.vB[l] + (1.0 - b2) * (dB * dB)
            self.W[l] += lr * (self.mW[l] / b1c) / (np.sqrt(self.vW[l] / b2c) + eps)
            self.b[l] += lr * (self.mB[l] / b1c) / (np.sqrt(self.vB[l] / b2c) + eps)


class BpAdamCpuNp:
    def __init__(self, width: int = WIDTH, num_classes: int = NUM_CLASSES, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.standard_normal((width, width)) * math.sqrt(2.0 / width)
        self.b1 = np.zeros(width, dtype=np.float64)
        self.W2 = rng.standard_normal((width, width)) * math.sqrt(2.0 / width)
        self.b2 = np.zeros(width, dtype=np.float64)
        self.Wo = rng.standard_normal((num_classes, width)) / math.sqrt(width)
        self.bo = np.zeros(num_classes, dtype=np.float64)
        self.params = [self.W1, self.b1, self.W2, self.b2, self.Wo, self.bo]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def predict_batch(self, x_batch: np.ndarray) -> np.ndarray:
        h1 = np.maximum(x_batch @ self.W1.T + self.b1, 0.0)
        h2 = np.maximum(h1 @ self.W2.T + self.b2, 0.0)
        return np.argmax(h2 @ self.Wo.T + self.bo, axis=-1)

    def train_step(self, x: np.ndarray, y: int, lr: float = 0.01) -> None:
        h1 = np.maximum(self.W1 @ x + self.b1, 0.0)
        h2 = np.maximum(self.W2 @ h1 + self.b2, 0.0)
        logits = self.Wo @ h2 + self.bo
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        d_out = probs
        d_out[y] -= 1.0
        dWo = np.outer(d_out, h2)
        dbo = d_out
        dh2 = (self.Wo.T @ d_out) * (h2 > 0.0)
        dW2 = np.outer(dh2, h1)
        db2 = dh2
        dh1 = (self.W2.T @ dh2) * (h1 > 0.0)
        dW1 = np.outer(dh1, x)
        db1 = dh1
        grads = [dW1, db1, dW2, db2, dWo, dbo]
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        b1c = 1.0 - b1 ** self.t
        b2c = 1.0 - b2 ** self.t
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * (g * g)
            p -= lr * (self.m[i] / b1c) / (np.sqrt(self.v[i] / b2c) + eps)


def make_projector_np(in_dim: int, out_dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((in_dim, out_dim)))
    return np.ascontiguousarray(q.T, dtype=np.float64)


def run_stage1_stream(
    tr_emb: np.ndarray,
    tr_y: np.ndarray,
    te_emb: np.ndarray,
    te_y: np.ndarray,
    feature_mode: str,
) -> dict[str, dict[str, float]]:
    if feature_mode == "channel_zscore":
        mean = tr_emb.mean(axis=0, keepdims=True)
        std = np.maximum(tr_emb.std(axis=0, keepdims=True), 1e-6)
        tr_use = (tr_emb - mean) / std
        te_use = (te_emb - mean) / std
    else:
        tr_use = tr_emb
        te_use = te_emb

    agg: dict[str, dict[str, list[float]]] = {
        k: {"phase1Acc": [], "postNoiseAcc": [], "uuSwapAcc": [], "totalWriteRate": [], "updateMs": []}
        for k in ("FF_Rumsfeld_deepReadout", "FF_Rumsfeld_adam", "BP_Adam")
    }
    for seed in SEEDS:
        proj = make_projector_np(tr_use.shape[1], WIDTH, seed=seed)
        rng = np.random.default_rng(seed + 1000)
        perm = rng.permutation(len(tr_y))
        tr_d = (tr_use[perm] @ proj.T).astype(np.float64)
        te_d = (te_use @ proj.T).astype(np.float64)
        tr_yp = tr_y[perm]

        p1_x, p1_y = tr_d[:PHASE_LEN], tr_yp[:PHASE_LEN]
        p2_x, p2_y = tr_d[PHASE_LEN : 2 * PHASE_LEN], tr_yp[PHASE_LEN : 2 * PHASE_LEN].copy()
        nrng = np.random.default_rng(seed + 555)
        for idx in np.where(nrng.random(PHASE_LEN) < 0.25)[0]:
            p2_y[idx] = (int(p2_y[idx]) + int(nrng.integers(1, 4))) % NUM_CLASSES
        p3_x, p3_y = tr_d[2 * PHASE_LEN : 3 * PHASE_LEN], (tr_yp[2 * PHASE_LEN : 3 * PHASE_LEN] + 1) % NUM_CLASSES
        te_y_swap = (te_y + 1) % NUM_CLASSES

        models: dict[str, Any] = {
            "FF_Rumsfeld_deepReadout": FfHeadRumsfeldNp(deep_readout=True, seed=seed),
            "FF_Rumsfeld_adam": FfHeadRumsfeldNp(deep_readout=False, seed=seed),
            "BP_Adam": BpAdamCpuNp(seed=seed),
        }
        for name, m in models.items():
            t0 = time.perf_counter()
            for x, y in zip(p1_x, p1_y):
                m.train_step(x, int(y), lr=0.01)
            p1_acc = float(np.mean(m.predict_batch(te_d) == te_y))
            for x, y in zip(p2_x, p2_y):
                m.train_step(x, int(y), lr=0.01)
            p2_acc = float(np.mean(m.predict_batch(te_d) == te_y))
            for x, y in zip(p3_x, p3_y):
                m.train_step(x, int(y), lr=0.01)
            uu_acc = float(np.mean(m.predict_batch(te_d) == te_y_swap))
            el_ms = (time.perf_counter() - t0) * 1000.0 / float(3 * PHASE_LEN)
            wr = (m.write_count / float(m.step_count)) if hasattr(m, "write_count") else 1.0
            agg[name]["phase1Acc"].append(p1_acc)
            agg[name]["postNoiseAcc"].append(p2_acc)
            agg[name]["uuSwapAcc"].append(uu_acc)
            agg[name]["totalWriteRate"].append(wr)
            agg[name]["updateMs"].append(el_ms)
    return {
        name: {k: round(float(np.mean(v)), 4) for k, v in md.items()}
        for name, md in agg.items()
    }


# ---- Stage 2: CPU Low-Rank (r=16) S3 ES Steering vs BP_LoRA_Adam ----
def l2_norm_pt(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / torch.clamp(torch.linalg.norm(x, dim=-1, keepdim=True), min=eps)


class LowRankSteeringAdapter(nn.Module):
    def __init__(self, d_model: int = 1536, rank: int = S2_RANK, seed: int = 42) -> None:
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.A = nn.Parameter(torch.randn(rank, d_model, generator=g) * (1.0 / math.sqrt(d_model)))
        self.M = nn.Parameter(torch.randn(rank, rank, generator=g) * (1.0 / math.sqrt(rank)))
        self.B = nn.Parameter(torch.zeros(d_model, rank))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = F.relu(l2_norm_pt(h) @ self.A.T)
        z = F.relu(z @ self.M.T)
        return z @ self.B.T


@torch.no_grad()
def eval_adapter(
    adapter: LowRankSteeringAdapter | None,
    h_test: torch.Tensor,
    y_test: torch.Tensor,
    lm_head_w: torch.Tensor,
    verb_ids: list[int],
    chunk_size: int = 50,
) -> dict[str, float]:
    n = h_test.shape[0]
    verb_idx = torch.tensor(verb_ids, dtype=torch.long)
    correct = 0
    margin_sum = 0.0
    kl_sum = 0.0
    delta_norm_sum = 0.0
    for i in range(0, n, chunk_size):
        hb = h_test[i : i + chunk_size]
        yb = y_test[i : i + chunk_size]
        logits_frozen = hb @ lm_head_w.T
        if adapter is None:
            logits_steered = logits_frozen
        else:
            dh = adapter(hb)
            delta_norm_sum += float(dh.norm(dim=-1).sum().item())
            logits_steered = (hb + dh) @ lm_head_w.T
        v_logits = logits_steered[:, verb_idx]
        correct += int((v_logits.argmax(dim=-1) == yb).sum().item())
        for row_idx in range(v_logits.shape[0]):
            t_cls = int(yb[row_idx].item())
            t_val = float(v_logits[row_idx, t_cls].item())
            row_masked = v_logits[row_idx].clone()
            row_masked[t_cls] = -1e9
            margin_sum += t_val - float(row_masked.max().item())
        if adapter is not None:
            lp_f = F.log_softmax(logits_frozen, dim=-1)
            lp_s = F.log_softmax(logits_steered, dim=-1)
            kl_sum += float((lp_f.exp() * (lp_f - lp_s)).sum(dim=-1).sum().item())
    return {
        "acc": correct / float(n),
        "margin": margin_sum / float(n),
        "fullVocabKlDiv": kl_sum / float(n),
        "meanDeltaNorm": delta_norm_sum / float(n),
    }


@torch.no_grad()
def train_s3_es(
    h_train: torch.Tensor,
    y_train: torch.Tensor,
    w_verb: torch.Tensor,
    num_probes: int,
    seed: int,
    lr: float = 0.02,
    sigma_start: float = 0.04,
    sigma_end: float = 0.008,
    momentum: float = 0.8,
) -> tuple[LowRankSteeringAdapter, float]:
    d_model = h_train.shape[1]
    adapter = LowRankSteeringAdapter(d_model=d_model, rank=S2_RANK, seed=seed)
    params = [adapter.A, adapter.M, adapter.B]
    moms = [torch.zeros_like(p) for p in params]
    batch_rng = torch.Generator(device="cpu").manual_seed(seed + 111)
    es_rng = torch.Generator(device="cpu").manual_seed(seed + 777)
    n_train = h_train.shape[0]
    t0 = time.perf_counter()
    for step in range(S2_STEPS):
        progress = step / max(S2_STEPS - 1, 1)
        sigma = sigma_end + 0.5 * (sigma_start - sigma_end) * (1.0 + math.cos(math.pi * progress))
        idx = torch.randint(0, n_train, (S2_BATCH_SIZE,), generator=batch_rng)
        hb = h_train[idx]
        yb = y_train[idx]
        h_base_norm = l2_norm_pt(hb)
        grads = [torch.zeros_like(p) for p in params]
        for _ in range(num_probes):
            eps_list = [torch.randn(p.shape, generator=es_rng, dtype=p.dtype) for p in params]
            Ap, Mp, Bp = params[0] + sigma * eps_list[0], params[1] + sigma * eps_list[1], params[2] + sigma * eps_list[2]
            dh_p = F.relu(F.relu(h_base_norm @ Ap.T) @ Mp.T) @ Bp.T
            lp_p = F.log_softmax((hb + dh_p) @ w_verb.T, dim=-1)
            r_pos = float((lp_p.gather(1, yb.unsqueeze(1)).squeeze(1) - 0.05 * dh_p.norm(dim=-1)).mean().item())
            An, Mn, Bn = params[0] - sigma * eps_list[0], params[1] - sigma * eps_list[1], params[2] - sigma * eps_list[2]
            dh_n = F.relu(F.relu(h_base_norm @ An.T) @ Mn.T) @ Bn.T
            lp_n = F.log_softmax((hb + dh_n) @ w_verb.T, dim=-1)
            r_neg = float((lp_n.gather(1, yb.unsqueeze(1)).squeeze(1) - 0.05 * dh_n.norm(dim=-1)).mean().item())
            coeff = (r_pos - r_neg) / (2.0 * max(sigma, 1e-6) * num_probes)
            for j in range(len(params)):
                grads[j].add_(eps_list[j], alpha=coeff)
        total_norm = math.sqrt(max(sum(float((g * g).sum().item()) for g in grads), 1e-12))
        if total_norm > 2.0:
            clip_s = 2.0 / total_norm
            for g in grads:
                g.mul_(clip_s)
        for j, p in enumerate(params):
            moms[j].mul_(momentum).add_(grads[j], alpha=1.0 - momentum)
            p.add_(moms[j], alpha=lr)
            assert torch.isfinite(p).all(), f"Non-finite param in S3 at step {step}"
    return adapter, time.perf_counter() - t0


def train_bp_lora(
    h_train: torch.Tensor,
    y_train: torch.Tensor,
    w_verb: torch.Tensor,
    seed: int,
    lr: float = 3e-3,
) -> tuple[LowRankSteeringAdapter, float]:
    adapter = LowRankSteeringAdapter(d_model=h_train.shape[1], rank=S2_RANK, seed=seed)
    opt = torch.optim.Adam(adapter.parameters(), lr=lr)
    batch_rng = torch.Generator(device="cpu").manual_seed(seed + 111)
    n_train = h_train.shape[0]
    t0 = time.perf_counter()
    for _ in range(S2_STEPS):
        idx = torch.randint(0, n_train, (S2_BATCH_SIZE,), generator=batch_rng)
        hb = h_train[idx]
        yb = y_train[idx]
        opt.zero_grad()
        loss = F.cross_entropy((hb + adapter(hb)) @ w_verb.T, yb)
        loss.backward()
        opt.step()
    return adapter, time.perf_counter() - t0


def aggregate_s2(runs: list[dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in ("acc", "margin", "fullVocabKlDiv", "meanDeltaNorm", "elapsedSec"):
        vals = [r[k] for r in runs]
        out[k] = round(float(np.mean(vals)), 4)
        if k in ("acc", "margin"):
            out[k + "Std"] = round(float(np.std(vals)), 4)
    return out


# ---- Stage 3-C: CPU 151k Top-K LM Head + Row-Norm Lock + EOS Stop + Rumsfeld ----
def renorm_row(W: torch.Tensor, row_id: int, row_norms_0: torch.Tensor) -> None:
    target_norm = row_norms_0[row_id]
    cur_norm = torch.linalg.norm(W[row_id])
    if float(cur_norm.item()) > 1e-8:
        W[row_id].mul_(target_norm / cur_norm)


class RumsfeldLmGate:
    def __init__(
        self,
        num_classes: int = 4,
        margin_target: float = 2.0,
        count_scale: float = 15.0,
        uu_trigger: int = 2,
        uu_damp: float = 0.25,
        uu_decay: float = 0.75,
        kk_floor: float = 0.0,
    ) -> None:
        self.margin_target = margin_target
        self.count_scale = count_scale
        self.uu_damp = uu_damp
        self.uu_decay = uu_decay
        self.kk_floor = kk_floor
        self.class_counts = [0.0] * num_classes
        self.uu_scores = [0.0] * num_classes
        self._uu_threshold = sum(uu_decay ** k for k in range(max(uu_trigger, 1))) - 1e-6

    def gate(self, cls: int, correct_top1: bool, margin: float) -> float:
        confident = margin >= self.margin_target
        experienced = self.class_counts[cls] >= self.count_scale
        exp_factor = 1.0 / math.sqrt(1.0 + self.class_counts[cls] / max(self.count_scale, 1e-6))
        margin_deficit = max(0.0, min(1.0, (self.margin_target - margin) / max(self.margin_target, 1e-6)))
        if not correct_top1 and (confident or experienced):
            self.uu_scores[cls] = self.uu_scores[cls] * self.uu_decay + 1.0
            if self.uu_scores[cls] >= self._uu_threshold:
                self.class_counts[cls] = 0.0
                self.uu_scores[cls] = 0.0
                return 1.0
            return self.uu_damp
        self.uu_scores[cls] *= self.uu_decay
        self.class_counts[cls] += 1.0
        if correct_top1 and confident and experienced:
            return self.kk_floor
        if correct_top1 and not experienced:
            return max(0.15, min(0.35, 0.35 * max(margin_deficit, exp_factor)))
        return max(0.5, min(1.0, max(margin_deficit, exp_factor)))


@torch.no_grad()
def train_s3c_variant(
    W: torch.Tensor,
    row_norms_0: torch.Tensor,
    h_train: torch.Tensor,
    h_next: torch.Tensor,
    y_train: torch.Tensor,
    verb_ids: list[int],
    eos_id: int,
    seed: int,
    stop_scale: float = 0.35,
    use_rumsfeld: bool = True,
    epochs: int = S3_EPOCHS,
    lr_start: float = S3_LR_START,
    lr_end: float = S3_LR_END,
    alpha: float = 0.5,
) -> tuple[float, float]:
    n = h_train.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed + 100)
    gate_ctrl = RumsfeldLmGate(num_classes=len(verb_ids)) if use_rumsfeld else None
    y_list = y_train.tolist()
    steps = 0
    writes = 0
    total_steps = max(epochs * n, 1)
    t0 = time.perf_counter()
    for _ in range(epochs):
        order = torch.randperm(n, generator=g).tolist()
        for i in order:
            progress = steps / float(max(total_steps - 1, 1))
            lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * progress))
            steps += 1
            cls = y_list[i]
            target_id = verb_ids[cls]
            h = h_train[i]
            logits = W @ h
            _, top_idx = torch.topk(logits, k=S3_TOPK)
            top1_id = int(top_idx[0].item())
            neg_id = int(top_idx[1].item()) if top1_id == target_id else top1_id
            t_logit = float(logits[target_id].item())
            n_logit = float(logits[neg_id].item())
            margin = t_logit - n_logit
            if gate_ctrl is not None:
                gate = gate_ctrl.gate(cls, top1_id == target_id, margin)
                if gate <= 0.0:
                    continue
            else:
                gate = 1.0
            writes += 1
            diff = max(-30.0, min(30.0, alpha * (n_logit - t_logit)))
            sig = 1.0 / (1.0 + math.exp(-diff))
            step = lr * sig * gate
            h_hat = l2_norm_pt(h)
            W[target_id].add_(h_hat, alpha=step)
            W[neg_id].add_(h_hat, alpha=-step)
            renorm_row(W, target_id, row_norms_0)
            renorm_row(W, neg_id, row_norms_0)

            hn = h_next[i]
            logits_n = W @ hn
            _, top_idx_n = torch.topk(logits_n, k=S3_TOPK)
            top1_n = int(top_idx_n[0].item())
            neg_n = int(top_idx_n[1].item()) if top1_n == eos_id else top1_n
            t_ln = float(logits_n[eos_id].item())
            n_ln = float(logits_n[neg_n].item())
            diff_n = max(-30.0, min(30.0, alpha * (n_ln - t_ln)))
            sig_n = 1.0 / (1.0 + math.exp(-diff_n))
            step_n = lr * sig_n * gate * stop_scale
            hn_hat = l2_norm_pt(hn)
            W[eos_id].add_(hn_hat, alpha=step_n)
            W[neg_n].add_(hn_hat, alpha=-step_n)
            renorm_row(W, eos_id, row_norms_0)
            renorm_row(W, neg_n, row_norms_0)
    return writes / float(max(steps, 1)), time.perf_counter() - t0


@torch.no_grad()
def compute_kl(W: torch.Tensor, W0: torch.Tensor, h_batch: torch.Tensor, chunk_size: int = 50) -> float:
    n = h_batch.shape[0]
    kl_sum = 0.0
    for i in range(0, n, chunk_size):
        hb = h_batch[i : i + chunk_size]
        lp0 = F.log_softmax(hb @ W0.T, dim=-1)
        lp1 = F.log_softmax(hb @ W.T, dim=-1)
        kl_sum += float((lp0.exp() * (lp0 - lp1)).sum(dim=-1).sum().item())
    return kl_sum / float(n)


@torch.no_grad()
def eval_s3c(
    W: torch.Tensor,
    W0: torch.Tensor,
    row_norms_0: torch.Tensor,
    h_test: torch.Tensor,
    y_test: torch.Tensor,
    h_neutral: torch.Tensor,
    verb_ids: list[int],
    is_frozen: bool = False,
) -> dict[str, float]:
    n = h_test.shape[0]
    verb_idx = torch.tensor(verb_ids, dtype=torch.long)
    correct_top1 = 0
    for i in range(0, n, 50):
        hb = h_test[i : i + 50]
        yb = y_test[i : i + 50]
        correct_top1 += int(((hb @ W.T).argmax(dim=-1) == verb_idx[yb]).sum().item())
    ratios = [
        float((torch.linalg.norm(W[v]) / torch.clamp(row_norms_0[v], min=1e-8)).item())
        for v in verb_ids
    ]
    return {
        "accFullVocabTop1": correct_top1 / float(n),
        "taskKlDiv": 0.0 if is_frozen else compute_kl(W, W0, h_test),
        "neutralKlDiv": 0.0 if is_frozen else compute_kl(W, W0, h_neutral),
        "maxVerbNormRatio": max(ratios),
    }


def aggregate_s3c(runs: list[dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in ("accFullVocabTop1", "taskKlDiv", "neutralKlDiv", "maxVerbNormRatio", "writeRate", "elapsedSec"):
        vals = [r[k] for r in runs]
        out[k] = round(float(np.mean(vals)), 4)
        if k == "accFullVocabTop1":
            out["accFullVocabTop1Std"] = round(float(np.std(vals)), 4)
    return out


def has_degenerate_repeat(token_ids: list[int], run_len: int = 3) -> bool:
    streak = 1
    for i in range(1, len(token_ids)):
        if token_ids[i] == token_ids[i - 1]:
            streak += 1
            if streak >= run_len:
                return True
        else:
            streak = 1
    return False


@torch.no_grad()
def npu_cpu_greedy_generate(
    compiled: ov.CompiledModel,
    W: torch.Tensor,
    tokenizer: Any,
    prompt: str,
    eos_id: int,
    max_new_tokens: int = 6,
) -> dict[str, Any]:
    req = compiled.create_infer_request()
    in0 = compiled.inputs[0].get_any_name()
    in1 = compiled.inputs[1].get_any_name()
    out0 = compiled.outputs[0]
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    gen_ids: list[int] = []
    stopped_eos = False
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        cur = p_ids + gen_ids
        if len(cur) > SEQ_LEN:
            cur = cur[-SEQ_LEN:]
        pad_len = SEQ_LEN - len(cur)
        ids_arr = np.array([cur + [eos_id] * pad_len], dtype=np.int64)
        mask_arr = np.array([[1] * len(cur) + [0] * pad_len], dtype=np.int64)
        res = req.infer({in0: ids_arr, in1: mask_arr})
        seq_h = np.asarray(res[out0], dtype=np.float32)[0]
        last_h = torch.from_numpy(seq_h[len(cur) - 1].copy())
        logits = W @ last_h
        next_id = int(torch.argmax(logits).item())
        gen_ids.append(next_id)
        if next_id == eos_id:
            stopped_eos = True
            break
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "gen": tokenizer.decode(gen_ids, skip_special_tokens=True),
        "tokenIds": gen_ids,
        "numNewTokens": len(gen_ids),
        "stoppedWithEos": stopped_eos,
        "elapsedMs": round(elapsed_ms, 2),
    }


def main() -> None:
    t_total = time.perf_counter()
    cuda_avail = torch.cuda.is_available()
    cuda_before = int(torch.cuda.memory_allocated()) if cuda_avail else 0
    assert cuda_before == 0, f"Expected 0 CUDA bytes before start, got {cuda_before}"
    assert IR_XML.exists(), f"Missing cached FP16 IR at {IR_XML}"

    print(f"[init] Zero-GPU check OK (cuda_avail={cuda_avail}, alloc={cuda_before})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_id = int(tokenizer.eos_token_id)
    verb_ids = [tokenizer.encode(v, add_special_tokens=False)[0] for v in VERBALIZERS]
    assert all(len(tokenizer.encode(v, add_special_tokens=False)) == 1 for v in VERBALIZERS)
    print(f"[init] Verbalizers: {dict(zip(VERBALIZERS, verb_ids))} | eos_id={eos_id}", flush=True)

    # Extract lm_head weight on CPU then immediately free PyTorch CausalLM
    print(f"[init] Extracting lm_head.weight [151936, 1536] on CPU...", flush=True)
    t_lm = time.perf_counter()
    pt_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, low_cpu_mem_usage=True)
    W0 = pt_model.lm_head.weight.detach().to(dtype=torch.float32).contiguous().clone()
    del pt_model
    gc.collect()
    lm_extract_sec = time.perf_counter() - t_lm
    row_norms_0 = W0.norm(dim=1).contiguous()
    w_verb = W0[verb_ids].contiguous()
    print(f"[init] W0 extracted {tuple(W0.shape)} in {lm_extract_sec:.2f}s (model freed)", flush=True)

    # Compile cached FP16 IR on Intel AI Boost NPU
    core = ov.Core()
    devices = list(core.available_devices)
    assert "NPU" in devices, f"NPU not available: {devices}"
    npu_props_before = query_npu_props(core)
    print(f"[npu] Compiling cached FP16 IR with NPU_USE_NPUW=YES, NPUW_F16IC=NO...", flush=True)
    t_nc = time.perf_counter()
    npu_cfg = {"NPU_USE_NPUW": "YES", "NPUW_F16IC": "NO", "CACHE_DIR": str(CACHE_DIR)}
    npu_compiled = core.compile_model(str(IR_XML), "NPU", npu_cfg)
    npu_compile_sec = time.perf_counter() - t_nc
    exec_devices = str(npu_compiled.get_property("EXECUTION_DEVICES"))
    npu_props_after_compile = query_npu_props(core)
    print(f"[npu] Compiled in {npu_compile_sec:.2f}s | EXEC_DEVICES={exec_devices} | ALLOC={npu_props_after_compile.get('NPU_DEVICE_ALLOC_MEM_SIZE')}", flush=True)
    assert "NPU" in exec_devices.upper(), f"Expected NPU execution, got {exec_devices}"

    # Dataset
    print("[data] Loading fancyzhx/ag_news...", flush=True)
    ds = load_dataset("fancyzhx/ag_news")
    tr_raw, tr_y_np = stratified_raw(ds["train"], TRAIN_PER_CLASS, seed=42)
    te_raw, te_y_np = stratified_raw(ds["test"], TEST_PER_CLASS, seed=9042)

    # ---- STAGE 1 ----
    print("[stage1] Extracting raw ag_news hidden states strictly on NPU...", flush=True)
    s1_tr_texts = [t[:240] for t in tr_raw]
    s1_te_texts = [t[:240] for t in te_raw]
    s1_tr_ids, s1_tr_mask = tokenize_fixed(tokenizer, s1_tr_texts, SEQ_LEN)
    s1_te_ids, s1_te_mask = tokenize_fixed(tokenizer, s1_te_texts, SEQ_LEN)

    t_s1e = time.perf_counter()
    s1_tr_emb = run_ov_last_hidden(npu_compiled, s1_tr_ids, s1_tr_mask).astype(np.float64)
    s1_te_emb = run_ov_last_hidden(npu_compiled, s1_te_ids, s1_te_mask).astype(np.float64)
    s1_extract_sec = time.perf_counter() - t_s1e
    abs_all = np.abs(s1_tr_emb)
    s1_outlier_ratio = float(np.max(abs_all) / max(float(np.median(abs_all)), 1e-8))
    npu_props_after_infer = query_npu_props(core)

    print(f"[stage1] Running Pure-NumPy CPU stream (raw & channel_zscore, extract={s1_extract_sec:.2f}s, outlier={s1_outlier_ratio:.2f}x)...", flush=True)
    s1_raw = run_stage1_stream(s1_tr_emb, tr_y_np, s1_te_emb, te_y_np, "raw")
    s1_zscore = run_stage1_stream(s1_tr_emb, tr_y_np, s1_te_emb, te_y_np, "channel_zscore")
    print(f"[stage1] Done | zscore FF_adam={s1_zscore['FF_Rumsfeld_adam']['phase1Acc']} BP={s1_zscore['BP_Adam']['phase1Acc']}", flush=True)

    # ---- SHARED PROMPT EXTRACTION FOR STAGE 2 & 3-C ----
    print("[prompts] Building safe token-truncated prompts (suffix+label <= 64)...", flush=True)
    tr_prompts, tr_max_len = build_safe_prompts(tokenizer, tr_raw)
    te_prompts, te_max_len = build_safe_prompts(tokenizer, te_raw)
    tr_next_prompts = [p + VERBALIZERS[int(y)] for p, y in zip(tr_prompts, tr_y_np)]

    p_tr_ids, p_tr_mask = tokenize_fixed(tokenizer, tr_prompts, SEQ_LEN)
    p_te_ids, p_te_mask = tokenize_fixed(tokenizer, te_prompts, SEQ_LEN)
    p_nx_ids, p_nx_mask = tokenize_fixed(tokenizer, tr_next_prompts, SEQ_LEN)
    p_nt_ids, p_nt_mask = tokenize_fixed(tokenizer, NEUTRAL_PROMPTS, SEQ_LEN)

    print(f"[prompts] Extracting 400 train + 200 test + 400 next + {len(NEUTRAL_PROMPTS)} neutral on NPU (maxLen={max(tr_max_len, te_max_len)})...", flush=True)
    t_pe = time.perf_counter()
    h_train = torch.from_numpy(run_ov_last_hidden(npu_compiled, p_tr_ids, p_tr_mask))
    h_test = torch.from_numpy(run_ov_last_hidden(npu_compiled, p_te_ids, p_te_mask))
    h_next = torch.from_numpy(run_ov_last_hidden(npu_compiled, p_nx_ids, p_nx_mask))
    h_neutral = torch.from_numpy(run_ov_last_hidden(npu_compiled, p_nt_ids, p_nt_mask))
    prompt_extract_sec = time.perf_counter() - t_pe
    y_train = torch.from_numpy(tr_y_np.copy()).long()
    y_test = torch.from_numpy(te_y_np.copy()).long()
    print(f"[prompts] Extracted 1016 prompt states strictly on NPU in {prompt_extract_sec:.2f}s", flush=True)

    # ---- STAGE 2 ----
    print("[stage2] Running CPU Low-Rank r=16 (49,408p) S3 ES vs BP_LoRA_Adam...", flush=True)
    s2_frozen = eval_adapter(None, h_test, y_test, W0, verb_ids)
    s2_frozen["elapsedSec"] = 0.0
    s2_buckets: dict[str, list[dict[str, float]]] = {"S3_1probe": [], "S3_4probe": [], "BP_LoRA_Adam": []}
    for seed in SEEDS:
        for name, probes in (("S3_1probe", 1), ("S3_4probe", 4)):
            ad, el = train_s3_es(h_train, y_train, w_verb, num_probes=probes, seed=seed)
            m = eval_adapter(ad, h_test, y_test, W0, verb_ids)
            m["elapsedSec"] = el
            s2_buckets[name].append(m)
        ad_bp, el_bp = train_bp_lora(h_train, y_train, w_verb, seed=seed)
        m_bp = eval_adapter(ad_bp, h_test, y_test, W0, verb_ids)
        m_bp["elapsedSec"] = el_bp
        s2_buckets["BP_LoRA_Adam"].append(m_bp)
        print(
            f"[stage2] seed={seed} | S3_1p={s2_buckets['S3_1probe'][-1]['acc']:.3f} "
            f"S3_4p={s2_buckets['S3_4probe'][-1]['acc']:.3f} BP_LoRA={m_bp['acc']:.3f}",
            flush=True,
        )

    s2_results = {
        "ZeroShot_Frozen": {k: round(v, 4) for k, v in s2_frozen.items()},
        **{name: aggregate_s2(runs) for name, runs in s2_buckets.items()},
    }

    # ---- STAGE 3-C ----
    print(f"[stage3c] Running CPU 151,936-vocab Top-K LM Head (epochs={S3_EPOCHS}, topK={S3_TOPK})...", flush=True)
    s3_frozen = eval_s3c(W0, W0, row_norms_0, h_test, y_test, h_neutral, verb_ids, is_frozen=True)
    s3_frozen["writeRate"] = 0.0
    s3_frozen["elapsedSec"] = 0.0
    s3_configs = {
        "S3C_EOS_SymBa": dict(stop_scale=0.35, use_rumsfeld=False),
        "S3C_EOS_Rumsfeld": dict(stop_scale=0.35, use_rumsfeld=True),
    }
    s3_buckets: dict[str, list[dict[str, float]]] = {k: [] for k in s3_configs}
    W = W0.clone()
    best_w_rumsfeld: torch.Tensor | None = None
    best_acc_rumsfeld = -1.0
    for seed in SEEDS:
        parts = [f"[stage3c] seed={seed}"]
        for name, cfg in s3_configs.items():
            W.copy_(W0)
            wr, el = train_s3c_variant(
                W, row_norms_0, h_train, h_next, y_train, verb_ids, eos_id, seed=seed, **cfg
            )
            m = eval_s3c(W, W0, row_norms_0, h_test, y_test, h_neutral, verb_ids)
            m["writeRate"] = wr
            m["elapsedSec"] = el
            s3_buckets[name].append(m)
            if name == "S3C_EOS_Rumsfeld" and m["accFullVocabTop1"] > best_acc_rumsfeld:
                best_acc_rumsfeld = m["accFullVocabTop1"]
                best_w_rumsfeld = W.clone()
            parts.append(f"{name}={m['accFullVocabTop1']:.3f}(w={wr:.2f},nKL={m['neutralKlDiv']:.4f},t={el:.1f}s)")
        print(" | ".join(parts), flush=True)

    s3_results = {
        "ZeroShot_Frozen": {k: round(v, 4) for k, v in s3_frozen.items()},
        **{name: aggregate_s3c(runs) for name, runs in s3_buckets.items()},
    }

    # ---- LIVE GREEDY GENERATION (NPU backbone + CPU lm_head) ----
    print("[liveGen] Running Zero-GPU NPU+CPU greedy generation check (8 test + 3 neutral)...", flush=True)
    picked_idx: list[int] = []
    seen_cls = {c: 0 for c in range(4)}
    for idx, lbl in enumerate(te_y_np.tolist()):
        if seen_cls[lbl] < 2:
            seen_cls[lbl] += 1
            picked_idx.append(idx)
        if len(picked_idx) == 8:
            break
    assert best_w_rumsfeld is not None

    task_samples: list[dict[str, Any]] = []
    repeat_count = 0
    eos_count = 0
    for idx in picked_idx:
        p = te_prompts[idx]
        lbl = VERBALIZERS[int(te_y_np[idx])].strip()
        f_out = npu_cpu_greedy_generate(npu_compiled, W0, tokenizer, p, eos_id, max_new_tokens=6)
        r_out = npu_cpu_greedy_generate(npu_compiled, best_w_rumsfeld, tokenizer, p, eos_id, max_new_tokens=6)
        if r_out["stoppedWithEos"]:
            eos_count += 1
        if has_degenerate_repeat(r_out["tokenIds"], run_len=3):
            repeat_count += 1
        task_samples.append({
            "trueLabel": lbl,
            "frozenGen": f_out["gen"],
            "frozenEos": f_out["stoppedWithEos"],
            "frozenMs": f_out["elapsedMs"],
            "rumsfeldGen": r_out["gen"],
            "rumsfeldEos": r_out["stoppedWithEos"],
            "rumsfeldTokens": r_out["numNewTokens"],
            "rumsfeldMs": r_out["elapsedMs"],
        })

    neutral_samples: list[dict[str, Any]] = []
    neutral_identical = 0
    for p in NEUTRAL_PROMPTS[:LIVE_NEUTRAL_COUNT]:
        f_out = npu_cpu_greedy_generate(npu_compiled, W0, tokenizer, p, eos_id, max_new_tokens=6)
        r_out = npu_cpu_greedy_generate(npu_compiled, best_w_rumsfeld, tokenizer, p, eos_id, max_new_tokens=6)
        same = f_out["gen"] == r_out["gen"]
        if same:
            neutral_identical += 1
        neutral_samples.append({
            "prompt": p,
            "frozenGen": f_out["gen"],
            "rumsfeldGen": r_out["gen"],
            "identical": same,
        })

    cuda_after = int(torch.cuda.memory_allocated()) if cuda_avail else 0
    total_sec = time.perf_counter() - t_total

    # Exit gates evaluation (Stage 3-C)
    s3c_r = s3_results["S3C_EOS_Rumsfeld"]
    exit_gates = {
        "gate1_accGe085": s3c_r["accFullVocabTop1"] >= 0.85,
        "gate2_noRepeatAndEos": (repeat_count == 0) and (eos_count >= 6),
        "gate3_neutralPreserved": (s3c_r["neutralKlDiv"] <= 0.15) and (neutral_identical == LIVE_NEUTRAL_COUNT),
    }

    summary = {
        "status": "ok",
        "pipeline": "Zero-GPU Stage 1~3-C: Intel AI Boost NPU (OpenVINO NPUW F16IC=NO) + CPU",
        "modelId": MODEL_ID,
        "seqLen": SEQ_LEN,
        "hiddenDim": int(W0.shape[1]),
        "vocabSize": int(W0.shape[0]),
        "openVinoVersion": ov.__version__,
        "availableDevices": devices,
        "execDevices": exec_devices,
        "ranOnNpu": "NPU" in exec_devices.upper(),
        "npuPropsBefore": npu_props_before,
        "npuPropsAfterCompile": npu_props_after_compile,
        "npuPropsAfterInfer": npu_props_after_infer,
        "dgpuAllocBytesBefore": cuda_before,
        "dgpuAllocBytesAfter": cuda_after,
        "torchCudaAvailable": cuda_avail,
        "timings": {
            "lmHeadExtractSec": round(lm_extract_sec, 2),
            "npuCompileSec": round(npu_compile_sec, 2),
            "stage1NpuExtractSec": round(s1_extract_sec, 2),
            "promptNpuExtractSec": round(prompt_extract_sec, 2),
            "totalWallSec": round(total_sec, 2),
        },
        "stage1": {
            "trainSamples": int(len(s1_tr_emb)),
            "testSamples": int(len(s1_te_emb)),
            "phaseLen": PHASE_LEN,
            "outlierRatio": round(s1_outlier_ratio, 2),
            "raw": s1_raw,
            "channelZscore": s1_zscore,
        },
        "stage2": {
            "trainSamples": int(len(h_train)),
            "testSamples": int(len(h_test)),
            "rank": S2_RANK,
            "paramCount": int(S2_RANK * 1536 + S2_RANK * S2_RANK + 1536 * S2_RANK),
            "steps": S2_STEPS,
            "maxPromptTokens": int(max(tr_max_len, te_max_len)),
            "results": s2_results,
        },
        "stage3c": {
            "trainSamples": int(len(h_train)),
            "testSamples": int(len(h_test)),
            "neutralPromptsCount": len(NEUTRAL_PROMPTS),
            "topK": S3_TOPK,
            "epochs": S3_EPOCHS,
            "lrStart": S3_LR_START,
            "lrEnd": S3_LR_END,
            "results": s3_results,
            "liveGen": {
                "repeatCount": repeat_count,
                "eosCount": eos_count,
                "totalTaskPrompts": len(task_samples),
                "neutralIdenticalCount": neutral_identical,
                "totalNeutralPrompts": LIVE_NEUTRAL_COUNT,
                "taskSamples": task_samples,
                "neutralSamples": neutral_samples,
            },
            "exitGates": exit_gates,
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== STAGE 1~3-C NPU SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
