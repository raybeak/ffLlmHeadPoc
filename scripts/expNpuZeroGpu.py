"""Zero-GPU Heterogeneous Pipeline: Intel AI Boost NPU (OpenVINO) + Pure-NumPy CPU FfHeadRumsfeld."""

from __future__ import annotations

import os

# Enforce strict zero-CUDA execution before importing torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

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
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "results" / "npu_zerogpu_minilm_agnews.json"
SEQ_LEN = 64
TRAIN_PER_CLASS = 100
TEST_PER_CLASS = 50
PHASE_LEN = 128
WIDTH = 64
NUM_LAYERS = 2
NUM_CLASSES = 4
RAW_CROP_DIM = 16
SEEDS = (42, 101, 202)


class MeanPoolEncoder(nn.Module):
    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(out.dtype)
        summed = (out * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom


def stratified_take(ds, per_class: int, num_classes: int = 4, seed: int = 42) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    buckets: dict[int, list[str]] = {c: [] for c in range(num_classes)}
    perm = rng.permutation(len(ds)).tolist()
    for idx in perm:
        row = ds[idx]
        lbl = int(row["label"])
        if len(buckets[lbl]) < per_class:
            buckets[lbl].append(str(row["text"])[:240])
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


def tokenize_fixed(tokenizer, texts: list[str], seq_len: int = SEQ_LEN) -> tuple[np.ndarray, np.ndarray]:
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="np",
    )
    return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)


def run_ov_embeddings(compiled, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
    req = compiled.create_infer_request()
    in0 = compiled.inputs[0].get_any_name()
    in1 = compiled.inputs[1].get_any_name()
    outs: list[np.ndarray] = []
    for i in range(len(ids)):
        res = req.infer({in0: ids[i : i + 1], in1: mask[i : i + 1]})
        vec = np.asarray(res[compiled.outputs[0]], dtype=np.float32)[0]
        outs.append(vec)
    return np.stack(outs, axis=0)


# ---- Pure-NumPy CPU FF Head (matches ffAnalogNpu.core.ffRumsfeld) ----
def l2_norm_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


def class_group_goodness_np(h: np.ndarray, num_classes: int = 4) -> np.ndarray:
    dim = h.shape[-1]
    groups = h.reshape(*h.shape[:-1], num_classes, dim // num_classes)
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


def main() -> None:
    cuda_avail = torch.cuda.is_available()
    cuda_mem = int(torch.cuda.memory_allocated()) if cuda_avail else 0
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} -> torch.cuda.is_available()={cuda_avail}, allocBytes={cuda_mem}", flush=True)
    assert cuda_mem == 0, f"Expected 0 CUDA memory allocated, got {cuda_mem}"

    core = ov.Core()
    devices = core.available_devices
    assert "NPU" in devices, f"NPU not found in {devices}"
    npu_name = str(core.get_property("NPU", "FULL_DEVICE_NAME"))
    print(f"OpenVINO {ov.__version__} | Devices={devices} | NPU={npu_name}", flush=True)

    print(f"Loading cached fancyzhx/ag_news & {MODEL_ID} (CPU only)...", flush=True)
    ds = load_dataset("fancyzhx/ag_news")
    tr_texts, tr_y = stratified_take(ds["train"], TRAIN_PER_CLASS, seed=42)
    te_texts, te_y = stratified_take(ds["test"], TEST_PER_CLASS, seed=9042)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tr_ids, tr_mask = tokenize_fixed(tokenizer, tr_texts, SEQ_LEN)
    te_ids, te_mask = tokenize_fixed(tokenizer, te_texts, SEQ_LEN)

    pt_model = AutoModel.from_pretrained(MODEL_ID)
    pt_model.eval()
    wrapper = MeanPoolEncoder(pt_model)

    dummy_ids = torch.ones((1, SEQ_LEN), dtype=torch.int64)
    dummy_mask = torch.ones((1, SEQ_LEN), dtype=torch.int64)
    t_conv = time.perf_counter()
    ov_model = ov.convert_model(wrapper, example_input=(dummy_ids, dummy_mask))
    ov_model.reshape({0: [1, SEQ_LEN], 1: [1, SEQ_LEN]})
    convert_sec = time.perf_counter() - t_conv

    t_nc = time.perf_counter()
    npu_compiled = core.compile_model(ov_model, "NPU")
    npu_compile_sec = time.perf_counter() - t_nc

    t_cc = time.perf_counter()
    cpu_compiled = core.compile_model(ov_model, "CPU")
    cpu_compile_sec = time.perf_counter() - t_cc

    # Warmup & 30-sample latency comparison
    _ = run_ov_embeddings(npu_compiled, tr_ids[:3], tr_mask[:3])
    _ = run_ov_embeddings(cpu_compiled, tr_ids[:3], tr_mask[:3])

    t0 = time.perf_counter()
    npu_30 = run_ov_embeddings(npu_compiled, tr_ids[:30], tr_mask[:30])
    npu_embed_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

    t0 = time.perf_counter()
    cpu_30 = run_ov_embeddings(cpu_compiled, tr_ids[:30], tr_mask[:30])
    cpu_embed_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

    cos_sim = float(np.mean([
        np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
        for a, b in zip(npu_30, cpu_30)
    ]))

    print(f"NPU embed={npu_embed_ms:.2f}ms | CPU embed={cpu_embed_ms:.2f}ms | cosSim={cos_sim:.6f}", flush=True)

    # Extract full train (400) + test (200) strictly on Intel NPU
    t_ext = time.perf_counter()
    tr_emb = run_ov_embeddings(npu_compiled, tr_ids, tr_mask).astype(np.float64)
    te_emb = run_ov_embeddings(npu_compiled, te_ids, te_mask).astype(np.float64)
    total_npu_extract_sec = time.perf_counter() - t_ext

    # 1-Pass On-the-Go CPU Pure-NumPy Stream
    agg: dict[str, dict[str, list[float]]] = {
        k: {"phase1Acc": [], "postNoiseAcc": [], "uuSwapAcc": [], "totalWriteRate": [], "updateMs": []}
        for k in ("FF_Rumsfeld_deepReadout", "FF_Rumsfeld_adam", "BP_Adam_CPU")
    }

    for seed in SEEDS:
        proj = make_projector_np(tr_emb.shape[1], WIDTH, seed=seed)
        rng = np.random.default_rng(seed + 1000)
        perm = rng.permutation(len(tr_y))
        tr_d = (tr_emb[perm] @ proj.T).astype(np.float64)
        te_d = (te_emb @ proj.T).astype(np.float64)
        tr_yp = tr_y[perm]

        p1_x, p1_y = tr_d[:PHASE_LEN], tr_yp[:PHASE_LEN]
        p2_x, p2_y = tr_d[PHASE_LEN : 2 * PHASE_LEN], tr_yp[PHASE_LEN : 2 * PHASE_LEN].copy()
        nrng = np.random.default_rng(seed + 555)
        mask_n = nrng.random(PHASE_LEN) < 0.25
        for idx in np.where(mask_n)[0]:
            p2_y[idx] = (int(p2_y[idx]) + int(nrng.integers(1, 4))) % NUM_CLASSES
        p3_x, p3_y = tr_d[2 * PHASE_LEN : 3 * PHASE_LEN], (tr_yp[2 * PHASE_LEN : 3 * PHASE_LEN] + 1) % NUM_CLASSES
        te_y_swap = (te_y + 1) % NUM_CLASSES

        models: dict[str, Any] = {
            "FF_Rumsfeld_deepReadout": FfHeadRumsfeldNp(deep_readout=True, seed=seed),
            "FF_Rumsfeld_adam": FfHeadRumsfeldNp(deep_readout=False, seed=seed),
            "BP_Adam_CPU": BpAdamCpuNp(seed=seed),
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

    ff_update_ms = float(np.mean(agg["FF_Rumsfeld_deepReadout"]["updateMs"]))
    summary = {
        "pipeline": "Zero-GPU: Intel AI Boost NPU (OpenVINO) + Pure-NumPy CPU FfHeadRumsfeld",
        "rtx5080UsedByPython": False,
        "torchCudaAvailable": cuda_avail,
        "openVinoVersion": ov.__version__,
        "availableDevices": devices,
        "npuName": npu_name,
        "modelId": MODEL_ID,
        "seqLen": SEQ_LEN,
        "embeddingDim": int(tr_emb.shape[1]),
        "npuVsCpuCosSim": round(cos_sim, 6),
        "timings": {
            "ovConvertSec": round(convert_sec, 2),
            "npuCompileSec": round(npu_compile_sec, 2),
            "cpuCompileSec": round(cpu_compile_sec, 2),
            "npuEmbedMs": round(npu_embed_ms, 3),
            "cpuEmbedMs": round(cpu_embed_ms, 3),
            "totalNpuExtract600Sec": round(total_npu_extract_sec, 2),
            "ffUpdateMs": round(ff_update_ms, 4),
            "bpUpdateMs": round(float(np.mean(agg["BP_Adam_CPU"]["updateMs"])), 4),
            "endToEndNpuFfMs": round(npu_embed_ms + ff_update_ms, 3),
        },
        "metrics": {
            name: {k: round(float(np.mean(v)), 4) for k, v in md.items()}
            for name, md in agg.items()
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
