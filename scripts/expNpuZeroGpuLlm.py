"""Zero-GPU Actual Causal LLM on Intel AI Boost NPU (OpenVINO) + Pure-NumPy CPU FfHeadRumsfeld.

Tries Qwen/Qwen2.5-1.5B first (with 300s compile/run timeout via isolated subprocess
so compiler failures or host RAM spikes cannot kill the fallback), then automatically
falls back to Qwen/Qwen2.5-0.5B if 1.5B fails or silently falls back to CPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

# Enforce strict zero-CUDA execution before importing torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

PRIMARY_MODEL = "Qwen/Qwen2.5-1.5B"
FALLBACK_MODEL = "Qwen/Qwen2.5-0.5B"
BASE_DIR = Path(__file__).resolve().parent.parent
OV_CACHE_ROOT = BASE_DIR / "ovCache"
OUT_PATH = BASE_DIR / "results" / "npu_zerogpu_llm_agnews.json"
WORKER_TIMEOUT_SEC = 480

SEQ_LEN = 64
TRAIN_PER_CLASS_FULL = 100
TEST_PER_CLASS_FULL = 50
TRAIN_PER_CLASS_CAP = 50
TEST_PER_CLASS_CAP = 25
TIMED_RUNS = 20
WIDTH = 64
NUM_LAYERS = 2
NUM_CLASSES = 4
RAW_CROP_DIM = 16
SEEDS = (42, 101, 202)


def model_slug(model_id: str) -> str:
    return model_id.lower().replace("/", "_").replace(".", "p").replace("-", "_")


def query_npu_props(core: Any) -> dict[str, Any]:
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


# ---- Pure-NumPy CPU FF Head (matches expNpuZeroGpu.py / ffAnalogNpu.core.ffRumsfeld) ----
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


def stratified_take(ds: Any, per_class: int, num_classes: int = 4, seed: int = 42) -> tuple[list[str], np.ndarray]:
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


def tokenize_fixed(tokenizer: Any, texts: list[str], seq_len: int = SEQ_LEN) -> tuple[np.ndarray, np.ndarray]:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="np",
    )
    return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)


def run_ov_last_hidden(compiled: Any, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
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


def eval_stage1_stream(
    tr_emb: np.ndarray,
    tr_y: np.ndarray,
    te_emb: np.ndarray,
    te_y: np.ndarray,
    feature_mode: str,
    phase_len: int,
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

        p1_x, p1_y = tr_d[:phase_len], tr_yp[:phase_len]
        p2_x, p2_y = tr_d[phase_len : 2 * phase_len], tr_yp[phase_len : 2 * phase_len].copy()
        nrng = np.random.default_rng(seed + 555)
        mask_n = nrng.random(phase_len) < 0.25
        for idx in np.where(mask_n)[0]:
            p2_y[idx] = (int(p2_y[idx]) + int(nrng.integers(1, 4))) % NUM_CLASSES
        p3_x, p3_y = tr_d[2 * phase_len : 3 * phase_len], (tr_yp[2 * phase_len : 3 * phase_len] + 1) % NUM_CLASSES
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
            el_ms = (time.perf_counter() - t0) * 1000.0 / float(3 * phase_len)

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


def run_worker(model_id: str, worker_out: Path) -> int:
    global np
    import numpy as np
    import openvino as ov
    import torch
    import torch.nn as nn
    from datasets import load_dataset
    from transformers import AutoModel, AutoTokenizer

    class LastHiddenWrapper(nn.Module):
        def __init__(self, backbone: nn.Module) -> None:
            super().__init__()
            self.backbone = backbone

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            return out.last_hidden_state.to(torch.float32)

    cuda_avail = torch.cuda.is_available()
    cuda_before = int(torch.cuda.memory_allocated()) if cuda_avail else 0
    assert cuda_before == 0, f"CUDA memory allocated before start: {cuda_before}"

    core = ov.Core()
    devices = list(core.available_devices)
    assert "NPU" in devices, f"NPU not found in {devices}"
    npu_props_before = query_npu_props(core)

    slug = model_slug(model_id)
    model_dir = OV_CACHE_ROOT / f"{slug}_seq{SEQ_LEN}_f16"
    ir_xml = model_dir / "model.xml"
    ir_bin = model_dir / "model.bin"
    cache_dir = model_dir / "npu_cache_f16ic_no"
    model_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    convert_sec = 0.0
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if not (ir_xml.exists() and ir_bin.exists()):
        print(f"[worker:{model_id}] Exporting FP16 OpenVINO IR (CPU only, eager attn, f32->f16)...", flush=True)
        t_conv = time.perf_counter()
        backbone = AutoModel.from_pretrained(
            model_id,
            attn_implementation="eager",
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        backbone.config.use_cache = False
        backbone.eval()
        wrapper = LastHiddenWrapper(backbone)
        dummy_ids = torch.ones((1, SEQ_LEN), dtype=torch.int64)
        dummy_mask = torch.ones((1, SEQ_LEN), dtype=torch.int64)
        with torch.no_grad():
            ov_model = ov.convert_model(wrapper, example_input=(dummy_ids, dummy_mask))
        ov_model.reshape({0: [1, SEQ_LEN], 1: [1, SEQ_LEN]})
        ov.save_model(ov_model, str(ir_xml), compress_to_fp16=True)
        convert_sec = time.perf_counter() - t_conv
        del wrapper, backbone, ov_model, dummy_ids, dummy_mask
        gc.collect()
        print(f"[worker:{model_id}] Saved FP16 IR in {convert_sec:.2f}s ({ir_bin.stat().st_size / 1e6:.1f} MB)", flush=True)
    else:
        print(f"[worker:{model_id}] Reusing cached FP16 IR ({ir_bin.stat().st_size / 1e6:.1f} MB)", flush=True)

    ir_size_mb = round(ir_bin.stat().st_size / 1e6, 2)

    print(f"[worker:{model_id}] Compiling on Intel AI Boost NPU with NPU_USE_NPUW=YES, NPUW_F16IC=NO...", flush=True)
    t_nc = time.perf_counter()
    npu_cfg = {"NPU_USE_NPUW": "YES", "NPUW_F16IC": "NO", "CACHE_DIR": str(cache_dir)}
    npu_compiled = core.compile_model(str(ir_xml), "NPU", npu_cfg)
    npu_compile_sec = time.perf_counter() - t_nc

    exec_devices = ""
    try:
        sup_c = set(npu_compiled.get_property("SUPPORTED_PROPERTIES"))
        if "EXECUTION_DEVICES" in sup_c:
            val = npu_compiled.get_property("EXECUTION_DEVICES")
            exec_devices = ",".join(val) if isinstance(val, (list, tuple)) else str(val)
    except Exception as exc:
        exec_devices = f"unavailable:{exc}"

    npu_props_after_compile = query_npu_props(core)
    print(f"[worker:{model_id}] NPU compiled in {npu_compile_sec:.2f}s | EXEC_DEVICES={exec_devices} | ALLOC_MEM={npu_props_after_compile.get('NPU_DEVICE_ALLOC_MEM_SIZE')}", flush=True)

    print(f"[worker:{model_id}] Loading dataset fancyzhx/ag_news...", flush=True)
    ds = load_dataset("fancyzhx/ag_news")
    tr_texts, tr_y = stratified_take(ds["train"], TRAIN_PER_CLASS_FULL, seed=42)
    te_texts, te_y = stratified_take(ds["test"], TEST_PER_CLASS_FULL, seed=9042)
    tr_ids, tr_mask = tokenize_fixed(tokenizer, tr_texts, SEQ_LEN)
    te_ids, te_mask = tokenize_fixed(tokenizer, te_texts, SEQ_LEN)

    # Warmup on NPU & measure post-warmup allocated memory
    _ = run_ov_last_hidden(npu_compiled, tr_ids[:2], tr_mask[:2])
    npu_props_after_infer = query_npu_props(core)
    alloc_mem = int(npu_props_after_infer.get("NPU_DEVICE_ALLOC_MEM_SIZE", 0))
    ran_on_npu = ("NPU" in exec_devices.upper()) or (alloc_mem > 0)
    print(f"[worker:{model_id}] Post-warmup ALLOC_MEM={alloc_mem} | ranOnNpu={ran_on_npu}", flush=True)

    if not ran_on_npu:
        res = {
            "status": "cpu_fallback",
            "modelId": model_id,
            "execDevices": exec_devices,
            "npuAllocBytesAfterInfer": alloc_mem,
            "npuCompileSec": round(npu_compile_sec, 2),
            "irSizeMb": ir_size_mb,
        }
        worker_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 2

    # Timed NPU prefill
    t0 = time.perf_counter()
    npu_timed = run_ov_last_hidden(npu_compiled, tr_ids[:TIMED_RUNS], tr_mask[:TIMED_RUNS])
    npu_prefill_ms = (time.perf_counter() - t0) * 1000.0 / float(TIMED_RUNS)

    # OpenVINO CPU baseline from same FP16 IR
    t_cc = time.perf_counter()
    cpu_compiled = core.compile_model(str(ir_xml), "CPU")
    cpu_compile_sec = time.perf_counter() - t_cc
    _ = run_ov_last_hidden(cpu_compiled, tr_ids[:2], tr_mask[:2])
    t0 = time.perf_counter()
    cpu_timed = run_ov_last_hidden(cpu_compiled, tr_ids[:TIMED_RUNS], tr_mask[:TIMED_RUNS])
    cpu_prefill_ms = (time.perf_counter() - t0) * 1000.0 / float(TIMED_RUNS)

    cos_sim = float(np.mean([
        np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
        for a, b in zip(npu_timed, cpu_timed)
    ]))
    max_abs_diff = float(np.max(np.abs(npu_timed - cpu_timed)))
    abs_vals = np.abs(npu_timed)
    outlier_ratio = float(np.max(abs_vals) / max(float(np.median(abs_vals)), 1e-8))
    del cpu_compiled
    gc.collect()

    print(
        f"[worker:{model_id}] NPU={npu_prefill_ms:.2f}ms | CPU={cpu_prefill_ms:.2f}ms | "
        f"cosSim={cos_sim:.6f} | maxAbsDiff={max_abs_diff:.4f} | outlierRatio={outlier_ratio:.2f}x",
        flush=True,
    )

    # Adaptive sample cap if NPU prefill > 300ms/sample
    if npu_prefill_ms > 300.0:
        tr_texts_u, tr_y = stratified_take(ds["train"], TRAIN_PER_CLASS_CAP, seed=42)
        te_texts_u, te_y = stratified_take(ds["test"], TEST_PER_CLASS_CAP, seed=9042)
        tr_ids, tr_mask = tokenize_fixed(tokenizer, tr_texts_u, SEQ_LEN)
        te_ids, te_mask = tokenize_fixed(tokenizer, te_texts_u, SEQ_LEN)
        phase_len = 64
    else:
        phase_len = 128

    print(f"[worker:{model_id}] Extracting train={len(tr_ids)} + test={len(te_ids)} strictly on NPU...", flush=True)
    t_ext = time.perf_counter()
    tr_emb = run_ov_last_hidden(npu_compiled, tr_ids, tr_mask).astype(np.float64)
    te_emb = run_ov_last_hidden(npu_compiled, te_ids, te_mask).astype(np.float64)
    extract_sec = time.perf_counter() - t_ext

    # Measure full-extraction outlier ratio as well
    all_abs = np.abs(tr_emb)
    dataset_outlier_ratio = float(np.max(all_abs) / max(float(np.median(all_abs)), 1e-8))

    print(f"[worker:{model_id}] Running Pure-NumPy CPU Stage 1 (raw & channel_zscore, phaseLen={phase_len})...", flush=True)
    metrics_raw = eval_stage1_stream(tr_emb, tr_y, te_emb, te_y, "raw", phase_len)
    metrics_zscore = eval_stage1_stream(tr_emb, tr_y, te_emb, te_y, "channel_zscore", phase_len)

    ff_update_ms = float(metrics_zscore["FF_Rumsfeld_deepReadout"]["updateMs"])
    bp_update_ms = float(metrics_zscore["BP_Adam"]["updateMs"])
    cuda_after = int(torch.cuda.memory_allocated()) if cuda_avail else 0

    res = {
        "status": "ok",
        "pipeline": "Zero-GPU: Intel AI Boost NPU (OpenVINO NPUW) + Pure-NumPy CPU FfHeadRumsfeld",
        "modelId": model_id,
        "seqLen": SEQ_LEN,
        "hiddenDim": int(tr_emb.shape[1]),
        "irSizeMb": ir_size_mb,
        "trainSamples": int(len(tr_ids)),
        "testSamples": int(len(te_ids)),
        "phaseLen": phase_len,
        "openVinoVersion": ov.__version__,
        "availableDevices": devices,
        "execDevices": exec_devices,
        "ranOnNpu": ran_on_npu,
        "npuPropsBefore": npu_props_before,
        "npuPropsAfterCompile": npu_props_after_compile,
        "npuPropsAfterInfer": npu_props_after_infer,
        "dgpuAllocBytesBefore": cuda_before,
        "dgpuAllocBytesAfter": cuda_after,
        "torchCudaAvailable": cuda_avail,
        "npuVsCpuCosSim": round(cos_sim, 6),
        "npuVsCpuMaxAbsDiff": round(max_abs_diff, 6),
        "outlierRatio": round(dataset_outlier_ratio, 2),
        "timedOutlierRatio": round(outlier_ratio, 2),
        "timings": {
            "ovConvertSec": round(convert_sec, 2),
            "npuCompileSec": round(npu_compile_sec, 2),
            "cpuCompileSec": round(cpu_compile_sec, 2),
            "npuPrefillMs": round(npu_prefill_ms, 3),
            "cpuPrefillMs": round(cpu_prefill_ms, 3),
            "totalNpuExtractSec": round(extract_sec, 2),
            "ffUpdateMs": round(ff_update_ms, 4),
            "bpUpdateMs": round(bp_update_ms, 4),
            "e2eMs": round(npu_prefill_ms + ff_update_ms, 3),
        },
        "stage1Raw": metrics_raw,
        "stage1ChannelZscore": metrics_zscore,
    }
    worker_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default="", help="Run single model in worker mode")
    parser.add_argument("--worker-out", type=str, default="", help="Worker output JSON path")
    args = parser.parse_args()

    if args.worker:
        sys.exit(run_worker(args.worker, Path(args.worker_out)))

    attempts: list[dict[str, Any]] = []
    final_result: dict[str, Any] | None = None
    OV_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    for model_id in (PRIMARY_MODEL, FALLBACK_MODEL):
        worker_out = OV_CACHE_ROOT / f"worker_{model_slug(model_id)}.json"
        if worker_out.exists():
            worker_out.unlink()
        print(f"=== Attempting {model_id} (timeout={WORKER_TIMEOUT_SEC}s) ===", flush=True)
        cmd = [sys.executable, __file__, "--worker", model_id, "--worker-out", str(worker_out)]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, timeout=WORKER_TIMEOUT_SEC, capture_output=True, text=True)
            elapsed = round(time.perf_counter() - t0, 2)
            print(proc.stdout, flush=True)
            if proc.stderr:
                print("[stderr]", proc.stderr[-1500:], flush=True)
            if proc.returncode == 0 and worker_out.exists():
                data = json.loads(worker_out.read_text(encoding="utf-8"))
                attempts.append({"modelId": model_id, "status": "ok", "elapsedSec": elapsed})
                final_result = data
                break
            err_info: dict[str, Any] = {
                "modelId": model_id,
                "status": f"failed_rc_{proc.returncode}",
                "elapsedSec": elapsed,
                "stderrTail": proc.stderr[-2000:] if proc.stderr else "",
                "stdoutTail": proc.stdout[-1000:] if proc.stdout else "",
            }
            if worker_out.exists():
                err_info["workerPayload"] = json.loads(worker_out.read_text(encoding="utf-8"))
            attempts.append(err_info)
        except subprocess.TimeoutExpired as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            attempts.append({
                "modelId": model_id,
                "status": "timeout",
                "elapsedSec": elapsed,
                "timeoutSec": WORKER_TIMEOUT_SEC,
                "stderrTail": (exc.stderr or "")[-1500:] if isinstance(exc.stderr, str) else "",
                "stdoutTail": (exc.stdout or "")[-1000:] if isinstance(exc.stdout, str) else "",
            })
            print(f"TIMEOUT after {elapsed}s on {model_id}", flush=True)

    if final_result is None:
        payload = {"status": "all_failed", "attempts": attempts}
        OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
        sys.exit(1)

    final_result["attempts"] = attempts
    OUT_PATH.write_text(json.dumps(final_result, indent=2), encoding="utf-8")
    print("=== FINAL RESULT ===", flush=True)
    print(json.dumps(final_result, indent=2), flush=True)


if __name__ == "__main__":
    main()
