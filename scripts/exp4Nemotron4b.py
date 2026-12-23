"""Stage 4: NVIDIA Nemotron-3-Nano-4B-BF16 (Mamba-2 + Attention Hybrid) — Stage 1 & Stage 3-C."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

from datasets import load_dataset
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = REPO_ROOT / "cache" / "nemotron3_nano_4b_agnews.pt"
OUT_PATH = REPO_ROOT / "results" / "stage4_nemotron3_nano_4b.json"
VERBALIZERS = [" World", " Sports", " Business", " Tech"]
SEEDS = (42, 101, 202)
TRAIN_PER_CLASS = 100
TEST_PER_CLASS = 50
MAX_LENGTH = 160
EXTRACT_BS = 8
WIDTH = 64
NUM_LAYERS = 2
NUM_CLASSES = 4
TOPK = 32

NEUTRAL_PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "In Python, a list is defined using",
    "The quick brown fox jumps over the",
    "Photosynthesis is the process by which plants",
    "To make a simple cup of coffee, first",
    "The largest planet in our solar system is",
    "Newton's second law states that force equals",
    "Good morning! How can I help you",
    "Once upon a time in a quiet village,",
    "The main advantage of solar energy is",
    "When debugging a segmentation fault in C++,",
]


def l2_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / torch.clamp(torch.linalg.norm(x, dim=-1, keepdim=True), min=eps)


def class_group_goodness(h: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    dim = h.shape[-1]
    groups = h.view(*h.shape[:-1], num_classes, dim // num_classes)
    return torch.mean(groups * groups, dim=-1)


def depth_log_scale(layer_idx_1based: int, total_layers: int) -> float:
    return math.log(layer_idx_1based + 1.0) / math.log(total_layers + 1.0)


def renorm_row(W: torch.Tensor, row_id: int, row_norms_0: torch.Tensor) -> None:
    target_norm = row_norms_0[row_id]
    cur_norm = torch.linalg.norm(W[row_id])
    if float(cur_norm.item()) > 1e-8:
        W[row_id].mul_(target_norm / cur_norm)


def stratified_prompts(ds, per_class: int, num_classes: int = 4, seed: int = 42) -> tuple[list[str], list[int]]:
    rng = torch.Generator().manual_seed(seed)
    buckets: dict[int, list[str]] = {c: [] for c in range(num_classes)}
    perm = torch.randperm(len(ds), generator=rng).tolist()
    for idx in perm:
        row = ds[idx]
        lbl = int(row["label"])
        if len(buckets[lbl]) < per_class:
            txt = str(row["text"])[:240]
            buckets[lbl].append(f"News: {txt}\nCategory (World, Sports, Business, Tech):")
        if all(len(v) >= per_class for v in buckets.values()):
            break
    texts: list[str] = []
    labels: list[int] = []
    for c in range(num_classes):
        for t in buckets[c]:
            texts.append(t)
            labels.append(c)
    order = torch.randperm(len(labels), generator=rng).tolist()
    return [texts[i] for i in order], [labels[i] for i in order]


def get_backbone_module(model):
    if hasattr(model, "backbone"):
        return model.backbone
    if hasattr(model, "model"):
        return model.model
    raise AttributeError(f"Cannot locate backbone module on {type(model).__name__}")


@torch.inference_mode()
def extract_hidden(backbone, tokenizer, prompts: list[str], device: torch.device, batch_size: int = EXTRACT_BS) -> torch.Tensor:
    feats: list[torch.Tensor] = []
    for i in range(0, len(prompts), batch_size):
        enc = tokenizer(
            prompts[i : i + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
        ).to(device)
        out = backbone(**enc)
        h_last = out.last_hidden_state[:, -1, :].to(dtype=torch.float32).cpu()
        feats.append(h_last)
    return torch.cat(feats, dim=0)


# ---- Stage 1 components ----
class FfHeadRumsfeldGpu:
    def __init__(
        self,
        width: int = 64,
        num_layers: int = 2,
        num_classes: int = 4,
        raw_crop_dim: int = 16,
        alpha: float = 2.0,
        margin_target: float = 0.45,
        count_scale: float = 16.0,
        uu_trigger: int = 2,
        uu_damp: float = 0.25,
        uu_decay: float = 0.75,
        kk_floor: float = 0.0,
        use_gate: bool = True,
        use_local_adam: bool = True,
        deep_readout: bool = False,
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        self.width = width
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.alpha = alpha
        self.margin_target = margin_target
        self.count_scale = count_scale
        self.uu_damp = uu_damp
        self.uu_decay = uu_decay
        self.kk_floor = kk_floor
        self.use_gate = use_gate
        self.use_local_adam = use_local_adam
        self.device = torch.device(device)

        g = torch.Generator(device="cpu").manual_seed(seed)
        self.weights: list[torch.Tensor] = []
        self.biases: list[torch.Tensor] = []
        self.raw_indices: list[torch.Tensor | None] = []
        self.readout_weights: list[float] = []
        for l in range(1, num_layers + 1):
            if l == 1:
                compute_dim = width
                self.raw_indices.append(None)
            else:
                compute_dim = width - raw_crop_dim
                idx = torch.randperm(width, generator=g)[:raw_crop_dim].sort().values.to(self.device)
                self.raw_indices.append(idx)
            W = (torch.randn(compute_dim, width, generator=g) / math.sqrt(width)).to(self.device, torch.float32)
            b = torch.zeros(compute_dim, device=self.device, dtype=torch.float32)
            self.weights.append(W)
            self.biases.append(b)
            self.readout_weights.append(depth_log_scale(l, num_layers) if deep_readout else 1.0)

        self.class_counts = [0.0] * num_classes
        self.uu_scores = [0.0] * num_classes
        self._uu_threshold = sum(uu_decay ** k for k in range(max(uu_trigger, 1))) - 1e-6
        self.step_count = 0
        self.write_count = 0
        self._adam_t = 0
        self._mW = [torch.zeros_like(W) for W in self.weights]
        self._vW = [torch.zeros_like(W) for W in self.weights]
        self._mB = [torch.zeros_like(b) for b in self.biases]
        self._vB = [torch.zeros_like(b) for b in self.biases]

    @torch.no_grad()
    def _forward_trace(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        x_raw = x
        h_prev = x
        x_hats, h_comps = [], []
        for W, b, ridx in zip(self.weights, self.biases, self.raw_indices):
            x_hat = l2_norm(h_prev)
            h_comp = F.relu(x_hat @ W.T + b)
            h_full = h_comp if ridx is None else torch.cat([x_raw[..., ridx], h_comp], dim=-1)
            x_hats.append(x_hat)
            h_comps.append(h_comp)
            h_prev = h_full
        return x_hats, h_comps

    def _combined_goodness(self, h_comps: list[torch.Tensor]) -> torch.Tensor:
        g_total = None
        for rw, h in zip(self.readout_weights, h_comps):
            g_l = rw * class_group_goodness(h, self.num_classes)
            g_total = g_l if g_total is None else (g_total + g_l)
        return g_total

    @torch.no_grad()
    def predict_batch(self, x_batch: torch.Tensor) -> torch.Tensor:
        _, h_comps = self._forward_trace(x_batch)
        return torch.argmax(self._combined_goodness(h_comps), dim=-1)

    @torch.no_grad()
    def _compute_gate(self, h_comps: list[torch.Tensor], true_class: int) -> float:
        if not self.use_gate:
            return 1.0
        g = self._combined_goodness(h_comps)
        vals, idx = torch.sort(g, descending=True)
        pred_cls = int(idx[0].item())
        top_g = float(vals[0].item())
        margin = float((vals[0] - vals[1]).item())
        rel_margin = margin / max(top_g, 1e-8) if top_g > 1e-8 else 0.0

        correct = pred_cls == true_class
        confident = rel_margin >= self.margin_target
        experienced = self.class_counts[true_class] >= self.count_scale
        exp_factor = 1.0 / math.sqrt(1.0 + self.class_counts[true_class] / max(self.count_scale, 1e-6))
        margin_deficit = max(0.0, min(1.0, 1.0 - rel_margin))

        if not correct and (confident or experienced):
            self.uu_scores[true_class] = self.uu_scores[true_class] * self.uu_decay + 1.0
            if self.uu_scores[true_class] >= self._uu_threshold:
                self.class_counts[true_class] = 0.0
                self.uu_scores[true_class] = 0.0
                return 1.0
            return self.uu_damp

        self.uu_scores[true_class] *= self.uu_decay
        self.class_counts[true_class] += 1.0

        if correct and confident and experienced:
            return self.kk_floor
        if correct and not experienced:
            return max(0.05, min(0.35, 0.35 * margin_deficit * exp_factor))
        return max(0.35, min(1.0, max(margin_deficit, exp_factor)))

    @torch.no_grad()
    def train_step(self, x: torch.Tensor, true_class: int, lr: float) -> None:
        self.step_count += 1
        x_hats, h_comps = self._forward_trace(x)
        gate = self._compute_gate(h_comps, true_class)
        sigs, neg_indices = [], []
        for h_comp in h_comps:
            g = class_group_goodness(h_comp, self.num_classes)
            g_pos = float(g[true_class].item())
            g_m = g.clone()
            g_m[true_class] = -1e9
            neg_idx = int(torch.argmax(g_m).item())
            g_neg = float(g[neg_idx].item())
            diff = max(-30.0, min(30.0, self.alpha * (g_neg - g_pos)))
            sigs.append(1.0 / (1.0 + math.exp(-diff)))
            neg_indices.append(neg_idx)
        if gate <= 0.0:
            return
        self.write_count += 1
        if self.use_local_adam:
            self._adam_t += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            b1c = 1.0 - b1 ** self._adam_t
            b2c = 1.0 - b2 ** self._adam_t
        for l, (x_hat, h_comp, sig, neg_idx) in enumerate(zip(x_hats, h_comps, sigs, neg_indices)):
            scale = (depth_log_scale(l + 1, self.num_layers) if self.use_gate else 1.0) * gate
            group = h_comp.shape[-1] // self.num_classes
            dW = torch.zeros_like(self.weights[l])
            dB = torch.zeros_like(self.biases[l])
            for cls, sign in ((true_class, 1.0), (neg_idx, -1.0)):
                s, e = cls * group, (cls + 1) * group
                sd = sign * sig * scale
                dW[s:e] += sd * x_hat
                dB[s:e] += sd
            if self.use_local_adam:
                self._mW[l].mul_(b1).add_(dW, alpha=1.0 - b1)
                self._vW[l].mul_(b2).addcmul_(dW, dW, value=1.0 - b2)
                self._mB[l].mul_(b1).add_(dB, alpha=1.0 - b1)
                self._vB[l].mul_(b2).addcmul_(dB, dB, value=1.0 - b2)
                self.weights[l].addcdiv_(self._mW[l] / b1c, (self._vW[l] / b2c).sqrt().add_(eps), value=lr)
                self.biases[l].addcdiv_(self._mB[l] / b1c, (self._vB[l] / b2c).sqrt().add_(eps), value=lr)
            else:
                self.weights[l].add_(dW, alpha=lr)
                self.biases[l].add_(dB, alpha=lr)


class BpAdamHeadGpu(nn.Module):
    def __init__(self, width: int = 64, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_projector(d_model: int, out_dim: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d_model, out_dim, generator=g))
    return q.T.contiguous().to(device=device, dtype=torch.float32)


def preprocess_s1(train_x: torch.Tensor, test_x: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "raw":
        return train_x, test_x
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True).clamp(min=1e-5)
    return ((train_x - mean) / std).clamp(-5.0, 5.0), ((test_x - mean) / std).clamp(-5.0, 5.0)


def run_stage1_suite(train_x_cpu: torch.Tensor, train_y: torch.Tensor, test_x_cpu: torch.Tensor, test_y: torch.Tensor, device: torch.device) -> dict[str, Any]:
    d_model = int(train_x_cpu.shape[1])
    out: dict[str, Any] = {}
    for mode in ("raw", "channel_zscore"):
        tr_p, te_p = preprocess_s1(train_x_cpu, test_x_cpu, mode)
        out[mode] = {}
        for phase_len in (64, 128):
            runs: list[dict[str, dict[str, float]]] = []
            for seed in SEEDS:
                proj = make_projector(d_model, WIDTH, seed=seed, device=device)
                perm = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(seed + 1000))
                tr_d = (tr_p[perm].to(device) @ proj.T).contiguous()
                te_d = (te_p.to(device) @ proj.T).contiguous()
                tr_y_p = train_y[perm]

                p1_x, p1_y = tr_d[:phase_len], tr_y_p[:phase_len].tolist()
                p2_x, p2_y_raw = tr_d[phase_len : 2 * phase_len], tr_y_p[phase_len : 2 * phase_len]
                p3_x, p3_y = tr_d[2 * phase_len : 3 * phase_len], ((tr_y_p[2 * phase_len : 3 * phase_len] + 1) % NUM_CLASSES).tolist()
                ng = torch.Generator(device="cpu").manual_seed(seed + 555)
                corr = torch.rand(phase_len, generator=ng) < 0.25
                p2_y_t = p2_y_raw.clone()
                nc = int(corr.sum().item())
                if nc > 0:
                    p2_y_t[corr] = (p2_y_t[corr] + torch.randint(1, 4, (nc,), generator=ng)) % NUM_CLASSES
                p2_y = p2_y_t.tolist()

                te_y_d = test_y.to(device)
                te_y_sw = ((test_y + 1) % NUM_CLASSES).to(device)

                ff_models = {
                    "FF_S1": (FfHeadRumsfeldGpu(WIDTH, NUM_LAYERS, NUM_CLASSES, use_gate=False, use_local_adam=False, device="cuda", seed=seed), 0.05),
                    "FF_Rumsfeld_adam": (FfHeadRumsfeldGpu(WIDTH, NUM_LAYERS, NUM_CLASSES, use_gate=True, use_local_adam=True, deep_readout=False, device="cuda", seed=seed), 0.01),
                    "FF_Rumsfeld_deepReadout": (FfHeadRumsfeldGpu(WIDTH, NUM_LAYERS, NUM_CLASSES, use_gate=True, use_local_adam=True, deep_readout=True, device="cuda", seed=seed), 0.01),
                }
                row: dict[str, dict[str, float]] = {}
                for name, (m, lr) in ff_models.items():
                    for i in range(phase_len):
                        m.train_step(p1_x[i], p1_y[i], lr=lr)
                    p1_acc = float((m.predict_batch(te_d) == te_y_d).float().mean().item())
                    for i in range(phase_len):
                        m.train_step(p2_x[i], p2_y[i], lr=lr)
                    p2_acc = float((m.predict_batch(te_d) == te_y_d).float().mean().item())
                    for i in range(phase_len):
                        m.train_step(p3_x[i], p3_y[i], lr=lr)
                    uu_acc = float((m.predict_batch(te_d) == te_y_sw).float().mean().item())
                    row[name] = {
                        "phase1Acc": p1_acc,
                        "postNoiseAcc": p2_acc,
                        "uuSwapAcc": uu_acc,
                        "totalWriteRate": m.write_count / float(m.step_count),
                    }

                torch.manual_seed(seed)
                bp = BpAdamHeadGpu(WIDTH, NUM_CLASSES).to(device)
                opt = torch.optim.Adam(bp.parameters(), lr=0.01)

                def bp_step(x: torch.Tensor, y: int) -> None:
                    opt.zero_grad()
                    loss = F.cross_entropy(bp(x.unsqueeze(0)), torch.tensor([y], device=device))
                    loss.backward()
                    opt.step()

                for i in range(phase_len):
                    bp_step(p1_x[i], p1_y[i])
                with torch.no_grad():
                    bp_p1 = float((bp(te_d).argmax(dim=-1) == te_y_d).float().mean().item())
                for i in range(phase_len):
                    bp_step(p2_x[i], p2_y[i])
                with torch.no_grad():
                    bp_p2 = float((bp(te_d).argmax(dim=-1) == te_y_d).float().mean().item())
                for i in range(phase_len):
                    bp_step(p3_x[i], p3_y[i])
                with torch.no_grad():
                    bp_uu = float((bp(te_d).argmax(dim=-1) == te_y_sw).float().mean().item())
                row["BP_Adam"] = {"phase1Acc": bp_p1, "postNoiseAcc": bp_p2, "uuSwapAcc": bp_uu, "totalWriteRate": 1.0}
                runs.append(row)

            agg: dict[str, dict[str, float]] = {}
            for name in runs[0]:
                agg[name] = {
                    metric: round(float(np.mean([r[name][metric] for r in runs])), 4)
                    for metric in ("phase1Acc", "postNoiseAcc", "uuSwapAcc", "totalWriteRate")
                }
            out[mode][f"stream_{phase_len}"] = agg
    return out


# ---- Stage 3-C components ----
class RumsfeldLmGate:
    def __init__(self, num_classes: int = 4, margin_target: float = 2.0, count_scale: float = 15.0, uu_trigger: int = 2, uu_damp: float = 0.25, uu_decay: float = 0.75, kk_floor: float = 0.0) -> None:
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
def train_s3c(
    W: torch.Tensor,
    row_norms_0: torch.Tensor,
    h_train: torch.Tensor,
    h_next: torch.Tensor,
    y_train: torch.Tensor,
    verb_ids: list[int],
    eos_id: int,
    seed: int,
    stop_scale: float,
    use_rumsfeld: bool,
    epochs: int = 5,
    lr_start: float = 0.06,
    lr_end: float = 0.015,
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
            _, top_idx = torch.topk(logits, k=TOPK)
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
            h_hat = l2_norm(h)
            W[target_id].add_(h_hat, alpha=step)
            W[neg_id].add_(h_hat, alpha=-step)
            renorm_row(W, target_id, row_norms_0)
            renorm_row(W, neg_id, row_norms_0)

            hn = h_next[i]
            logits_n = W @ hn
            _, top_idx_n = torch.topk(logits_n, k=TOPK)
            top1_n = int(top_idx_n[0].item())
            neg_n = int(top_idx_n[1].item()) if top1_n == eos_id else top1_n
            t_ln = float(logits_n[eos_id].item())
            n_ln = float(logits_n[neg_n].item())
            diff_n = max(-30.0, min(30.0, alpha * (n_ln - t_ln)))
            sig_n = 1.0 / (1.0 + math.exp(-diff_n))
            step_n = lr * sig_n * gate * stop_scale
            hn_hat = l2_norm(hn)
            W[eos_id].add_(hn_hat, alpha=step_n)
            W[neg_n].add_(hn_hat, alpha=-step_n)
            renorm_row(W, eos_id, row_norms_0)
            renorm_row(W, neg_n, row_norms_0)

    return writes / float(max(steps, 1)), time.perf_counter() - t0


@torch.no_grad()
def eval_s3c(W: torch.Tensor, W0: torch.Tensor, row_norms_0: torch.Tensor, h_test: torch.Tensor, y_test: torch.Tensor, h_neutral: torch.Tensor, verb_ids: list[int], is_frozen: bool = False) -> dict[str, float]:
    n = h_test.shape[0]
    verb_idx = torch.tensor(verb_ids, device=h_test.device, dtype=torch.long)
    correct_top1 = 0
    task_kl = 0.0
    for i in range(0, n, 50):
        hb = h_test[i : i + 50]
        yb = y_test[i : i + 50]
        l1 = hb @ W.T
        correct_top1 += int((l1.argmax(dim=-1) == verb_idx[yb]).sum().item())
        if not is_frozen:
            lp0 = F.log_softmax(hb @ W0.T, dim=-1)
            lp1 = F.log_softmax(l1, dim=-1)
            task_kl += float((lp0.exp() * (lp0 - lp1)).sum(dim=-1).sum().item())
    neutral_kl = 0.0
    if not is_frozen:
        lp0 = F.log_softmax(h_neutral @ W0.T, dim=-1)
        lp1 = F.log_softmax(h_neutral @ W.T, dim=-1)
        neutral_kl = float((lp0.exp() * (lp0 - lp1)).sum(dim=-1).mean().item())
    ratios = [float((torch.linalg.norm(W[v]) / torch.clamp(row_norms_0[v], min=1e-8)).item()) for v in verb_ids]
    return {
        "accFullVocabTop1": correct_top1 / float(n),
        "taskKlDiv": task_kl / float(n),
        "neutralKlDiv": neutral_kl,
        "maxVerbNormRatio": max(ratios),
    }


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


@torch.inference_mode()
def live_gen(model, tokenizer, w_bf16: torch.Tensor | None, prompts: list[str], device: torch.device, eos_id: int, max_new_tokens: int) -> tuple[list[dict[str, Any]], int, int]:
    samples: list[dict[str, Any]] = []
    rep_c = 0
    eos_c = 0
    for p in prompts:
        enc = tokenizer(p, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(device)
        handle = None
        if w_bf16 is not None:
            def hook(_mod, inp, _out):
                return inp[0] @ w_bf16.T
            handle = model.lm_head.register_forward_hook(hook)
        try:
            gen_ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=eos_id, pad_token_id=eos_id)
        finally:
            if handle is not None:
                handle.remove()
        new_ids = gen_ids[0, enc["input_ids"].shape[1] :].tolist()
        stopped = eos_id in new_ids
        if stopped:
            eos_c += 1
        if has_degenerate_repeat(new_ids, 3):
            rep_c += 1
        samples.append({"gen": tokenizer.decode(new_ids, skip_special_tokens=True), "numNewTokens": len(new_ids), "stoppedWithEos": stopped})
    return samples, rep_c, eos_c


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    print(f"Loading tokenizer & model: {MODEL_ID}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    eos_id = int(tokenizer.eos_token_id)

    verb_ids: list[int] = []
    for v in VERBALIZERS:
        ids = tokenizer.encode(v, add_special_tokens=False)
        if len(ids) != 1:
            ids_strip = tokenizer.encode(v.strip(), add_special_tokens=False)
            assert len(ids_strip) == 1, f"Non-single-token verbalizer {v!r}: {ids} / {ids_strip}"
            verb_ids.append(ids_strip[0])
        else:
            verb_ids.append(ids[0])
    print(f"Verbalizers: {dict(zip(VERBALIZERS, verb_ids))} | EOS={eos_id}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, trust_remote_code=False)
    model.to(device)
    model.eval()
    backbone = get_backbone_module(model)

    # 1-prompt smoke verification (pure PyTorch fallback check + lm_head alignment)
    smoke_enc = tokenizer("Hello world", return_tensors="pt").to(device)
    with torch.inference_mode():
        h_smoke = backbone(**smoke_enc).last_hidden_state[:, -1, :]
        l_from_h = h_smoke @ model.lm_head.weight.T
        l_direct = model(**smoke_enc).logits[:, -1, :]
        max_diff = float((l_from_h.float() - l_direct.float()).abs().max().item())
    print(f"Smoke OK | backbone={type(backbone).__name__} | d_model={h_smoke.shape[-1]} | lm_head_align_diff={max_diff:.5f}", flush=True)

    if CACHE_PATH.exists():
        print(f"Loading cache {CACHE_PATH}...", flush=True)
        cache = torch.load(CACHE_PATH, weights_only=False)
        meta = cache["meta"]
        train_h_cpu, train_y_cpu = cache["train_h"], cache["train_y"]
        test_h_cpu, test_y_cpu = cache["test_h"], cache["test_y"]
        h_next_cpu, h_neutral_cpu = cache["train_h_next"], cache["neutral_h"]
        test_prompts, test_labels_list = cache["test_prompts"], cache["test_labels_list"]
    else:
        print("Extracting Nemotron-3-Nano-4B hidden states on fancyzhx/ag_news...", flush=True)
        t_ext = time.perf_counter()
        ds = load_dataset("fancyzhx/ag_news")
        train_prompts, train_labels_list = stratified_prompts(ds["train"], TRAIN_PER_CLASS, seed=42)
        test_prompts, test_labels_list = stratified_prompts(ds["test"], TEST_PER_CLASS, seed=9042)
        next_prompts = [f"{p}{VERBALIZERS[lbl]}" for p, lbl in zip(train_prompts, train_labels_list)]

        train_h_cpu = extract_hidden(backbone, tokenizer, train_prompts, device)
        test_h_cpu = extract_hidden(backbone, tokenizer, test_prompts, device)
        h_next_cpu = extract_hidden(backbone, tokenizer, next_prompts, device)
        h_neutral_cpu = extract_hidden(backbone, tokenizer, NEUTRAL_PROMPTS, device)
        train_y_cpu = torch.tensor(train_labels_list, dtype=torch.long)
        test_y_cpu = torch.tensor(test_labels_list, dtype=torch.long)

        ch_abs = train_h_cpu.abs().mean(dim=0)
        mx = float(ch_abs.max().item())
        md = float(ch_abs.median().item())
        t3v, t3i = torch.topk(ch_abs, k=3)
        meta = {
            "modelId": MODEL_ID,
            "backboneType": type(backbone).__name__,
            "d_model": int(train_h_cpu.shape[1]),
            "vocabSize": int(model.lm_head.weight.shape[0]),
            "eosId": eos_id,
            "verbalizers": dict(zip(VERBALIZERS, verb_ids)),
            "maxChannelAbsMean": round(mx, 4),
            "medianChannelAbsMean": round(md, 4),
            "outlierRatio": round(mx / max(md, 1e-8), 2),
            "top3OutlierChannels": [{"channel": int(i.item()), "absMean": round(float(v.item()), 4)} for v, i in zip(t3v, t3i)],
            "extractSec": round(time.perf_counter() - t_ext, 2),
            "lmHeadAlignDiff": round(max_diff, 5),
        }
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "train_h": train_h_cpu,
                "train_y": train_y_cpu,
                "test_h": test_h_cpu,
                "test_y": test_y_cpu,
                "train_h_next": h_next_cpu,
                "neutral_h": h_neutral_cpu,
                "test_prompts": test_prompts,
                "test_labels_list": test_labels_list,
                "meta": meta,
            },
            CACHE_PATH,
        )
        print(f"Cached in {meta['extractSec']}s | outlierRatio={meta['outlierRatio']}x", flush=True)

    # Save lm_head W0 and offload backbone to CPU to guarantee plenty of headroom for float32 W0+W
    W0 = model.lm_head.weight.detach().to(device=device, dtype=torch.float32).contiguous()
    model.to("cpu")
    torch.cuda.empty_cache()

    print("Running Stage 1 (FF Head vs BP_Adam)...", flush=True)
    stage1_res = run_stage1_suite(train_h_cpu, train_y_cpu, test_h_cpu, test_y_cpu, device)

    print("Running Stage 3-C (Top-K LM Head + Row-Norm + EOS)...", flush=True)
    h_train = train_h_cpu.to(device=device, dtype=torch.float32)
    y_train = train_y_cpu.to(device=device, dtype=torch.long)
    h_test = test_h_cpu.to(device=device, dtype=torch.float32)
    y_test = test_y_cpu.to(device=device, dtype=torch.long)
    h_next = h_next_cpu.to(device=device, dtype=torch.float32)
    h_neutral = h_neutral_cpu.to(device=device, dtype=torch.float32)

    row_norms_0 = W0.norm(dim=1).contiguous()
    W = W0.clone()
    frozen_m = eval_s3c(W0, W0, row_norms_0, h_test, y_test, h_neutral, verb_ids, is_frozen=True)
    frozen_m["writeRate"] = 0.0
    frozen_m["elapsedSec"] = 0.0

    configs = {
        "S3C_EOS_SymBa": dict(stop_scale=0.35, use_rumsfeld=False),
        "S3C_EOS_Rumsfeld": dict(stop_scale=0.35, use_rumsfeld=True),
        "S3C_EOS_Light_Rumsfeld": dict(stop_scale=0.15, use_rumsfeld=True),
    }
    buckets: dict[str, list[dict[str, float]]] = {k: [] for k in configs}
    best_w_cpu: dict[str, torch.Tensor] = {}
    best_acc: dict[str, float] = {k: -1.0 for k in configs}

    for seed in SEEDS:
        parts = [f"seed={seed}"]
        for name, cfg in configs.items():
            W.copy_(W0)
            wr, el = train_s3c(W, row_norms_0, h_train, h_next, y_train, verb_ids, eos_id, seed=seed, **cfg)
            m = eval_s3c(W, W0, row_norms_0, h_test, y_test, h_neutral, verb_ids)
            m["writeRate"] = wr
            m["elapsedSec"] = el
            buckets[name].append(m)
            if m["accFullVocabTop1"] > best_acc[name]:
                best_acc[name] = m["accFullVocabTop1"]
                best_w_cpu[name] = W.to(dtype=torch.bfloat16).cpu()
            parts.append(f"{name}={m['accFullVocabTop1']:.3f}(nKL={m['neutralKlDiv']:.4f})")
        print(" | ".join(parts), flush=True)

    del W, W0, h_train, h_test, h_next, h_neutral
    torch.cuda.empty_cache()

    # Bring model back to GPU for live generation check
    model.to(device)
    picked_idx: list[int] = []
    cpc = {c: 0 for c in range(4)}
    for idx, lbl in enumerate(test_labels_list):
        if cpc[lbl] < 2:
            cpc[lbl] += 1
            picked_idx.append(idx)
        if len(picked_idx) == 8:
            break
    gen_prompts = [test_prompts[i] for i in picked_idx]
    gen_labels = [VERBALIZERS[test_labels_list[i]].strip() for i in picked_idx]

    live_checks: dict[str, Any] = {}
    fs, frep, feos = live_gen(model, tokenizer, None, gen_prompts, device, eos_id, 8)
    for row, lbl in zip(fs, gen_labels):
        row["true"] = lbl
    live_checks["ZeroShot_Frozen"] = {"degenerateRepeatCount": frep, "stoppedWithEosCount": feos, "samples": fs}

    w_rum = best_w_cpu["S3C_EOS_Rumsfeld"].to(device=device, dtype=torch.bfloat16)
    rs, rrep, reos = live_gen(model, tokenizer, w_rum, gen_prompts, device, eos_id, 8)
    for row, lbl in zip(rs, gen_labels):
        row["true"] = lbl
    live_checks["S3C_EOS_Rumsfeld"] = {"degenerateRepeatCount": rrep, "stoppedWithEosCount": reos, "samples": rs}

    n_prompts = NEUTRAL_PROMPTS[:3]
    nfs, _, _ = live_gen(model, tokenizer, None, n_prompts, device, eos_id, 10)
    nrs, _, _ = live_gen(model, tokenizer, w_rum, n_prompts, device, eos_id, 10)
    neutral_gen = {
        "prompts": n_prompts,
        "ZeroShot_Frozen": [x["gen"] for x in nfs],
        "S3C_EOS_Rumsfeld": [x["gen"] for x in nrs],
    }

    s3c_metrics: dict[str, Any] = {"ZeroShot_Frozen": frozen_m}
    for name, runs in buckets.items():
        agg = {
            k: round(float(np.mean([r[k] for r in runs])), 4)
            for k in ("accFullVocabTop1", "taskKlDiv", "neutralKlDiv", "maxVerbNormRatio", "writeRate", "elapsedSec")
        }
        agg["accFullVocabTop1Std"] = round(float(np.std([r["accFullVocabTop1"] for r in runs])), 4)
        s3c_metrics[name] = agg

    results = {
        "meta": meta,
        "seeds": list(SEEDS),
        "stage1": stage1_res,
        "stage3c": s3c_metrics,
        "liveGenerationCheck": live_checks,
        "neutralGenerationCheck": neutral_gen,
        "peakVramMb": round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
