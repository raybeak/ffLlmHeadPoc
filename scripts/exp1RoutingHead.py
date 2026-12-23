"""Stage 1 Benchmark on real Qwen2.5-1.5B ag_news hidden states (RTX 5080)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = REPO_ROOT / "cache" / "qwen25_1.5b_agnews.pt"
OUT_PATH = REPO_ROOT / "results" / "stage1_qwen25_1.5b_agnews.json"
SEEDS = (42, 101, 202)
WIDTH = 64
NUM_LAYERS = 2
NUM_CLASSES = 4


def l2_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / torch.clamp(torch.linalg.norm(x, dim=-1, keepdim=True), min=eps)


def class_group_goodness(h: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    dim = h.shape[-1]
    groups = h.view(*h.shape[:-1], num_classes, dim // num_classes)
    return torch.mean(groups * groups, dim=-1)


def depth_log_scale(layer_idx_1based: int, total_layers: int) -> float:
    return math.log(layer_idx_1based + 1.0) / math.log(total_layers + 1.0)


class FfHeadRumsfeldGpu:
    """GPU FF classification head supporting S1 baseline, Rumsfeld gate, local Adam, and deep readout."""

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
        self.raw_crop_dim = raw_crop_dim
        self.alpha = alpha
        self.margin_target = margin_target
        self.count_scale = count_scale
        self.uu_trigger = uu_trigger
        self.uu_damp = uu_damp
        self.uu_decay = uu_decay
        self.kk_floor = kk_floor
        self.use_gate = use_gate
        self.use_local_adam = use_local_adam
        self.deep_readout = deep_readout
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
        x_hats: list[torch.Tensor] = []
        h_comps: list[torch.Tensor] = []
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
    def train_step(self, x: torch.Tensor, true_class: int, lr: float) -> float:
        self.step_count += 1
        x_hats, h_comps = self._forward_trace(x)
        gate = self._compute_gate(h_comps, true_class)

        losses: list[float] = []
        sigs: list[float] = []
        neg_indices: list[int] = []
        for h_comp in h_comps:
            g = class_group_goodness(h_comp, self.num_classes)
            g_pos = float(g[true_class].item())
            g_masked = g.clone()
            g_masked[true_class] = -1e9
            neg_idx = int(torch.argmax(g_masked).item())
            g_neg = float(g[neg_idx].item())
            diff = max(-30.0, min(30.0, self.alpha * (g_neg - g_pos)))
            sigs.append(1.0 / (1.0 + math.exp(-diff)))
            neg_indices.append(neg_idx)
            losses.append(math.log1p(math.exp(diff)))

        if gate <= 0.0:
            return float(sum(losses) / len(losses))

        self.write_count += 1
        if self.use_local_adam:
            self._adam_t += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            b1_corr = 1.0 - b1 ** self._adam_t
            b2_corr = 1.0 - b2 ** self._adam_t

        for l, (x_hat, h_comp, sig, neg_idx) in enumerate(zip(x_hats, h_comps, sigs, neg_indices)):
            scale = (depth_log_scale(l + 1, self.num_layers) if self.use_gate else 1.0) * gate
            group = h_comp.shape[-1] // self.num_classes
            dW = torch.zeros_like(self.weights[l])
            dB = torch.zeros_like(self.biases[l])
            for cls, sign in ((true_class, 1.0), (neg_idx, -1.0)):
                s, e = cls * group, (cls + 1) * group
                step_dir = sign * sig * scale
                dW[s:e] += step_dir * x_hat
                dB[s:e] += step_dir
            if self.use_local_adam:
                self._mW[l].mul_(b1).add_(dW, alpha=1.0 - b1)
                self._vW[l].mul_(b2).addcmul_(dW, dW, value=1.0 - b2)
                self._mB[l].mul_(b1).add_(dB, alpha=1.0 - b1)
                self._vB[l].mul_(b2).addcmul_(dB, dB, value=1.0 - b2)
                self.weights[l].addcdiv_(
                    self._mW[l] / b1_corr, (self._vW[l] / b2_corr).sqrt().add_(eps), value=lr
                )
                self.biases[l].addcdiv_(
                    self._mB[l] / b1_corr, (self._vB[l] / b2_corr).sqrt().add_(eps), value=lr
                )
            else:
                self.weights[l].add_(dW, alpha=lr)
                self.biases[l].add_(dB, alpha=lr)
        return float(sum(losses) / len(losses))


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


def preprocess(train_x: torch.Tensor, test_x: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "raw":
        return train_x, test_x
    if mode == "channel_zscore":
        mean = train_x.mean(dim=0, keepdim=True)
        std = train_x.std(dim=0, keepdim=True).clamp(min=1e-5)
        tr = ((train_x - mean) / std).clamp(-5.0, 5.0)
        te = ((test_x - mean) / std).clamp(-5.0, 5.0)
        return tr, te
    raise ValueError(f"Unknown preprocess mode: {mode}")


def run_single_stream(
    tr_d: torch.Tensor,
    tr_y: torch.Tensor,
    te_d: torch.Tensor,
    te_y: torch.Tensor,
    phase_len: int,
    seed: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    # Partition distinct chunks for the 3 online phases (total <= 768 <= 1000).
    p1_x, p1_y = tr_d[:phase_len], tr_y[:phase_len]
    p2_x, p2_y_raw = tr_d[phase_len : 2 * phase_len], tr_y[phase_len : 2 * phase_len]
    p3_x, p3_y_raw = tr_d[2 * phase_len : 3 * phase_len], tr_y[2 * phase_len : 3 * phase_len]

    ng = torch.Generator(device="cpu").manual_seed(seed + 555)
    corrupt = torch.rand(phase_len, generator=ng) < 0.25
    p2_y = p2_y_raw.clone()
    n_corr = int(corrupt.sum().item())
    if n_corr > 0:
        p2_y[corrupt] = (p2_y[corrupt] + torch.randint(1, 4, (n_corr,), generator=ng)) % NUM_CLASSES

    p3_y = (p3_y_raw + 1) % NUM_CLASSES
    te_y_swap = (te_y + 1) % NUM_CLASSES

    p1_y_list = p1_y.tolist()
    p2_y_list = p2_y.tolist()
    p3_y_list = p3_y.tolist()
    te_y_d = te_y.to(device)
    te_y_swap_d = te_y_swap.to(device)

    ff_models: dict[str, tuple[FfHeadRumsfeldGpu, float]] = {
        "FF_S1": (
            FfHeadRumsfeldGpu(WIDTH, NUM_LAYERS, NUM_CLASSES, use_gate=False, use_local_adam=False, device="cuda", seed=seed),
            0.05,
        ),
        "FF_Rumsfeld_adam": (
            FfHeadRumsfeldGpu(
                WIDTH, NUM_LAYERS, NUM_CLASSES, use_gate=True, use_local_adam=True, deep_readout=False, device="cuda", seed=seed
            ),
            0.01,
        ),
        "FF_Rumsfeld_deepReadout": (
            FfHeadRumsfeldGpu(
                WIDTH, NUM_LAYERS, NUM_CLASSES, use_gate=True, use_local_adam=True, deep_readout=True, device="cuda", seed=seed
            ),
            0.01,
        ),
    }

    out: dict[str, dict[str, float]] = {}

    for name, (m, lr) in ff_models.items():
        t0 = time.perf_counter()
        for i in range(phase_len):
            m.train_step(p1_x[i], p1_y_list[i], lr=lr)
        p1_acc = float((m.predict_batch(te_d) == te_y_d).float().mean().item())

        w_before = m.write_count
        for i in range(phase_len):
            m.train_step(p2_x[i], p2_y_list[i], lr=lr)
        p2_wr = (m.write_count - w_before) / float(phase_len)
        p2_acc = float((m.predict_batch(te_d) == te_y_d).float().mean().item())

        for i in range(phase_len):
            m.train_step(p3_x[i], p3_y_list[i], lr=lr)
        uu_acc = float((m.predict_batch(te_d) == te_y_swap_d).float().mean().item())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        out[name] = {
            "phase1Acc": p1_acc,
            "postNoiseAcc": p2_acc,
            "phase2WriteRate": p2_wr,
            "uuSwapAcc": uu_acc,
            "totalWriteRate": m.write_count / float(m.step_count),
            "elapsedMs": elapsed_ms,
        }

    # BP_Adam baseline
    torch.manual_seed(seed)
    bp = BpAdamHeadGpu(WIDTH, NUM_CLASSES).to(device)
    opt = torch.optim.Adam(bp.parameters(), lr=0.01)

    def bp_step(x: torch.Tensor, y: int) -> None:
        opt.zero_grad()
        loss = F.cross_entropy(bp(x.unsqueeze(0)), torch.tensor([y], device=device))
        loss.backward()
        opt.step()

    t0 = time.perf_counter()
    for i in range(phase_len):
        bp_step(p1_x[i], p1_y_list[i])
    with torch.no_grad():
        bp_p1 = float((bp(te_d).argmax(dim=-1) == te_y_d).float().mean().item())

    for i in range(phase_len):
        bp_step(p2_x[i], p2_y_list[i])
    with torch.no_grad():
        bp_p2 = float((bp(te_d).argmax(dim=-1) == te_y_d).float().mean().item())

    for i in range(phase_len):
        bp_step(p3_x[i], p3_y_list[i])
    with torch.no_grad():
        bp_uu = float((bp(te_d).argmax(dim=-1) == te_y_swap_d).float().mean().item())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    out["BP_Adam"] = {
        "phase1Acc": bp_p1,
        "postNoiseAcc": bp_p2,
        "phase2WriteRate": 1.0,
        "uuSwapAcc": bp_uu,
        "totalWriteRate": 1.0,
        "elapsedMs": elapsed_ms,
    }
    return out


def aggregate_runs(runs: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    model_names = runs[0].keys()
    metrics = ("phase1Acc", "postNoiseAcc", "phase2WriteRate", "uuSwapAcc", "totalWriteRate", "elapsedMs")
    agg: dict[str, dict[str, float]] = {}
    for name in model_names:
        agg[name] = {}
        for metric in metrics:
            vals = [r[name][metric] for r in runs]
            agg[name][metric] = round(float(np.mean(vals)), 4 if metric != "elapsedMs" else 2)
            if metric in ("phase1Acc", "postNoiseAcc", "uuSwapAcc"):
                agg[name][metric + "Std"] = round(float(np.std(vals)), 4)
    return agg


def main() -> None:
    assert CACHE_PATH.exists(), f"Missing cache: {CACHE_PATH}"
    device = torch.device("cuda")
    payload = torch.load(CACHE_PATH, weights_only=False)
    train_x_cpu = payload["train_x"].float()
    train_y = payload["train_y"].long()
    test_x_cpu = payload["test_x"].float()
    test_y = payload["test_y"].long()
    meta: dict[str, Any] = payload["meta"]
    d_model = int(train_x_cpu.shape[1])

    results: dict[str, Any] = {
        "meta": meta,
        "seeds": list(SEEDS),
        "headConfig": {"width": WIDTH, "numLayers": NUM_LAYERS, "numClasses": NUM_CLASSES, "rawCropDim": 16},
        "benchmarks": {},
    }

    t_start = time.perf_counter()
    for mode in ("raw", "channel_zscore"):
        tr_proc, te_proc = preprocess(train_x_cpu, test_x_cpu, mode)
        results["benchmarks"][mode] = {}
        for phase_len in (64, 256):
            runs: list[dict[str, dict[str, float]]] = []
            for seed in SEEDS:
                proj = make_projector(d_model, WIDTH, seed=seed, device=device)
                # Deterministically shuffle train set per seed while keeping stratified pool.
                perm = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(seed + 1000))
                tr_d = (tr_proc[perm].to(device) @ proj.T).contiguous()
                te_d = (te_proc.to(device) @ proj.T).contiguous()
                runs.append(run_single_stream(tr_d, train_y[perm], te_d, test_y, phase_len, seed, device))
            results["benchmarks"][mode][f"stream_{phase_len}"] = aggregate_runs(runs)

    results["benchElapsedSec"] = round(time.perf_counter() - t_start, 2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
