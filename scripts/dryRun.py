"""Windows RTX 5080 Stage-1 dry run: bf16 kernel check + GPU FfHeadRumsfeld vs BpAdamHead."""

from __future__ import annotations

import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers


def l2_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / torch.clamp(torch.linalg.norm(x, dim=-1, keepdim=True), min=eps)


def class_group_goodness(h: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    dim = h.shape[-1]
    groups = h.view(*h.shape[:-1], num_classes, dim // num_classes)
    return torch.mean(groups * groups, dim=-1)


def depth_log_scale(layer_idx_1based: int, total_layers: int) -> float:
    return math.log(layer_idx_1based + 1.0) / math.log(total_layers + 1.0)


class FfHeadRumsfeldGpu:
    """Minimal PyTorch GPU twin of FfHeadRumsfeld (rawCrop-only, Rumsfeld gate, local Adam)."""

    def __init__(
        self,
        width: int = 64,
        num_layers: int = 2,
        num_classes: int = 4,
        raw_crop_dim: int = 16,
        alpha: float = 2.0,
        margin_target: float = 0.45,
        count_scale: float = 10.0,
        uu_trigger: int = 2,
        uu_damp: float = 0.25,
        uu_decay: float = 0.75,
        kk_floor: float = 0.0,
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
        self.device = torch.device(device)

        g = torch.Generator(device="cpu").manual_seed(seed)
        self.weights: list[torch.Tensor] = []
        self.biases: list[torch.Tensor] = []
        self.raw_indices: list[torch.Tensor | None] = []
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

    @torch.no_grad()
    def predict_batch(self, x_batch: torch.Tensor) -> torch.Tensor:
        _, h_comps = self._forward_trace(x_batch)
        g = sum(class_group_goodness(h, self.num_classes) for h in h_comps)
        return torch.argmax(g, dim=-1)

    @torch.no_grad()
    def _compute_gate(self, x: torch.Tensor, true_class: int) -> float:
        _, h_comps = self._forward_trace(x)
        g = sum(class_group_goodness(h, self.num_classes) for h in h_comps)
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
    def train_step(self, x: torch.Tensor, true_class: int, lr: float = 0.01) -> float:
        self.step_count += 1
        gate = self._compute_gate(x, true_class)
        x_hats, h_comps = self._forward_trace(x)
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
        self._adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        b1_corr = 1.0 - b1 ** self._adam_t
        b2_corr = 1.0 - b2 ** self._adam_t

        for l, (x_hat, h_comp, sig, neg_idx) in enumerate(zip(x_hats, h_comps, sigs, neg_indices)):
            scale = depth_log_scale(l + 1, self.num_layers) * gate
            group = h_comp.shape[-1] // self.num_classes
            dW = torch.zeros_like(self.weights[l])
            dB = torch.zeros_like(self.biases[l])
            for cls, sign in ((true_class, 1.0), (neg_idx, -1.0)):
                s, e = cls * group, (cls + 1) * group
                step_dir = sign * sig * scale
                dW[s:e] += step_dir * x_hat
                dB[s:e] += step_dir
            self._mW[l].mul_(b1).add_(dW, alpha=1.0 - b1)
            self._vW[l].mul_(b2).addcmul_(dW, dW, value=1.0 - b2)
            self._mB[l].mul_(b1).add_(dB, alpha=1.0 - b1)
            self._vB[l].mul_(b2).addcmul_(dB, dB, value=1.0 - b2)
            self.weights[l].addcdiv_(self._mW[l] / b1_corr, (self._vW[l] / b2_corr).sqrt().add_(eps), value=lr)
            self.biases[l].addcdiv_(self._mB[l] / b1_corr, (self._vB[l] / b2_corr).sqrt().add_(eps), value=lr)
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


def make_synthetic_llm_hidden(
    n: int, d_model: int, num_classes: int, seed: int, swap: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    c_gen = torch.Generator(device="cpu").manual_seed(777)
    centroids = F.normalize(torch.randn(num_classes, d_model, generator=c_gen), dim=-1) * 1.6
    y_raw = torch.randint(0, num_classes, (n,), generator=g)
    x = centroids[y_raw] + torch.randn(n, d_model, generator=g) * 0.25
    # Inject LLM-like massive activation outlier on channel 0
    x[:, 0] += 8.0 * (torch.rand(n, generator=g) * 0.5 + 0.5)
    y = (y_raw + 1) % num_classes if swap else y_raw
    return x, y


def main() -> None:
    assert torch.cuda.is_available(), "CUDA is not available"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)

    # bf16 matmul kernel sanity + timing
    a = torch.randn(1024, 1536, device=device, dtype=torch.bfloat16)
    b = torch.randn(1536, 1536, device=device, dtype=torch.bfloat16)
    for _ in range(5):
        _ = a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        c = a @ b
    torch.cuda.synchronize()
    bf16_ms = ((time.perf_counter() - t0) * 1000.0) / 20.0
    assert torch.isfinite(c).all(), "bf16 matmul produced non-finite output"

    # Simulated Stage 1: d_model=1536 -> D=64 orthonormal projection
    proj_gen = torch.Generator(device="cpu").manual_seed(42)
    q, _ = torch.linalg.qr(torch.randn(1536, 64, generator=proj_gen))
    proj = q.T.contiguous().to(device=device, dtype=torch.float32)

    p1_x, p1_y = make_synthetic_llm_hidden(64, 1536, 4, seed=10)
    te_x, te_y = make_synthetic_llm_hidden(64, 1536, 4, seed=9010)
    p2_x, p2_y = make_synthetic_llm_hidden(64, 1536, 4, seed=20)
    n_gen = torch.Generator(device="cpu").manual_seed(555)
    corrupt = torch.rand(64, generator=n_gen) < 0.25
    p2_y_noisy = p2_y.clone()
    p2_y_noisy[corrupt] = (p2_y_noisy[corrupt] + torch.randint(1, 4, (int(corrupt.sum().item()),), generator=n_gen)) % 4
    p3_x, p3_y = make_synthetic_llm_hidden(64, 1536, 4, seed=30, swap=True)
    p3_te_x, p3_te_y = make_synthetic_llm_hidden(64, 1536, 4, seed=9030, swap=True)

    def to_d64(x_cpu: torch.Tensor) -> torch.Tensor:
        return x_cpu.to(device=device, dtype=torch.float32) @ proj.T

    p1_d, te_d, p2_d, p3_d, p3_te_d = map(to_d64, (p1_x, te_x, p2_x, p3_x, p3_te_x))
    te_y_d, p3_te_y_d = te_y.to(device), p3_te_y.to(device)

    ff = FfHeadRumsfeldGpu(width=64, num_layers=2, num_classes=4, raw_crop_dim=16, device="cuda", seed=42)
    torch.manual_seed(42)
    bp = BpAdamHeadGpu(width=64, num_classes=4).to(device)
    opt = torch.optim.Adam(bp.parameters(), lr=0.01)

    def bp_step(x: torch.Tensor, y: int) -> float:
        opt.zero_grad()
        logits = bp(x.unsqueeze(0))
        loss = F.cross_entropy(logits, torch.tensor([y], device=device))
        loss.backward()
        opt.step()
        return float(loss.item())

    # Phase 1
    for i in range(64):
        l_ff = ff.train_step(p1_d[i], int(p1_y[i].item()), lr=0.01)
        l_bp = bp_step(p1_d[i], int(p1_y[i].item()))
        assert math.isfinite(l_ff) and math.isfinite(l_bp)
    ff_p1_acc = float((ff.predict_batch(te_d) == te_y_d).float().mean().item())
    with torch.no_grad():
        bp_p1_acc = float((bp(te_d).argmax(dim=-1) == te_y_d).float().mean().item())

    # Phase 2 (25% label noise)
    w_before = ff.write_count
    for i in range(64):
        ff.train_step(p2_d[i], int(p2_y_noisy[i].item()), lr=0.01)
        bp_step(p2_d[i], int(p2_y_noisy[i].item()))
    ff_p2_write_rate = (ff.write_count - w_before) / 64.0
    ff_p2_acc = float((ff.predict_batch(te_d) == te_y_d).float().mean().item())
    with torch.no_grad():
        bp_p2_acc = float((bp(te_d).argmax(dim=-1) == te_y_d).float().mean().item())

    # Phase 3 (label swap)
    for i in range(64):
        ff.train_step(p3_d[i], int(p3_y[i].item()), lr=0.01)
        bp_step(p3_d[i], int(p3_y[i].item()))
    ff_p3_acc = float((ff.predict_batch(p3_te_d) == p3_te_y_d).float().mean().item())
    with torch.no_grad():
        bp_p3_acc = float((bp(p3_te_d).argmax(dim=-1) == p3_te_y_d).float().mean().item())

    for W, b in zip(ff.weights, ff.biases):
        assert torch.isfinite(W).all() and torch.isfinite(b).all()
    assert ff.write_count < ff.step_count, f"Expected KK write-skip, got writes={ff.write_count}/{ff.step_count}"

    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    summary = {
        "gpu": gpu_name,
        "torchVersion": torch.__version__,
        "cudaVersion": torch.version.cuda,
        "transformersVersion": transformers.__version__,
        "bf16MatmulMs": round(bf16_ms, 4),
        "vramAllocMb": round(vram_mb, 2),
        "ffPhase1Acc": round(ff_p1_acc, 4),
        "ffWriteRate": round(ff_p2_write_rate, 4),
        "ffWriteCount": ff.write_count,
        "ffStepCount": ff.step_count,
        "ffPostNoiseAcc": round(ff_p2_acc, 4),
        "ffPostSwapAcc": round(ff_p3_acc, 4),
        "bpPhase1Acc": round(bp_p1_acc, 4),
        "bpPostNoiseAcc": round(bp_p2_acc, 4),
        "bpPostSwapAcc": round(bp_p3_acc, 4),
        "status": "DRY_RUN_OK",
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
