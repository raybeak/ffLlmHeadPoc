"""Stage 4-B: True 1-Pass On-the-Go Streaming test on cached Nemotron-3-Nano-4B (131k vocab)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = REPO_ROOT / "cache" / "nemotron3_nano_4b_agnews.pt"
OUT_PATH = REPO_ROOT / "results" / "stage4b_nemotron_onthego.json"
VERBALIZERS = [" World", " Sports", " Business", " Tech"]
SEEDS = (42, 101, 202)
PHASE_LEN = 128
TOPK = 32
NUM_CLASSES = 4


def l2_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / torch.clamp(torch.linalg.norm(x, dim=-1, keepdim=True), min=eps)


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
        count_scale: float = 12.0,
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
def eval_full(W: torch.Tensor, W0: torch.Tensor, h_test: torch.Tensor, y_targets: torch.Tensor, h_neutral: torch.Tensor, verb_idx: torch.Tensor, is_frozen: bool = False) -> tuple[float, float]:
    n = h_test.shape[0]
    hits = 0
    for i in range(0, n, 50):
        hb = h_test[i : i + 50]
        yb = y_targets[i : i + 50]
        hits += int(((hb @ W.T).argmax(dim=-1) == verb_idx[yb]).sum().item())
    nkl = 0.0
    if not is_frozen:
        lp0 = F.log_softmax(h_neutral @ W0.T, dim=-1)
        lp1 = F.log_softmax(h_neutral @ W.T, dim=-1)
        nkl = float((lp0.exp() * (lp0 - lp1)).sum(dim=-1).mean().item())
    return hits / float(n), nkl


@torch.no_grad()
def step_s3c(
    W: torch.Tensor,
    row_norms_0: torch.Tensor,
    h: torch.Tensor,
    hn: torch.Tensor,
    cls: int,
    verb_ids: list[int],
    eos_id: int,
    gate_ctrl: RumsfeldLmGate | None,
    lr: float = 0.05,
    alpha: float = 0.5,
    stop_scale: float = 0.35,
) -> bool:
    target_id = verb_ids[cls]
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
            return False
    else:
        gate = 1.0

    diff = max(-30.0, min(30.0, alpha * (n_logit - t_logit)))
    sig = 1.0 / (1.0 + math.exp(-diff))
    step = lr * sig * gate
    h_hat = l2_norm(h)
    W[target_id].add_(h_hat, alpha=step)
    W[neg_id].add_(h_hat, alpha=-step)
    renorm_row(W, target_id, row_norms_0)
    renorm_row(W, neg_id, row_norms_0)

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
    return True


def run_stream(
    W0: torch.Tensor,
    row_norms_0: torch.Tensor,
    h_train: torch.Tensor,
    h_next: torch.Tensor,
    y_train: torch.Tensor,
    h_test: torch.Tensor,
    y_test: torch.Tensor,
    h_neutral: torch.Tensor,
    verb_ids: list[int],
    eos_id: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    device = W0.device
    verb_idx = torch.tensor(verb_ids, device=device, dtype=torch.long)
    perm = torch.randperm(len(y_train), generator=torch.Generator().manual_seed(seed + 1000))
    hp = h_train[perm]
    hnp = h_next[perm]
    yp = y_train[perm]

    p1_h, p1_hn, p1_y = hp[:PHASE_LEN], hnp[:PHASE_LEN], yp[:PHASE_LEN].tolist()
    p2_h, p2_hn, p2_y_raw = hp[PHASE_LEN : 2 * PHASE_LEN], hnp[PHASE_LEN : 2 * PHASE_LEN], yp[PHASE_LEN : 2 * PHASE_LEN]
    p3_h, p3_hn, p3_y = hp[2 * PHASE_LEN : 3 * PHASE_LEN], hnp[2 * PHASE_LEN : 3 * PHASE_LEN], ((yp[2 * PHASE_LEN : 3 * PHASE_LEN] + 1) % NUM_CLASSES).tolist()

    ng = torch.Generator(device="cpu").manual_seed(seed + 555)
    corr = torch.rand(PHASE_LEN, generator=ng) < 0.25
    p2_y_t = p2_y_raw.clone()
    nc = int(corr.sum().item())
    if nc > 0:
        p2_y_t[corr] = (p2_y_t[corr] + torch.randint(1, 4, (nc,), generator=ng)) % NUM_CLASSES
    p2_y = p2_y_t.tolist()

    y_test_d = y_test.to(device)
    y_swap_d = (y_test_d + 1) % NUM_CLASSES

    out: dict[str, dict[str, float]] = {}
    W = W0.clone()

    for name, use_gate in (("S3C_OnTheGo_SymBa", False), ("S3C_OnTheGo_Rumsfeld", True)):
        W.copy_(W0)
        gc = RumsfeldLmGate(num_classes=NUM_CLASSES, count_scale=12.0) if use_gate else None
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        w1 = sum(1 for i in range(PHASE_LEN) if step_s3c(W, row_norms_0, p1_h[i], p1_hn[i], p1_y[i], verb_ids, eos_id, gc))
        p1_acc, p1_nkl = eval_full(W, W0, h_test, y_test_d, h_neutral, verb_idx)

        w2 = sum(1 for i in range(PHASE_LEN) if step_s3c(W, row_norms_0, p2_h[i], p2_hn[i], p2_y[i], verb_ids, eos_id, gc))
        p2_acc, p2_nkl = eval_full(W, W0, h_test, y_test_d, h_neutral, verb_idx)

        w3 = sum(1 for i in range(PHASE_LEN) if step_s3c(W, row_norms_0, p3_h[i], p3_hn[i], p3_y[i], verb_ids, eos_id, gc))
        uu_acc, p3_nkl = eval_full(W, W0, h_test, y_swap_d, h_neutral, verb_idx)

        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_w = w1 + w2 + w3
        out[name] = {
            "phase1Acc": p1_acc,
            "phase1WriteRate": w1 / float(PHASE_LEN),
            "phase1NeutralKl": p1_nkl,
            "postNoiseAcc": p2_acc,
            "phase2WriteRate": w2 / float(PHASE_LEN),
            "phase2NeutralKl": p2_nkl,
            "uuSwapAcc": uu_acc,
            "phase3NeutralKl": p3_nkl,
            "totalWriteRate": total_w / float(3 * PHASE_LEN),
            "avgUpdateMs": elapsed_ms / float(3 * PHASE_LEN),
        }

    # Adam_1Layer_4Verbalizer baseline
    W.copy_(W0)
    w_sub = W[verb_idx].clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([w_sub], lr=0.005)

    def adam_step(h: torch.Tensor, cls: int) -> None:
        opt.zero_grad()
        loss = F.cross_entropy(h.unsqueeze(0) @ w_sub.T, torch.tensor([cls], device=device))
        loss.backward()
        opt.step()

    def sync_adam() -> None:
        with torch.no_grad():
            W[verb_idx] = w_sub.detach()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(PHASE_LEN):
        adam_step(p1_h[i], p1_y[i])
    sync_adam()
    p1_acc, p1_nkl = eval_full(W, W0, h_test, y_test_d, h_neutral, verb_idx)

    for i in range(PHASE_LEN):
        adam_step(p2_h[i], p2_y[i])
    sync_adam()
    p2_acc, p2_nkl = eval_full(W, W0, h_test, y_test_d, h_neutral, verb_idx)

    for i in range(PHASE_LEN):
        adam_step(p3_h[i], p3_y[i])
    sync_adam()
    uu_acc, p3_nkl = eval_full(W, W0, h_test, y_swap_d, h_neutral, verb_idx)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    out["Adam_1Layer_4Verbalizer"] = {
        "phase1Acc": p1_acc,
        "phase1WriteRate": 1.0,
        "phase1NeutralKl": p1_nkl,
        "postNoiseAcc": p2_acc,
        "phase2WriteRate": 1.0,
        "phase2NeutralKl": p2_nkl,
        "uuSwapAcc": uu_acc,
        "phase3NeutralKl": p3_nkl,
        "totalWriteRate": 1.0,
        "avgUpdateMs": elapsed_ms / float(3 * PHASE_LEN),
    }
    return out


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    assert CACHE_PATH.exists(), f"Missing cache: {CACHE_PATH}"
    device = torch.device("cuda")

    cache = torch.load(CACHE_PATH, weights_only=False)
    meta = cache["meta"]
    verb_ids = [meta["verbalizers"][v] for v in VERBALIZERS]
    eos_id = int(meta["eosId"])

    h_train = cache["train_h"].to(device=device, dtype=torch.float32)
    h_next = cache["train_h_next"].to(device=device, dtype=torch.float32)
    y_train = cache["train_y"].long()
    h_test = cache["test_h"].to(device=device, dtype=torch.float32)
    y_test = cache["test_y"].long()
    h_neutral = cache["neutral_h"].to(device=device, dtype=torch.float32)

    print("Loading lm_head W0 only (dropping backbone immediately)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, trust_remote_code=False)
    W0 = model.lm_head.weight.detach().to(device=device, dtype=torch.float32).contiguous()
    del model
    torch.cuda.empty_cache()

    row_norms_0 = W0.norm(dim=1).contiguous()
    verb_idx = torch.tensor(verb_ids, device=device, dtype=torch.long)
    fz_acc, _ = eval_full(W0, W0, h_test, y_test.to(device), h_neutral, verb_idx, is_frozen=True)

    runs = [run_stream(W0, row_norms_0, h_train, h_next, y_train, h_test, y_test, h_neutral, verb_ids, eos_id, s) for s in SEEDS]
    metrics_keys = list(runs[0]["S3C_OnTheGo_Rumsfeld"].keys())

    summary: dict[str, Any] = {
        "ZeroShot_Frozen": {
            "phase1Acc": round(fz_acc, 4),
            "postNoiseAcc": round(fz_acc, 4),
            "uuSwapAcc": 0.0,
            "totalWriteRate": 0.0,
            "phase3NeutralKl": 0.0,
        }
    }
    for name in runs[0]:
        summary[name] = {k: round(float(np.mean([r[name][k] for r in runs])), 4) for k in metrics_keys}

    report = {
        "modelId": MODEL_ID,
        "mode": "1-pass online streaming (no epoch repeat, constant lr)",
        "phaseLen": PHASE_LEN,
        "seeds": list(SEEDS),
        "metrics": summary,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
