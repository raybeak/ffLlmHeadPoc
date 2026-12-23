"""Stage 3-C: Top-K LM Head FF with Row-Norm Lock + EOS (<|endoftext|>) Stop Pair."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B"
REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = REPO_ROOT / "cache" / "qwen25_1.5b_stage2_prompts.pt"
AUX_CACHE_PATH = REPO_ROOT / "cache" / "qwen25_1.5b_stage3b_aux.pt"
OUT_PATH = REPO_ROOT / "results" / "stage3c_qwen25_1.5b_eos.json"
VERBALIZERS = [" World", " Sports", " Business", " Tech"]
SEEDS = (42, 101, 202)
TOPK = 32
MAX_LENGTH = 160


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
def train_variant(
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

            # EOS stop pair on post-label hidden state (with Row-Norm Lock)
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
def eval_variant(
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
    verb_idx = torch.tensor(verb_ids, device=h_test.device, dtype=torch.long)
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
def live_gen(
    model,
    tokenizer,
    w_bf16: torch.Tensor | None,
    prompts: list[str],
    device: torch.device,
    eos_id: int,
    max_new_tokens: int,
) -> tuple[list[dict[str, Any]], int, int]:
    samples: list[dict[str, Any]] = []
    repeat_count = 0
    eos_count = 0
    for p in prompts:
        enc = tokenizer(p, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(device)
        handle = None
        if w_bf16 is not None:
            def hook(_mod, inp, _out):
                return inp[0] @ w_bf16.T
            handle = model.lm_head.register_forward_hook(hook)
        try:
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_id,
                pad_token_id=eos_id,
            )
        finally:
            if handle is not None:
                handle.remove()
        new_ids = gen_ids[0, enc["input_ids"].shape[1] :].tolist()
        stopped_eos = eos_id in new_ids
        if stopped_eos:
            eos_count += 1
        if has_degenerate_repeat(new_ids, run_len=3):
            repeat_count += 1
        samples.append(
            {
                "gen": tokenizer.decode(new_ids, skip_special_tokens=True),
                "numNewTokens": len(new_ids),
                "stoppedWithEos": stopped_eos,
            }
        )
    return samples, repeat_count, eos_count


def aggregate(runs: list[dict[str, float]]) -> dict[str, float]:
    keys = ("accFullVocabTop1", "taskKlDiv", "neutralKlDiv", "maxVerbNormRatio", "writeRate", "elapsedSec")
    out: dict[str, float] = {}
    for k in keys:
        vals = [r[k] for r in runs]
        out[k] = round(float(np.mean(vals)), 4)
        if k == "accFullVocabTop1":
            out["accFullVocabTop1Std"] = round(float(np.std(vals)), 4)
    return out


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    assert CACHE_PATH.exists() and AUX_CACHE_PATH.exists(), "Missing required Stage 2/3B caches"
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    cache = torch.load(CACHE_PATH, weights_only=False)
    aux = torch.load(AUX_CACHE_PATH, weights_only=False)
    h_train = cache["train_h"].to(device=device, dtype=torch.float32)
    y_train = cache["train_y"].to(device=device, dtype=torch.long)
    h_test = cache["test_h"].to(device=device, dtype=torch.float32)
    y_test = cache["test_y"].to(device=device, dtype=torch.long)
    test_prompts = cache["test_prompts"]
    test_labels_list = cache["test_labels_list"]
    h_next = aux["train_h_next"].to(device=device, dtype=torch.float32)
    h_neutral = aux["neutral_h"].to(device=device, dtype=torch.float32)
    neutral_prompts = aux["neutral_prompts"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    eos_id = int(tokenizer.eos_token_id)
    verb_ids = [tokenizer.encode(v, add_special_tokens=False)[0] for v in VERBALIZERS]

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model.to(device)
    model.eval()

    W0 = model.lm_head.weight.detach().to(device=device, dtype=torch.float32).contiguous()
    row_norms_0 = W0.norm(dim=1).contiguous()
    W = W0.clone()

    frozen_m = eval_variant(W0, W0, row_norms_0, h_test, y_test, h_neutral, verb_ids, is_frozen=True)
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
            wr, el = train_variant(
                W, row_norms_0, h_train, h_next, y_train, verb_ids, eos_id, seed=seed, **cfg
            )
            m = eval_variant(W, W0, row_norms_0, h_test, y_test, h_neutral, verb_ids)
            m["writeRate"] = wr
            m["elapsedSec"] = el
            buckets[name].append(m)
            if m["accFullVocabTop1"] > best_acc[name]:
                best_acc[name] = m["accFullVocabTop1"]
                best_w_cpu[name] = W.to(dtype=torch.bfloat16).cpu()
            parts.append(f"{name}={m['accFullVocabTop1']:.3f}(nKL={m['neutralKlDiv']:.4f})")
        print(" | ".join(parts), flush=True)

    del W, W0
    torch.cuda.empty_cache()

    picked_idx: list[int] = []
    counts_per_cls = {c: 0 for c in range(4)}
    for idx, lbl in enumerate(test_labels_list):
        if counts_per_cls[lbl] < 2:
            counts_per_cls[lbl] += 1
            picked_idx.append(idx)
        if len(picked_idx) == 8:
            break
    gen_prompts = [test_prompts[i] for i in picked_idx]
    gen_labels = [VERBALIZERS[test_labels_list[i]].strip() for i in picked_idx]

    live_checks: dict[str, Any] = {}
    fs, frep, feos = live_gen(model, tokenizer, None, gen_prompts, device, eos_id, max_new_tokens=8)
    for row, lbl in zip(fs, gen_labels):
        row["true"] = lbl
    live_checks["ZeroShot_Frozen"] = {"degenerateRepeatCount": frep, "stoppedWithEosCount": feos, "samples": fs}

    neutral_sample_prompts = neutral_prompts[:3]
    nfs, _, _ = live_gen(model, tokenizer, None, neutral_sample_prompts, device, eos_id, max_new_tokens=10)
    neutral_gen: dict[str, Any] = {"ZeroShot_Frozen": [x["gen"] for x in nfs]}

    for name in configs:
        w_bf16 = best_w_cpu[name].to(device=device, dtype=torch.bfloat16)
        samples, rep, eos_c = live_gen(model, tokenizer, w_bf16, gen_prompts, device, eos_id, max_new_tokens=8)
        for row, lbl in zip(samples, gen_labels):
            row["true"] = lbl
        live_checks[name] = {"degenerateRepeatCount": rep, "stoppedWithEosCount": eos_c, "samples": samples}

        ns, _, _ = live_gen(model, tokenizer, w_bf16, neutral_sample_prompts, device, eos_id, max_new_tokens=10)
        neutral_gen[name] = [x["gen"] for x in ns]
        del w_bf16

    metrics_out: dict[str, Any] = {"ZeroShot_Frozen": frozen_m}
    for name, runs in buckets.items():
        metrics_out[name] = aggregate(runs)

    results = {
        "modelId": MODEL_ID,
        "eosId": eos_id,
        "eosToken": tokenizer.decode([eos_id]),
        "seeds": list(SEEDS),
        "metrics": metrics_out,
        "liveGenerationCheck": live_checks,
        "neutralPrompts": neutral_sample_prompts,
        "neutralGenerationCheck": neutral_gen,
        "peakVramMb": round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
