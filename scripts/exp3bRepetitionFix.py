"""Stage 3-B: Fix Top-K LM Head repetition via Row-Norm Lock (A) and +Next-Token Stop Pair (C)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

from datasets import load_dataset
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B"
REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = REPO_ROOT / "cache" / "qwen25_1.5b_stage2_prompts.pt"
AUX_CACHE_PATH = REPO_ROOT / "cache" / "qwen25_1.5b_stage3b_aux.pt"
OUT_PATH = REPO_ROOT / "results" / "stage3b_qwen25_1.5b_repfix.json"
VERBALIZERS = [" World", " Sports", " Business", " Tech"]
SEEDS = (42, 101, 202)
TRAIN_PER_CLASS = 100
TOPK = 32
MAX_LENGTH = 160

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


@torch.inference_mode()
def extract_post_norm_hidden(model, tokenizer, prompts: list[str], device: torch.device, batch_size: int = 16) -> torch.Tensor:
    feats: list[torch.Tensor] = []
    for i in range(0, len(prompts), batch_size):
        enc = tokenizer(
            prompts[i : i + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
        ).to(device)
        out = model.model(**enc)
        feats.append(out.last_hidden_state[:, -1, :].to(dtype=torch.float32).cpu())
    return torch.cat(feats, dim=0)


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
    newline_id: int,
    seed: int,
    epochs: int,
    lr_start: float,
    lr_end: float,
    use_renorm: bool,
    use_stop: bool,
    use_rumsfeld: bool,
    alpha: float = 0.5,
    stop_scale: float = 0.5,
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
            if use_renorm:
                renorm_row(W, target_id, row_norms_0)
                renorm_row(W, neg_id, row_norms_0)

            if use_stop:
                hn = h_next[i]
                logits_n = W @ hn
                _, top_idx_n = torch.topk(logits_n, k=TOPK)
                top1_n = int(top_idx_n[0].item())
                neg_n = int(top_idx_n[1].item()) if top1_n == newline_id else top1_n
                t_ln = float(logits_n[newline_id].item())
                n_ln = float(logits_n[neg_n].item())
                diff_n = max(-30.0, min(30.0, alpha * (n_ln - t_ln)))
                sig_n = 1.0 / (1.0 + math.exp(-diff_n))
                step_n = lr * sig_n * gate * stop_scale
                hn_hat = l2_norm(hn)
                W[newline_id].add_(hn_hat, alpha=step_n)
                W[neg_n].add_(hn_hat, alpha=-step_n)
                if use_renorm:
                    renorm_row(W, newline_id, row_norms_0)
                    renorm_row(W, neg_n, row_norms_0)

    return writes / float(max(steps, 1)), time.perf_counter() - t0


@torch.no_grad()
def compute_kl(W: torch.Tensor, W0: torch.Tensor, h_batch: torch.Tensor, chunk_size: int = 50) -> float:
    n = h_batch.shape[0]
    kl_sum = 0.0
    for i in range(0, n, chunk_size):
        hb = h_batch[i : i + chunk_size]
        l0 = hb @ W0.T
        l1 = hb @ W.T
        lp0 = F.log_softmax(l0, dim=-1)
        lp1 = F.log_softmax(l1, dim=-1)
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
        logits = hb @ W.T
        correct_top1 += int((logits.argmax(dim=-1) == verb_idx[yb]).sum().item())

    task_kl = 0.0 if is_frozen else compute_kl(W, W0, h_test)
    neutral_kl = 0.0 if is_frozen else compute_kl(W, W0, h_neutral)
    ratios = [
        float((torch.linalg.norm(W[v]) / torch.clamp(row_norms_0[v], min=1e-8)).item())
        for v in verb_ids
    ]
    return {
        "accFullVocabTop1": correct_top1 / float(n),
        "taskKlDiv": task_kl,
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
def live_gen(
    model,
    tokenizer,
    w_bf16: torch.Tensor | None,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int,
) -> tuple[list[str], int]:
    texts: list[str] = []
    repeat_count = 0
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
                pad_token_id=tokenizer.eos_token_id,
            )
        finally:
            if handle is not None:
                handle.remove()
        new_ids = gen_ids[0, enc["input_ids"].shape[1] :].tolist()
        if has_degenerate_repeat(new_ids, run_len=3):
            repeat_count += 1
        texts.append(tokenizer.decode(new_ids, skip_special_tokens=True))
    return texts, repeat_count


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
    assert CACHE_PATH.exists(), f"Missing cache: {CACHE_PATH}"
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    cache = torch.load(CACHE_PATH, weights_only=False)
    h_train = cache["train_h"].to(device=device, dtype=torch.float32)
    y_train = cache["train_y"].to(device=device, dtype=torch.long)
    h_test = cache["test_h"].to(device=device, dtype=torch.float32)
    y_test = cache["test_y"].to(device=device, dtype=torch.long)
    test_prompts = cache["test_prompts"]
    test_labels_list = cache["test_labels_list"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    verb_ids = [tokenizer.encode(v, add_special_tokens=False)[0] for v in VERBALIZERS]
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)
    assert len(nl_ids) == 1, f"Expected single-token newline, got {nl_ids}"
    newline_id = nl_ids[0]

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model.to(device)
    model.eval()

    if AUX_CACHE_PATH.exists():
        print(f"Loading aux cache {AUX_CACHE_PATH}...", flush=True)
        aux = torch.load(AUX_CACHE_PATH, weights_only=False)
        h_next_cpu = aux["train_h_next"]
        h_neutral_cpu = aux["neutral_h"]
    else:
        print("Reconstructing stratified train_prompts & extracting aux hidden states...", flush=True)
        ds = load_dataset("fancyzhx/ag_news")
        train_prompts, train_labels_check = stratified_prompts(ds["train"], TRAIN_PER_CLASS, seed=42)
        assert train_labels_check == y_train.cpu().tolist(), "train_prompts mismatch vs Stage 2 cache!"
        next_prompts = [f"{p}{VERBALIZERS[lbl]}" for p, lbl in zip(train_prompts, train_labels_check)]
        h_next_cpu = extract_post_norm_hidden(model, tokenizer, next_prompts, device)
        h_neutral_cpu = extract_post_norm_hidden(model, tokenizer, NEUTRAL_PROMPTS, device)
        AUX_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"train_h_next": h_next_cpu, "neutral_h": h_neutral_cpu, "neutral_prompts": NEUTRAL_PROMPTS}, AUX_CACHE_PATH)

    h_next = h_next_cpu.to(device=device, dtype=torch.float32)
    h_neutral = h_neutral_cpu.to(device=device, dtype=torch.float32)

    W0 = model.lm_head.weight.detach().to(device=device, dtype=torch.float32).contiguous()
    row_norms_0 = W0.norm(dim=1).contiguous()
    W = W0.clone()

    frozen_m = eval_variant(W0, W0, row_norms_0, h_test, y_test, h_neutral, verb_ids, is_frozen=True)
    frozen_m["writeRate"] = 0.0
    frozen_m["elapsedSec"] = 0.0

    configs = {
        "S3_Baseline_SymBa": dict(epochs=3, lr_start=0.05, lr_end=0.05, use_renorm=False, use_stop=False, use_rumsfeld=False),
        "S3B_A_RowNorm_SymBa": dict(epochs=5, lr_start=0.06, lr_end=0.015, use_renorm=True, use_stop=False, use_rumsfeld=False),
        "S3B_C_RowNorm_Stop_SymBa": dict(epochs=5, lr_start=0.06, lr_end=0.015, use_renorm=True, use_stop=True, use_rumsfeld=False),
        "S3B_C_RowNorm_Stop_Rumsfeld": dict(epochs=5, lr_start=0.06, lr_end=0.015, use_renorm=True, use_stop=True, use_rumsfeld=True),
    }

    buckets: dict[str, list[dict[str, float]]] = {k: [] for k in configs}
    best_w_cpu: dict[str, torch.Tensor] = {}
    best_acc: dict[str, float] = {k: -1.0 for k in configs}

    for seed in SEEDS:
        line = [f"seed={seed}"]
        for name, cfg in configs.items():
            W.copy_(W0)
            wr, el = train_variant(
                W, row_norms_0, h_train, h_next, y_train, verb_ids, newline_id, seed=seed, **cfg
            )
            m = eval_variant(W, W0, row_norms_0, h_test, y_test, h_neutral, verb_ids)
            m["writeRate"] = wr
            m["elapsedSec"] = el
            buckets[name].append(m)
            if m["accFullVocabTop1"] > best_acc[name]:
                best_acc[name] = m["accFullVocabTop1"]
                best_w_cpu[name] = W.to(dtype=torch.bfloat16).cpu()
            line.append(f"{name}={m['accFullVocabTop1']:.3f}(nKL={m['neutralKlDiv']:.3f})")
        print(" | ".join(line), flush=True)

    del W, W0
    torch.cuda.empty_cache()

    # Pick 2 test prompts per class (8 total)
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
    frozen_texts, frozen_rep = live_gen(model, tokenizer, None, gen_prompts, device, max_new_tokens=8)
    live_checks["ZeroShot_Frozen"] = {
        "degenerateRepeatCount": frozen_rep,
        "samples": [{"true": lbl, "gen": txt} for lbl, txt in zip(gen_labels, frozen_texts)],
    }

    for name in configs:
        w_bf16 = best_w_cpu[name].to(device=device, dtype=torch.bfloat16)
        texts, rep = live_gen(model, tokenizer, w_bf16, gen_prompts, device, max_new_tokens=8)
        live_checks[name] = {
            "degenerateRepeatCount": rep,
            "samples": [{"true": lbl, "gen": txt} for lbl, txt in zip(gen_labels, texts)],
        }
        del w_bf16

    neutral_sample_prompts = NEUTRAL_PROMPTS[:3]
    nf_texts, _ = live_gen(model, tokenizer, None, neutral_sample_prompts, device, max_new_tokens=10)
    w_rum_bf16 = best_w_cpu["S3B_C_RowNorm_Stop_Rumsfeld"].to(device=device, dtype=torch.bfloat16)
    nr_texts, _ = live_gen(model, tokenizer, w_rum_bf16, neutral_sample_prompts, device, max_new_tokens=10)
    neutral_gen_check = [
        {"prompt": p, "frozen": f, "s3b_C_rums": r}
        for p, f, r in zip(neutral_sample_prompts, nf_texts, nr_texts)
    ]

    metrics_out: dict[str, Any] = {"ZeroShot_Frozen": frozen_m}
    for name, runs in buckets.items():
        metrics_out[name] = aggregate(runs)

    results = {
        "modelId": MODEL_ID,
        "newlineId": newline_id,
        "seeds": list(SEEDS),
        "metrics": metrics_out,
        "liveGenerationCheck": live_checks,
        "neutralGenerationCheck": neutral_gen_check,
        "peakVramMb": round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
