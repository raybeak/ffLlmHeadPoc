"""Stage 3: Vocab LM Head Top-K Contrastive FF vs Full-Vocab 1-Layer SGD & 4-Verbalizer Adam."""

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
OUT_PATH = REPO_ROOT / "results" / "stage3_qwen25_1.5b_topk_lmhead.json"
VERBALIZERS = [" World", " Sports", " Business", " Tech"]
SEEDS = (42, 101, 202)
EPOCHS = 3
TOPK = 32


def l2_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / torch.clamp(torch.linalg.norm(x, dim=-1, keepdim=True), min=eps)


@torch.no_grad()
def eval_lm_head(
    W: torch.Tensor,
    W0: torch.Tensor,
    h_test: torch.Tensor,
    y_test: torch.Tensor,
    verb_ids: list[int],
    is_frozen: bool = False,
    chunk_size: int = 50,
) -> dict[str, float]:
    n = h_test.shape[0]
    verb_idx = torch.tensor(verb_ids, device=h_test.device, dtype=torch.long)
    correct_4way = 0
    correct_top1 = 0
    kl_sum = 0.0

    for i in range(0, n, chunk_size):
        hb = h_test[i : i + chunk_size]
        yb = y_test[i : i + chunk_size]
        target_toks = verb_idx[yb]
        logits = hb @ W.T

        preds_4 = logits[:, verb_idx].argmax(dim=-1)
        correct_4way += int((preds_4 == yb).sum().item())

        preds_full = logits.argmax(dim=-1)
        correct_top1 += int((preds_full == target_toks).sum().item())

        if not is_frozen:
            logits0 = hb @ W0.T
            log_p0 = F.log_softmax(logits0, dim=-1)
            log_p = F.log_softmax(logits, dim=-1)
            p0 = log_p0.exp()
            kl = (p0 * (log_p0 - log_p)).sum(dim=-1)
            kl_sum += float(kl.sum().item())

    return {
        "acc4Way": correct_4way / float(n),
        "accFullVocabTop1": correct_top1 / float(n),
        "fullVocabKlDiv": kl_sum / float(n),
    }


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
def train_ff_topk(
    W: torch.Tensor,
    h_train: torch.Tensor,
    y_train: torch.Tensor,
    verb_ids: list[int],
    seed: int,
    use_rumsfeld: bool,
    alpha: float = 0.5,
    lr: float = 0.05,
) -> tuple[float, float]:
    n = h_train.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed + 100)
    gate_ctrl = RumsfeldLmGate(num_classes=len(verb_ids)) if use_rumsfeld else None
    steps = 0
    writes = 0
    y_list = y_train.tolist()

    t0 = time.perf_counter()
    for _ in range(EPOCHS):
        order = torch.randperm(n, generator=g).tolist()
        for i in order:
            steps += 1
            cls = y_list[i]
            target_id = verb_ids[cls]
            h = h_train[i]
            logits = W @ h
            top_vals, top_idx = torch.topk(logits, k=TOPK)
            top1_id = int(top_idx[0].item())
            # Pick hardest negative in top-K excluding target_id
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

    elapsed = time.perf_counter() - t0
    return writes / float(max(steps, 1)), elapsed


@torch.no_grad()
def train_sgd_full_vocab(
    W: torch.Tensor,
    h_train: torch.Tensor,
    y_train: torch.Tensor,
    verb_ids: list[int],
    seed: int,
    lr: float = 0.002,
) -> tuple[float, float]:
    n = h_train.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed + 100)
    y_list = y_train.tolist()

    t0 = time.perf_counter()
    for _ in range(EPOCHS):
        order = torch.randperm(n, generator=g).tolist()
        for i in order:
            cls = y_list[i]
            target_id = verb_ids[cls]
            h = h_train[i]
            logits = W @ h
            probs = F.softmax(logits, dim=-1)
            probs[target_id] -= 1.0
            # In-place rank-1 outer update (zero 930MB temporary allocation!)
            W.addr_(probs, h, alpha=-lr)
    elapsed = time.perf_counter() - t0
    return 1.0, elapsed


def train_adam_4verb(
    W: torch.Tensor,
    h_train: torch.Tensor,
    y_train: torch.Tensor,
    verb_ids: list[int],
    seed: int,
    lr: float = 0.005,
) -> tuple[float, float]:
    n = h_train.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed + 100)
    verb_idx = torch.tensor(verb_ids, device=W.device, dtype=torch.long)
    w_sub = W[verb_idx].clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([w_sub], lr=lr)
    y_d = y_train.to(W.device)

    t0 = time.perf_counter()
    for _ in range(EPOCHS):
        order = torch.randperm(n, generator=g).to(W.device)
        for idx_t in order:
            i = int(idx_t.item())
            opt.zero_grad()
            logits4 = (h_train[i].unsqueeze(0) @ w_sub.T)
            loss = F.cross_entropy(logits4, y_d[i : i + 1])
            loss.backward()
            opt.step()
    with torch.no_grad():
        W[verb_idx] = w_sub.detach()
    elapsed = time.perf_counter() - t0
    return 1.0, elapsed


def aggregate(runs: list[dict[str, float]]) -> dict[str, float]:
    keys = ("acc4Way", "accFullVocabTop1", "fullVocabKlDiv", "writeRate", "elapsedSec")
    out: dict[str, float] = {}
    for k in keys:
        vals = [r[k] for r in runs]
        out[k] = round(float(np.mean(vals)), 4)
        if k in ("acc4Way", "accFullVocabTop1"):
            out[k + "Std"] = round(float(np.std(vals)), 4)
    return out


@torch.inference_mode()
def run_live_generation_check(
    model,
    tokenizer,
    w_ff_bf16: torch.Tensor,
    prompts: list[str],
    labels: list[int],
    device: torch.device,
) -> list[dict[str, Any]]:
    picked: list[int] = []
    seen: set[int] = set()
    for idx, lbl in enumerate(labels):
        if lbl not in seen:
            seen.add(lbl)
            picked.append(idx)
        if len(picked) == 4:
            break

    def gen_one(prompt: str, use_ff: bool) -> str:
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=160).to(device)
        handle = None
        if use_ff:
            # Forward hook avoids mutating tied embed_tokens/lm_head weight tensor.
            def hook(_mod, inp, _out):
                return inp[0] @ w_ff_bf16.T
            handle = model.lm_head.register_forward_hook(hook)
        try:
            gen_ids = model.generate(
                **enc,
                max_new_tokens=6,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        finally:
            if handle is not None:
                handle.remove()
        return tokenizer.decode(gen_ids[0, enc["input_ids"].shape[1] :], skip_special_tokens=True)

    return [
        {
            "trueLabel": VERBALIZERS[labels[idx]].strip(),
            "frozenGen": gen_one(prompts[idx], use_ff=False),
            "ffTopkGen": gen_one(prompts[idx], use_ff=True),
        }
        for idx in picked
    ]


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

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model.to(device)
    model.eval()

    W0 = model.lm_head.weight.detach().to(device=device, dtype=torch.float32).contiguous()
    W = W0.clone()

    t0 = time.perf_counter()
    frozen_m = eval_lm_head(W0, W0, h_test, y_test, verb_ids, is_frozen=True)
    frozen_m["writeRate"] = 0.0
    frozen_m["elapsedSec"] = round(time.perf_counter() - t0, 4)

    buckets: dict[str, list[dict[str, float]]] = {
        "FF_TopK_SymBa": [],
        "FF_TopK_Rumsfeld": [],
        "SGD_1Layer_FullVocab": [],
        "Adam_1Layer_4Verbalizer": [],
    }
    best_ff_w_cpu: torch.Tensor | None = None
    best_ff_acc = -1.0

    for seed in SEEDS:
        # 1. FF_TopK_SymBa
        W.copy_(W0)
        wr, el = train_ff_topk(W, h_train, y_train, verb_ids, seed=seed, use_rumsfeld=False)
        m = eval_lm_head(W, W0, h_test, y_test, verb_ids)
        m["writeRate"] = wr
        m["elapsedSec"] = el
        buckets["FF_TopK_SymBa"].append(m)

        # 2. FF_TopK_Rumsfeld
        W.copy_(W0)
        wr, el = train_ff_topk(W, h_train, y_train, verb_ids, seed=seed, use_rumsfeld=True)
        m = eval_lm_head(W, W0, h_test, y_test, verb_ids)
        m["writeRate"] = wr
        m["elapsedSec"] = el
        buckets["FF_TopK_Rumsfeld"].append(m)
        if m["accFullVocabTop1"] > best_ff_acc:
            best_ff_acc = m["accFullVocabTop1"]
            best_ff_w_cpu = W.to(dtype=torch.bfloat16).cpu()

        # 3. SGD_1Layer_FullVocab
        W.copy_(W0)
        wr, el = train_sgd_full_vocab(W, h_train, y_train, verb_ids, seed=seed)
        m = eval_lm_head(W, W0, h_test, y_test, verb_ids)
        m["writeRate"] = wr
        m["elapsedSec"] = el
        buckets["SGD_1Layer_FullVocab"].append(m)

        # 4. Adam_1Layer_4Verbalizer
        W.copy_(W0)
        wr, el = train_adam_4verb(W, h_train, y_train, verb_ids, seed=seed)
        m = eval_lm_head(W, W0, h_test, y_test, verb_ids)
        m["writeRate"] = wr
        m["elapsedSec"] = el
        buckets["Adam_1Layer_4Verbalizer"].append(m)

        print(
            f"seed={seed} | frozen={frozen_m['accFullVocabTop1']:.3f} "
            f"| FF_SymBa={buckets['FF_TopK_SymBa'][-1]['accFullVocabTop1']:.3f} "
            f"| FF_Rums={buckets['FF_TopK_Rumsfeld'][-1]['accFullVocabTop1']:.3f} "
            f"| SGD_Full={buckets['SGD_1Layer_FullVocab'][-1]['accFullVocabTop1']:.3f} "
            f"| Adam_4V={buckets['Adam_1Layer_4Verbalizer'][-1]['accFullVocabTop1']:.3f}",
            flush=True,
        )

    assert best_ff_w_cpu is not None
    del W, W0
    torch.cuda.empty_cache()
    w_ff_bf16 = best_ff_w_cpu.to(device=device, dtype=torch.bfloat16)
    live_gen = run_live_generation_check(model, tokenizer, w_ff_bf16, test_prompts, test_labels_list, device)

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    rows_touched = {
        "ZeroShot_Frozen": 0,
        "FF_TopK_SymBa": 2,
        "FF_TopK_Rumsfeld": 2,
        "SGD_1Layer_FullVocab": int(model.lm_head.weight.shape[0]),
        "Adam_1Layer_4Verbalizer": 4,
    }
    metrics_out: dict[str, dict[str, Any]] = {"ZeroShot_Frozen": frozen_m}
    metrics_out["ZeroShot_Frozen"]["rowsTouchedPerStep"] = 0
    for name, runs in buckets.items():
        agg = aggregate(runs)
        agg["rowsTouchedPerStep"] = rows_touched[name]
        metrics_out[name] = agg

    results = {
        "modelId": MODEL_ID,
        "dataset": "fancyzhx/ag_news",
        "verbalizers": dict(zip(VERBALIZERS, verb_ids)),
        "config": {
            "vocabSize": int(model.lm_head.weight.shape[0]),
            "d_model": int(h_train.shape[1]),
            "topK": TOPK,
            "epochs": EPOCHS,
            "trainSamples": int(h_train.shape[0]),
            "testSamples": int(h_test.shape[0]),
            "seeds": list(SEEDS),
        },
        "metrics": metrics_out,
        "liveGenerationCheck": live_gen,
        "peakVramMb": round(peak_vram_mb, 2),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
