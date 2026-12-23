"""Stage 2: Low-rank (r=16) S3 Steering/Reward Adapter vs BP_LoRA_Adam on Qwen/Qwen2.5-1.5B."""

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

MODEL_ID = "Qwen/Qwen2.5-1.5B"
REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = REPO_ROOT / "cache" / "qwen25_1.5b_stage2_prompts.pt"
OUT_PATH = REPO_ROOT / "results" / "stage2_qwen25_1.5b_steering.json"
VERBALIZERS = [" World", " Sports", " Business", " Tech"]
SEEDS = (42, 101, 202)
TRAIN_PER_CLASS = 100
TEST_PER_CLASS = 50
STEPS = 200
BATCH_SIZE = 16
RANK = 16
MAX_LENGTH = 160


def l2_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / torch.clamp(torch.linalg.norm(x, dim=-1, keepdim=True), min=eps)


def stratified_prompts(ds, per_class: int, num_classes: int = 4, seed: int = 42) -> tuple[list[str], list[int]]:
    rng = torch.Generator().manual_seed(seed)
    buckets: dict[int, list[str]] = {c: [] for c in range(num_classes)}
    perm = torch.randperm(len(ds), generator=rng).tolist()
    for idx in perm:
        row = ds[idx]
        lbl = int(row["label"])
        if len(buckets[lbl]) < per_class:
            txt = str(row["text"])[:240]
            prompt = f"News: {txt}\nCategory (World, Sports, Business, Tech):"
            buckets[lbl].append(prompt)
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
        # Qwen2Model applies model.norm at the end, yielding exact lm_head input.
        out = model.model(**enc)
        h_last = out.last_hidden_state[:, -1, :].to(dtype=torch.float32).cpu()
        feats.append(h_last)
    return torch.cat(feats, dim=0)


class LowRankSteeringAdapter(nn.Module):
    """2-layer residual bottleneck adapter: delta_h = B(ReLU(M(ReLU(A(l2_norm(h))))))."""

    def __init__(self, d_model: int = 1536, rank: int = 16, seed: int = 42) -> None:
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.A = nn.Parameter(torch.randn(rank, d_model, generator=g) * (1.0 / math.sqrt(d_model)))
        self.M = nn.Parameter(torch.randn(rank, rank, generator=g) * (1.0 / math.sqrt(rank)))
        self.B = nn.Parameter(torch.zeros(d_model, rank))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = F.relu(l2_norm(h) @ self.A.T)
        z = F.relu(z @ self.M.T)
        return z @ self.B.T

    def clone_state(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.state_dict().items()}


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
    verb_idx = torch.tensor(verb_ids, device=h_test.device, dtype=torch.long)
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
            delta_norm_sum += 0.0
        else:
            dh = adapter(hb)
            delta_norm_sum += float(dh.norm(dim=-1).sum().item())
            logits_steered = (hb + dh) @ lm_head_w.T

        v_logits = logits_steered[:, verb_idx]
        preds = v_logits.argmax(dim=-1)
        correct += int((preds == yb).sum().item())

        for row_idx in range(v_logits.shape[0]):
            t_cls = int(yb[row_idx].item())
            t_val = float(v_logits[row_idx, t_cls].item())
            row_masked = v_logits[row_idx].clone()
            row_masked[t_cls] = -1e9
            margin_sum += t_val - float(row_masked.max().item())

        if adapter is not None:
            log_p_frozen = F.log_softmax(logits_frozen, dim=-1)
            log_p_steered = F.log_softmax(logits_steered, dim=-1)
            p_frozen = log_p_frozen.exp()
            kl = (p_frozen * (log_p_frozen - log_p_steered)).sum(dim=-1)
            kl_sum += float(kl.sum().item())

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
    device = h_train.device
    d_model = h_train.shape[1]
    adapter = LowRankSteeringAdapter(d_model=d_model, rank=RANK, seed=seed).to(device)
    params = [adapter.A, adapter.M, adapter.B]
    moms = [torch.zeros_like(p) for p in params]
    batch_rng = torch.Generator(device="cpu").manual_seed(seed + 111)
    es_rng = torch.Generator(device=device).manual_seed(seed + 777)
    n_train = h_train.shape[0]
    t0 = time.perf_counter()

    for step in range(STEPS):
        progress = step / max(STEPS - 1, 1)
        sigma = sigma_end + 0.5 * (sigma_start - sigma_end) * (1.0 + math.cos(math.pi * progress))

        idx = torch.randint(0, n_train, (BATCH_SIZE,), generator=batch_rng).to(device)
        hb = h_train[idx]
        yb = y_train[idx]
        h_base_norm = l2_norm(hb)

        grads = [torch.zeros_like(p) for p in params]
        for _ in range(num_probes):
            eps_list = [torch.randn(p.shape, generator=es_rng, device=device, dtype=p.dtype) for p in params]

            # +sigma probe
            Ap, Mp, Bp = params[0] + sigma * eps_list[0], params[1] + sigma * eps_list[1], params[2] + sigma * eps_list[2]
            dh_p = F.relu(F.relu(h_base_norm @ Ap.T) @ Mp.T) @ Bp.T
            lp_p = F.log_softmax((hb + dh_p) @ w_verb.T, dim=-1)
            r_pos = float((lp_p.gather(1, yb.unsqueeze(1)).squeeze(1) - 0.05 * dh_p.norm(dim=-1)).mean().item())

            # -sigma probe
            An, Mn, Bn = params[0] - sigma * eps_list[0], params[1] - sigma * eps_list[1], params[2] - sigma * eps_list[2]
            dh_n = F.relu(F.relu(h_base_norm @ An.T) @ Mn.T) @ Bn.T
            lp_n = F.log_softmax((hb + dh_n) @ w_verb.T, dim=-1)
            r_neg = float((lp_n.gather(1, yb.unsqueeze(1)).squeeze(1) - 0.05 * dh_n.norm(dim=-1)).mean().item())

            coeff = (r_pos - r_neg) / (2.0 * max(sigma, 1e-6) * num_probes)
            for j in range(len(params)):
                grads[j].add_(eps_list[j], alpha=coeff)

        # Clip combined gradient norm for ES stability and apply momentum ascent
        total_sq = sum(float((g * g).sum().item()) for g in grads)
        total_norm = math.sqrt(max(total_sq, 1e-12))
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
    device = h_train.device
    d_model = h_train.shape[1]
    adapter = LowRankSteeringAdapter(d_model=d_model, rank=RANK, seed=seed).to(device)
    opt = torch.optim.Adam(adapter.parameters(), lr=lr)
    batch_rng = torch.Generator(device="cpu").manual_seed(seed + 111)
    n_train = h_train.shape[0]
    t0 = time.perf_counter()

    for _ in range(STEPS):
        idx = torch.randint(0, n_train, (BATCH_SIZE,), generator=batch_rng).to(device)
        hb = h_train[idx]
        yb = y_train[idx]
        opt.zero_grad()
        dh = adapter(hb)
        logits_4 = (hb + dh) @ w_verb.T
        loss = F.cross_entropy(logits_4, yb)
        loss.backward()
        opt.step()

    return adapter, time.perf_counter() - t0


def aggregate(runs: list[dict[str, float]]) -> dict[str, float]:
    keys = ("acc", "margin", "fullVocabKlDiv", "meanDeltaNorm", "elapsedSec")
    out: dict[str, float] = {}
    for k in keys:
        vals = [r[k] for r in runs]
        out[k] = round(float(np.mean(vals)), 4)
        if k in ("acc", "margin"):
            out[k + "Std"] = round(float(np.std(vals)), 4)
    return out


@torch.inference_mode()
def run_live_generation_check(
    model,
    tokenizer,
    adapter: LowRankSteeringAdapter,
    prompts: list[str],
    labels: list[int],
    device: torch.device,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    # Select first sample of each of the 4 classes
    picked: list[int] = []
    seen: set[int] = set()
    for idx, lbl in enumerate(labels):
        if lbl not in seen:
            seen.add(lbl)
            picked.append(idx)
        if len(picked) == 4:
            break

    def gen_one(prompt: str, use_adapter: bool) -> str:
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(device)
        handle = None
        if use_adapter:
            def hook(_mod, _inp, out):
                out_f = out.float()
                dh = adapter(out_f)
                return (out_f + dh).to(out.dtype)
            handle = model.model.norm.register_forward_hook(hook)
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
        new_ids = gen_ids[0, enc["input_ids"].shape[1] :]
        return tokenizer.decode(new_ids, skip_special_tokens=True)

    for idx in picked:
        p = prompts[idx]
        lbl = labels[idx]
        checks.append(
            {
                "trueLabel": VERBALIZERS[lbl].strip(),
                "frozenGen": gen_one(p, use_adapter=False),
                "s3SteeredGen": gen_one(p, use_adapter=True),
            }
        )
    return checks


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    print(f"Loading {MODEL_ID} in bf16...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    verb_ids: list[int] = []
    for v in VERBALIZERS:
        ids = tokenizer.encode(v, add_special_tokens=False)
        assert len(ids) == 1, f"Verbalizer {v!r} is not single-token: {ids}"
        verb_ids.append(ids[0])
    print(f"Verified single-token verbalizers: {dict(zip(VERBALIZERS, verb_ids))}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model.to(device)
    model.eval()

    if CACHE_PATH.exists():
        print(f"Loading cached post-norm hidden states from {CACHE_PATH}...", flush=True)
        cache = torch.load(CACHE_PATH, weights_only=False)
        train_h_cpu = cache["train_h"]
        train_y_cpu = cache["train_y"]
        test_h_cpu = cache["test_h"]
        test_y_cpu = cache["test_y"]
        test_prompts = cache["test_prompts"]
        test_labels_list = cache["test_labels_list"]
    else:
        print("Loading fancyzhx/ag_news and extracting post-norm hidden states...", flush=True)
        ds = load_dataset("fancyzhx/ag_news")
        train_prompts, train_labels_list = stratified_prompts(ds["train"], TRAIN_PER_CLASS, seed=42)
        test_prompts, test_labels_list = stratified_prompts(ds["test"], TEST_PER_CLASS, seed=9042)
        t_ext = time.perf_counter()
        train_h_cpu = extract_post_norm_hidden(model, tokenizer, train_prompts, device)
        test_h_cpu = extract_post_norm_hidden(model, tokenizer, test_prompts, device)
        train_y_cpu = torch.tensor(train_labels_list, dtype=torch.long)
        test_y_cpu = torch.tensor(test_labels_list, dtype=torch.long)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "train_h": train_h_cpu,
                "train_y": train_y_cpu,
                "test_h": test_h_cpu,
                "test_y": test_y_cpu,
                "test_prompts": test_prompts,
                "test_labels_list": test_labels_list,
            },
            CACHE_PATH,
        )
        print(f"Extracted and cached in {time.perf_counter() - t_ext:.2f}s", flush=True)

    h_train = train_h_cpu.to(device=device, dtype=torch.float32)
    y_train = train_y_cpu.to(device=device, dtype=torch.long)
    h_test = test_h_cpu.to(device=device, dtype=torch.float32)
    y_test = test_y_cpu.to(device=device, dtype=torch.long)

    lm_head_w = model.lm_head.weight.detach().to(device=device, dtype=torch.float32)
    w_verb = lm_head_w[torch.tensor(verb_ids, device=device, dtype=torch.long)].contiguous()

    # Zero-shot frozen baseline
    t0 = time.perf_counter()
    frozen_metrics = eval_adapter(None, h_test, y_test, lm_head_w, verb_ids)
    frozen_metrics["elapsedSec"] = round(time.perf_counter() - t0, 4)

    runs_s3_1: list[dict[str, float]] = []
    runs_s3_4: list[dict[str, float]] = []
    runs_bp: list[dict[str, float]] = []
    best_s3_4_adapter: LowRankSteeringAdapter | None = None
    best_s3_4_acc = -1.0

    for seed in SEEDS:
        a1, e1 = train_s3_es(h_train, y_train, w_verb, num_probes=1, seed=seed)
        m1 = eval_adapter(a1, h_test, y_test, lm_head_w, verb_ids)
        m1["elapsedSec"] = e1
        runs_s3_1.append(m1)

        a4, e4 = train_s3_es(h_train, y_train, w_verb, num_probes=4, seed=seed)
        m4 = eval_adapter(a4, h_test, y_test, lm_head_w, verb_ids)
        m4["elapsedSec"] = e4
        runs_s3_4.append(m4)
        if m4["acc"] > best_s3_4_acc:
            best_s3_4_acc = m4["acc"]
            best_s3_4_adapter = a4

        abp, ebp = train_bp_lora(h_train, y_train, w_verb, seed=seed)
        mbp = eval_adapter(abp, h_test, y_test, lm_head_w, verb_ids)
        mbp["elapsedSec"] = ebp
        runs_bp.append(mbp)
        print(
            f"seed={seed} | frozen={frozen_metrics['acc']:.3f} | S3_1p={m1['acc']:.3f} "
            f"| S3_4p={m4['acc']:.3f} | BP_LoRA={mbp['acc']:.3f}",
            flush=True,
        )

    assert best_s3_4_adapter is not None
    live_gen = run_live_generation_check(
        model, tokenizer, best_s3_4_adapter, test_prompts, test_labels_list, device
    )

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    trainable_params = sum(p.numel() for p in best_s3_4_adapter.parameters())
    results = {
        "modelId": MODEL_ID,
        "dataset": "fancyzhx/ag_news",
        "verbalizers": dict(zip(VERBALIZERS, verb_ids)),
        "adapterConfig": {
            "rank": RANK,
            "d_model": int(h_train.shape[1]),
            "vocabSize": int(lm_head_w.shape[0]),
            "trainableParams": trainable_params,
            "steps": STEPS,
            "batchSize": BATCH_SIZE,
            "seeds": list(SEEDS),
        },
        "metrics": {
            "ZeroShot_Frozen": frozen_metrics,
            "S3_1probe": aggregate(runs_s3_1),
            "S3_4probe": aggregate(runs_s3_4),
            "BP_LoRA_Adam": aggregate(runs_bp),
        },
        "liveGenerationCheck": live_gen,
        "peakVramMb": round(peak_vram_mb, 2),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
