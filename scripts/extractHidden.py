"""Extract final-token hidden states from Qwen/Qwen2.5-1.5B on stratified ag_news splits."""

from __future__ import annotations

import json
from pathlib import Path
import time

from datasets import load_dataset
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B"
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "cache" / "qwen25_1.5b_agnews.pt"
TRAIN_PER_CLASS = 250
TEST_PER_CLASS = 100
MAX_LENGTH = 128
BATCH_SIZE = 32


def stratified_take(ds, per_class: int, num_classes: int = 4, seed: int = 42) -> tuple[list[str], list[int]]:
    rng = torch.Generator().manual_seed(seed)
    buckets: dict[int, list[str]] = {c: [] for c in range(num_classes)}
    perm = torch.randperm(len(ds), generator=rng).tolist()
    for idx in perm:
        row = ds[idx]
        lbl = int(row["label"])
        if len(buckets[lbl]) < per_class:
            buckets[lbl].append(str(row["text"]))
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
def extract_split(model, tokenizer, texts: list[str], device: torch.device) -> torch.Tensor:
    feats: list[torch.Tensor] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
        ).to(device)
        out = model(**enc)
        # Left padding guarantees index -1 is the last non-pad content token.
        last_h = out.last_hidden_state[:, -1, :].to(dtype=torch.float32).cpu()
        feats.append(last_h)
    return torch.cat(feats, dim=0)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA is required"
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    print(f"Loading dataset fancyzhx/ag_news...", flush=True)
    ds = load_dataset("fancyzhx/ag_news")
    train_texts, train_labels = stratified_take(ds["train"], TRAIN_PER_CLASS, seed=42)
    test_texts, test_labels = stratified_take(ds["test"], TEST_PER_CLASS, seed=9042)

    print(f"Loading {MODEL_ID} in bf16...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModel.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model.to(device)
    model.eval()

    print(f"Extracting train ({len(train_texts)}) and test ({len(test_texts)})...", flush=True)
    train_x = extract_split(model, tokenizer, train_texts, device)
    test_x = extract_split(model, tokenizer, test_texts, device)
    train_y = torch.tensor(train_labels, dtype=torch.int64)
    test_y = torch.tensor(test_labels, dtype=torch.int64)

    ch_abs_mean = train_x.abs().mean(dim=0)
    max_val = float(ch_abs_mean.max().item())
    med_val = float(ch_abs_mean.median().item())
    top3_vals, top3_idx = torch.topk(ch_abs_mean, k=3)
    extract_sec = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    meta = {
        "modelId": MODEL_ID,
        "dataset": "ag_news",
        "d_model": int(train_x.shape[1]),
        "trainSamples": int(train_x.shape[0]),
        "testSamples": int(test_x.shape[0]),
        "maxLength": MAX_LENGTH,
        "maxChannelAbsMean": round(max_val, 4),
        "medianChannelAbsMean": round(med_val, 4),
        "outlierRatio": round(max_val / max(med_val, 1e-8), 2),
        "top3OutlierChannels": [
            {"channel": int(idx.item()), "absMean": round(float(val.item()), 4)}
            for val, idx in zip(top3_vals, top3_idx)
        ],
        "extractSec": round(extract_sec, 2),
        "peakVramMb": round(peak_vram_mb, 2),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "train_x": train_x,
            "train_y": train_y,
            "test_x": test_x,
            "test_y": test_y,
            "meta": meta,
        },
        OUT_PATH,
    )
    print(json.dumps({"saved": str(OUT_PATH), "meta": meta}, indent=2), flush=True)


if __name__ == "__main__":
    main()
