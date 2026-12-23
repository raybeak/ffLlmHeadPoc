# ffLlmHeadPoc

GPU benchmark platform for **Backpropagation-free Forward-Forward (FF) Head** and **Top-K `lm_head` on-the-go learning** on frozen pretrained LLMs (`Qwen/Qwen2.5-1.5B` and `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`).

Companion repository (Pure-NumPy core & analog crossbar co-simulation): [ffAnalogNpu](https://github.com/raybeak/ffAnalogNpu).

---

## Scope

- **Stage 1 (`scripts/exp1RoutingHead.py`)**: Frozen LLM final-token hidden states (`fancyzhx/ag_news`) projected to `D=64`, comparing `FF_S1`, `FF_Rumsfeld_adam`, `FF_Rumsfeld_deepReadout`, and `BP_Adam` under `raw` (native massive outliers) vs `channel_zscore`.
- **Stage 2 (`scripts/exp2SteeringAdapter.py`)**: Low-rank `r=16` (`49,408` params) residual bottleneck steering adapter testing `S3` ES (`1-probe`, `4-probe`) vs `BP_LoRA_Adam` (confirms ES variance wall at `49k` params).
- **Stage 3 / 3-B / 3-C (`scripts/exp3*.py`)**: `Top-K` (`K=32`) contrastive `lm_head` updates touching only **2 rows per sub-step** with zero backprop, progressing from baseline `SymBa` -> Row-Norm Lock + `\n` stop -> Row-Norm Lock + **`EOS` stop** + Rumsfeld Gate.
- **Stage 4 (`scripts/exp4Nemotron4b.py`)**: Cross-architecture replication on `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (Mamba-2 SSM + Attention hybrid, `131,072` vocab, `102.5x` outlier ratio) using `transformers` native `NemotronHModel` pure-PyTorch fallback (`trust_remote_code=False`).
- **Stage 4-B (`scripts/exp4bOnTheGoStream.py`)**: Strict **1-Pass On-the-Go streaming** (`128` samples/phase: clean -> `25%` label noise -> full label swap, `0` epoch repeats, constant `lr`) measuring accuracy, noise stability, `neutralKlDiv`, write rate, and per-sample update latency.

Binary `*.pt` hidden-state caches are generated locally into `cache/` and excluded via `.gitignore`.

---

## Setup

### Prerequisites
- Python `3.11+` (`3.13` tested on Windows 11 with CUDA `13.0`, RTX 5080 Laptop `16 GB VRAM`)
- NVIDIA GPU with `bf16` support (`>= 12 GB VRAM` recommended for `Nemotron-3-Nano-4B`)

### Install

**Linux / macOS (`bash` / `zsh`)**:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers accelerate datasets numpy pytest
```

**Windows (`PowerShell`)**:
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers accelerate datasets numpy pytest
```

*(Blackwell `RTX 50xx` GPUs require `cu128` or newer PyTorch builds, e.g. `torch 2.14.0+cu130`.)*

---

## Running the Benchmarks

All scripts resolve `cache/` and `results/` relative to the repository root automatically.

```bash
python scripts/dryRun.py
python scripts/extractHidden.py
python scripts/exp1RoutingHead.py
python scripts/exp2SteeringAdapter.py
python scripts/exp3TopkLmHead.py
python scripts/exp3bRepetitionFix.py
python scripts/exp3cEosStop.py
python scripts/exp4Nemotron4b.py
python scripts/exp4bOnTheGoStream.py
```

Offline CPU-only integrity test (no GPU or downloads required):
```bash
pytest -q tests/testRepoIntegrity.py
```

---

## Recorded Results Summary (`results/*.json`, 3 seeds `[42, 101, 202]`)

- `stage1_qwen25_1.5b_agnews.json` (`62.6x` outlier):
  - `raw` (`stream_256`): `FF_Rumsfeld_adam` `0.6258` vs `BP_Adam` `0.2625` (collapsed)
  - `channel_zscore` (`stream_256`): `FF_Rumsfeld_deepReadout` `0.7158` (`writeRate 0.9323`) vs `BP_Adam` `0.7050`
- `stage2_qwen25_1.5b_steering.json` (`49,408` params):
  - `S3_1probe` / `S3_4probe` stalled at `0.6900` (`meanDeltaNorm 0.0027-0.0046`) vs `BP_LoRA_Adam` `0.8283` (`fullVocabKlDiv 0.7837`)
- `stage3_qwen25_1.5b_topk_lmhead.json` (`151,936` vocab, `K=32`, 3ep):
  - `FF_TopK_SymBa` (`2` rows): `0.8467` (`KL 3.5950`) ; `FF_TopK_Rumsfeld` (`2` rows): `0.8250` (`KL 2.6884`, `writeRate 0.6608`) vs `Adam_4V` `0.8083` (`KL 25.1344`) and `SGD_Full` `0.7633` (`KL 32.9808`)
- `stage3b_qwen25_1.5b_repfix.json` (Row-Norm Lock vs `+\n` stop):
  - `S3B_A` (norm lock only): `0.8533` (`neutralKlDiv 0.0072`, `5/8` still looped)
  - `S3B_C` (`+\n` stop): `0.8633` (`writeRate 0.5048`, `0/8` label loops, `\n\n` runs, `neutralKlDiv 0.4904`)
- `stage3c_qwen25_1.5b_eos.json` (Row-Norm Lock + `EOS` stop, all 3 gates passed):
  - `S3C_EOS_Rumsfeld`: `0.8667` (`writeRate 0.5290`, `repeat 0/8`, `EOS 8/8`, `neutralKlDiv 0.0562`)
  - `S3C_EOS_Light_Rumsfeld`: `0.8533` (`neutralKlDiv 0.0346`)
- `stage4_nemotron3_nano_4b.json` (Mamba-2 Hybrid, `102.5x` outlier, `131,072` vocab):
  - Stage 1 `zscore` (`stream_128`): `FF_Rumsfeld_deepReadout` `0.7583` (`writeRate 0.8880`) vs `BP_Adam` `0.6633`
  - Stage 3-C `S3C_EOS_Rumsfeld`: `0.8650` (vs frozen `0.4000`, `writeRate 0.5032`, `neutralKlDiv 0.0093`, `8/8` exact EOS, `3/3` identical neutral generation)
- `stage4b_nemotron_onthego.json` (1-pass stream, `128` samples/phase, constant `lr`):
  - `S3C_OnTheGo_Rumsfeld`: `phase1 0.5767`, `postNoise 0.5700` (`-0.67%p`), `uuSwap 0.4117`, `p3NeutralKl 0.0061`
  - `Adam_1Layer_4Verbalizer`: `phase1 0.6650`, `postNoise 0.5383` (`-12.67%p`), `uuSwap 0.7383`, `p3NeutralKl 2.4364` (`400x` drift)
