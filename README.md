[English](README.md) | [한국어](README.ko.md)

# ffLlmHeadPoc

GPU and **Zero-GPU Intel AI Boost NPU (OpenVINO)** benchmark platform for **Backpropagation-free Forward-Forward (FF) Head** and **Top-K `lm_head` on-the-go learning** on frozen pretrained LLMs (`Qwen/Qwen2.5-1.5B` and `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`).

Companion repository (Pure-NumPy core & analog crossbar co-simulation): [ffAnalogNpu](https://github.com/raybeak/ffAnalogNpu).

---

## Scope

- **Stage 1 (`scripts/exp1RoutingHead.py`)**: Frozen LLM final-token hidden states (`fancyzhx/ag_news`) projected to `D=64`, comparing `FF_S1`, `FF_Rumsfeld_adam`, `FF_Rumsfeld_deepReadout`, and `BP_Adam` under `raw` (native massive outliers) vs `channel_zscore`.
- **Stage 2 (`scripts/exp2SteeringAdapter.py`)**: Low-rank `r=16` (`49,408` params) residual bottleneck steering adapter testing `S3` ES (`1-probe`, `4-probe`) vs `BP_LoRA_Adam` (confirms ES variance wall at `49k` params).
- **Stage 3 / 3-B / 3-C (`scripts/exp3*.py`)**: `Top-K` (`K=32`) contrastive `lm_head` updates touching only **2 rows per sub-step** with zero backprop, progressing from baseline `SymBa` -> Row-Norm Lock + `\n` stop -> Row-Norm Lock + **`EOS` stop** + Rumsfeld Gate.
- **Stage 4 (`scripts/exp4Nemotron4b.py`)**: Cross-architecture replication on `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (Mamba-2 SSM + Attention hybrid, `131,072` vocab, `102.5x` outlier ratio) using `transformers` native `NemotronHModel` pure-PyTorch fallback (`trust_remote_code=False`).
- **Stage 4-B (`scripts/exp4bOnTheGoStream.py`)**: Strict **1-Pass On-the-Go streaming** (`128` samples/phase: clean -> `25%` label noise -> full label swap, `0` epoch repeats, constant `lr`) measuring accuracy, noise stability, `neutralKlDiv`, write rate, and per-sample update latency.
- **Zero-GPU Intel AI Boost NPU (`scripts/expNpuZeroGpu.py`, `expNpuZeroGpuLlm.py`, `expNpuStage1To3.py`)**: OpenVINO FP16 IR static-shape (`[1, 64]`) NPU inference (`dGPU = 0 B`) feeding Pure-NumPy CPU `FfHeadRumsfeld`, CPU low-rank `r=16` adapter, and CPU `151,936`-vocab Top-K `lm_head` + live greedy autoregressive generation (uses `{"NPU_USE_NPUW": "YES", "NPUW_F16IC": "NO"}` to avoid Qwen2.5 `f32 != f16` subgraph boundary errors).

Binary `*.pt` hidden-state caches (`cache/`) and OpenVINO IR/blob caches (`ovCache/`) are generated locally and excluded via `.gitignore`.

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
# Optional for Zero-GPU Intel AI Boost NPU benchmarks:
pip install openvino
```

**Windows (`PowerShell`)**:
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers accelerate datasets numpy pytest
# Optional for Zero-GPU Intel AI Boost NPU benchmarks:
pip install openvino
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
# Zero-GPU Intel AI Boost NPU (OpenVINO):
python scripts/expNpuZeroGpu.py
python scripts/expNpuZeroGpuLlm.py
python scripts/expNpuStage1To3.py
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
- `npu_zerogpu_minilm_agnews.json` (Zero-GPU Intel AI Boost NPU, `all-MiniLM-L6-v2`, `seqLen=64`, `dGPU=0 B`):
  - `npuCompileSec 2.93s`, `npuEmbedMs 4.724 ms` vs `cpuEmbedMs 2.809 ms` (`cosSim 0.999998`), `ffUpdateMs 0.2768 ms`, `endToEndNpuFfMs 5.001 ms` (`~200 Hz`)
  - 1-pass CPU Pure-NumPy (`phaseLen=128`): `FF_Rumsfeld_deepReadout 0.5667`, `FF_Rumsfeld_adam 0.5650` (`writeRate 0.9366`) vs `BP_Adam_CPU 0.5917`
- `npu_zerogpu_llm_agnews.json` (Zero-GPU Intel AI Boost NPU, `Qwen/Qwen2.5-1.5B` FP16 IR `3087.43 MB`, `seqLen=64`, `dGPU=0 B`):
  - NPU shared pool `17,179,869,184 B` (`16.00 GiB` / `17.18 GB`); allocated `3,179,409,408 B` (`2.96 GiB` / `3.18 GB`, `18.5%`)
  - `npuCompileSec 43.06s` (first compile), `npuPrefillMs 87.688 ms` vs `cpuPrefillMs 289.672 ms` (**`3.30x` faster on NPU**), `cosSim 0.994821`, `outlierRatio 118.02x`, `e2eMs 87.859 ms` (`~11.4 Hz`)
  - Stage 1 `raw`: `FF_Rumsfeld_adam 0.3933` vs `BP_Adam 0.3267`; `channel_zscore`: `FF_Rumsfeld_adam 0.5333` (`uuSwap 0.4850`, `writeRate 0.9818`) vs `BP_Adam 0.4750`
- `npu_stage1to3_qwen15b.json` (Zero-GPU Stage 1~3-C suite, `Qwen/Qwen2.5-1.5B`, cached NPU compile `6.11s`, total `384.46s`, `dGPU=0 B`):
  - **Stage 1** (`phaseLen=128`, `outlier 118.02x`): `raw` `FF_Rumsfeld_adam 0.3933` vs `BP_Adam 0.3267`; `channel_zscore` `FF_Rumsfeld_adam 0.5333` / `deepReadout 0.5250` vs `BP_Adam 0.4750` (`writeRate 0.9792-0.9818`)
  - **Stage 2** (`r=16`, `49,408` params): `ZeroShot_Frozen 0.6500`; `S3_1probe / S3_4probe 0.6500` (`meanDeltaNorm 0.0046 / 0.0029`, ES variance wall reproduced); `BP_LoRA_Adam 0.8617` (`fullVocabKlDiv 0.6815`, `0.96s`)
  - **Stage 3-C** (`151,936` vocab, `K=32`, `epochs=3`, CPU): `ZeroShot_Frozen 0.6450`; `S3C_EOS_SymBa 0.8650` (`nKL 0.2131`, `31.98s`); `S3C_EOS_Rumsfeld 0.8417` (`writeRate 0.6533`, `nKL 0.0657`, `26.59s`, `repeat 0/8`, `EOS 8/8`, live gen `223 ms` vs frozen `646 ms` = `2.9x` faster; facts `3/3` preserved with `1/3` exact string match due to early EOS after `" Paris"`/`" moon"`)

---

## Intel AI Boost NPU (Zero-GPU) vs RTX 5080 (BF16 CUDA) — `Qwen/Qwen2.5-1.5B`

- **Precision / graph**; OpenVINO FP16 IR (`NPUW_F16IC=NO`, static `[1, 64]`); PyTorch CUDA BF16 (dynamic `batch=16-32`, `maxLen=128-160`)
- **Memory**; NPU `3.18 GB / 17.18 GB` (`18.5%`), dGPU **`0 B`**; dGPU VRAM `3.47-5.21 GB`
- **Extraction throughput**; `1,616` samples in `165.65s` (`102.5 ms`/sample, pure prefill `87.7 ms`); `1,400` samples in `45.95s` (`32.8 ms`/sample, `~3.1x` faster)
- **Stage 1 (`raw` / `zscore`)**; NPU (`p=128`) `FF 0.3933 / 0.5333` vs `BP 0.3267 / 0.4750`; RTX 5080 (`p=256`) `FF 0.6258 / 0.7158` vs `BP 0.2625 / 0.7050` (`FF > BP` reproduced)
- **Stage 2 (`r=16`, `49k`)**; NPU `S3_4p 0.6500` (`deltaNorm 0.0029`) / `BP_LoRA 0.8617` (`0.96s`); RTX 5080 `S3_4p 0.6900` (`deltaNorm 0.0027`) / `BP_LoRA 0.8283` (`1.25s`)
- **Stage 3-C (`Rumsfeld`)**; NPU (`ep=3`, CPU) `0.8417` (`w=0.6533`, `nKL 0.0657`, `26.59s`, `EOS 8/8`); RTX 5080 (`ep=5`, GPU) `0.8667` (`w=0.5290`, `nKL 0.0562`, `4.99s`, `EOS 8/8`)
- **Takeaway**; Same algorithmic behavior across both backends. Use **RTX 5080** for batched offline extraction (`~3.1x`), multi-epoch `151k lm_head` training (`~8.9x`/step), long context, and `4B+` models; use **Intel NPU + CPU** for always-on low-power `batch=1` online loops with `dGPU = 0 B` (NPU prefill beats CPU by `3.30x` on `1.5B`).
