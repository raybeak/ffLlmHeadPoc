[English](README.md) | [한국어](README.ko.md)

# ffLlmHeadPoc

고정된 사전학습 LLM (`Qwen/Qwen2.5-1.5B`, `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`) 위에서 **역전파 없는 Forward-Forward (FF) Head**와 **Top-K `lm_head` on-the-go learning**을 검증하는 GPU 및 **Zero-GPU Intel AI Boost NPU (OpenVINO)** 벤치마크 플랫폼입니다.

연관 저장소 (Pure-NumPy 코어 및 analog crossbar co-simulation): [ffAnalogNpu](https://github.com/raybeak/ffAnalogNpu).

---

## 범위

- **Stage 1 (`scripts/exp1RoutingHead.py`)**: 고정 LLM 최종 토큰 hidden state (`fancyzhx/ag_news`)를 `D=64`로 투영해 `raw` (대형 outlier 채널 포함) vs `channel_zscore` 조건에서 `FF_S1`, `FF_Rumsfeld_adam`, `FF_Rumsfeld_deepReadout`, `BP_Adam`을 비교합니다.
- **Stage 2 (`scripts/exp2SteeringAdapter.py`)**: Low-rank `r=16` (`49,408` params) residual bottleneck steering adapter에서 `S3` ES (`1-probe`, `4-probe`) vs `BP_LoRA_Adam`을 테스트합니다 (`49k` 파라미터에서의 ES 분산 벽 확인).
- **Stage 3 / 3-B / 3-C (`scripts/exp3*.py`)**: 역전파 없이 스텝당 **2개 행만** 갱신하는 `Top-K` (`K=32`) 대조 `lm_head` 학습으로, 기본 `SymBa` → Row-Norm Lock + `\n` stop → Row-Norm Lock + **`EOS` stop** + Rumsfeld Gate 순서로 발전시켰습니다.
- **Stage 4 (`scripts/exp4Nemotron4b.py`)**: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (Mamba-2 SSM + Attention hybrid, `131,072` vocab, `102.5x` outlier ratio) 교차 아키텍처 재현 (`transformers` 내장 `NemotronHModel` pure-PyTorch fallback, `trust_remote_code=False`).
- **Stage 4-B (`scripts/exp4bOnTheGoStream.py`)**: 엄격한 **1-Pass On-the-Go 스트림** (phase당 `128`샘플: 정상 → `25%` 라벨 노이즈 → 전체 라벨 스왑, 에폭 반복 `0`, 고정 `lr`)에서 정확도, 노이즈 내성, `neutralKlDiv`, write rate, 샘플당 업데이트 지연을 측정합니다.
- **Zero-GPU Intel AI Boost NPU (`scripts/expNpuZeroGpu.py`, `expNpuZeroGpuLlm.py`, `expNpuStage1To3.py`)**: OpenVINO FP16 IR static shape (`[1, 64]`) NPU 추론 (`dGPU = 0 B`)으로 Pure-NumPy CPU `FfHeadRumsfeld`, CPU low-rank `r=16` adapter, CPU `151,936`-vocab Top-K `lm_head` 및 live greedy autoregressive generation을 구동합니다 (Qwen2.5 `f32 != f16` 서브그래프 경계 오류 회피를 위해 `{"NPU_USE_NPUW": "YES", "NPUW_F16IC": "NO"}` 사용).

바이너리 `*.pt` hidden-state 캐시(`cache/`) 및 OpenVINO IR/blob 캐시(`ovCache/`)는 로컬에서 생성되며 `.gitignore`로 제외됩니다.

---

## 설치

### 요구 사항
- Python `3.11+` (Windows 11, CUDA `13.0`, RTX 5080 Laptop `16 GB VRAM` 및 `Intel(R) AI Boost` NPU 환경에서 `3.13` 검증)
- `bf16` 지원 NVIDIA GPU (`Nemotron-3-Nano-4B` 실행 시 `>= 12 GB VRAM` 권장)

### 패키지 설치

**Linux / macOS (`bash` / `zsh`)**:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers accelerate datasets numpy pytest
# Zero-GPU Intel AI Boost NPU 벤치마크용 선택 설치:
pip install openvino
```

**Windows (`PowerShell`)**:
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers accelerate datasets numpy pytest
# Zero-GPU Intel AI Boost NPU 벤치마크용 선택 설치:
pip install openvino
```

*(Blackwell `RTX 50xx` GPU는 `cu128` 이상 PyTorch 빌드가 필요합니다. 예: `torch 2.14.0+cu130`.)*

---

## 벤치마크 실행

모든 스크립트는 저장소 루트 기준으로 `cache/`, `ovCache/`, `results/` 경로를 자동 해석합니다.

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

오프라인 CPU 전용 무결성 테스트 (GPU 및 다운로드 불필요):
```bash
pytest -q tests/testRepoIntegrity.py
```

---

## 기록된 결과 요약 (`results/*.json`, 3 seeds `[42, 101, 202]`)

- `stage1_qwen25_1.5b_agnews.json` (`62.6x` outlier):
  - `raw` (`stream_256`): `FF_Rumsfeld_adam` `0.6258` vs `BP_Adam` `0.2625` (붕괴)
  - `channel_zscore` (`stream_256`): `FF_Rumsfeld_deepReadout` `0.7158` (`writeRate 0.9323`) vs `BP_Adam` `0.7050`
- `stage2_qwen25_1.5b_steering.json` (`49,408` params):
  - `S3_1probe` / `S3_4probe` 모두 `0.6900` 정체 (`meanDeltaNorm 0.0027-0.0046`) vs `BP_LoRA_Adam` `0.8283` (`fullVocabKlDiv 0.7837`)
- `stage3_qwen25_1.5b_topk_lmhead.json` (`151,936` vocab, `K=32`, 3ep):
  - `FF_TopK_SymBa` (`2`행): `0.8467` (`KL 3.5950`) ; `FF_TopK_Rumsfeld` (`2`행): `0.8250` (`KL 2.6884`, `writeRate 0.6608`) vs `Adam_4V` `0.8083` (`KL 25.1344`), `SGD_Full` `0.7633` (`KL 32.9808`)
- `stage3b_qwen25_1.5b_repfix.json` (Row-Norm Lock vs `+\n` stop):
  - `S3B_A` (norm lock 단독): `0.8533` (`neutralKlDiv 0.0072`, `5/8` 반복 잔존)
  - `S3B_C` (`+\n` stop): `0.8633` (`writeRate 0.5048`, 라벨 반복 `0/8`, `\n\n` 연속 출력, `neutralKlDiv 0.4904`)
- `stage3c_qwen25_1.5b_eos.json` (Row-Norm Lock + `EOS` stop, 3대 Gate 통과):
  - `S3C_EOS_Rumsfeld`: `0.8667` (`writeRate 0.5290`, `repeat 0/8`, `EOS 8/8`, `neutralKlDiv 0.0562`)
  - `S3C_EOS_Light_Rumsfeld`: `0.8533` (`neutralKlDiv 0.0346`)
- `stage4_nemotron3_nano_4b.json` (Mamba-2 Hybrid, `102.5x` outlier, `131,072` vocab):
  - Stage 1 `zscore` (`stream_128`): `FF_Rumsfeld_deepReadout` `0.7583` (`writeRate 0.8880`) vs `BP_Adam` `0.6633`
  - Stage 3-C `S3C_EOS_Rumsfeld`: `0.8650` (frozen `0.4000` 대비, `writeRate 0.5032`, `neutralKlDiv 0.0093`, `8/8` 정확 EOS 정지, 중립 문장 `3/3` 완전 동일)
- `stage4b_nemotron_onthego.json` (1-pass 스트림, phase당 `128`샘플, 고정 `lr`):
  - `S3C_OnTheGo_Rumsfeld`: `phase1 0.5767`, `postNoise 0.5700` (`-0.67%p`), `uuSwap 0.4117`, `p3NeutralKl 0.0061`
  - `Adam_1Layer_4Verbalizer`: `phase1 0.6650`, `postNoise 0.5383` (`-12.67%p`), `uuSwap 0.7383`, `p3NeutralKl 2.4364` (`400x` drift)
- `npu_zerogpu_minilm_agnews.json` (Zero-GPU Intel AI Boost NPU, `all-MiniLM-L6-v2`, `seqLen=64`, `dGPU=0 B`):
  - `npuCompileSec 2.93s`, `npuEmbedMs 4.724 ms` vs `cpuEmbedMs 2.809 ms` (`cosSim 0.999998`), `ffUpdateMs 0.2768 ms`, `endToEndNpuFfMs 5.001 ms` (`~200 Hz`)
  - 1-pass CPU Pure-NumPy (`phaseLen=128`): `FF_Rumsfeld_deepReadout 0.5667`, `FF_Rumsfeld_adam 0.5650` (`writeRate 0.9366`) vs `BP_Adam_CPU 0.5917`
- `npu_zerogpu_llm_agnews.json` (Zero-GPU Intel AI Boost NPU, `Qwen/Qwen2.5-1.5B` FP16 IR `3087.43 MB`, `seqLen=64`, `dGPU=0 B`):
  - NPU 공유 메모리 풀 `17,179,869,184 B` (`16.00 GiB` / `17.18 GB`); 할당량 `3,179,409,408 B` (`2.96 GiB` / `3.18 GB`, `18.5%`)
  - `npuCompileSec 43.06s` (최초 컴파일), `npuPrefillMs 87.688 ms` vs `cpuPrefillMs 289.672 ms` (**NPU가 `3.30x` 빠름**), `cosSim 0.994821`, `outlierRatio 118.02x`, `e2eMs 87.859 ms` (`~11.4 Hz`)
  - Stage 1 `raw`: `FF_Rumsfeld_adam 0.3933` vs `BP_Adam 0.3267`; `channel_zscore`: `FF_Rumsfeld_adam 0.5333` (`uuSwap 0.4850`, `writeRate 0.9818`) vs `BP_Adam 0.4750`
- `npu_stage1to3_qwen15b.json` (Zero-GPU Stage 1~3-C 통합, `Qwen/Qwen2.5-1.5B`, NPU 캐시 컴파일 `6.11s`, 총 `384.46s`, `dGPU=0 B`):
  - **Stage 1** (`phaseLen=128`, `outlier 118.02x`): `raw` `FF_Rumsfeld_adam 0.3933` vs `BP_Adam 0.3267`; `channel_zscore` `FF_Rumsfeld_adam 0.5333` / `deepReadout 0.5250` vs `BP_Adam 0.4750` (`writeRate 0.9792-0.9818`)
  - **Stage 2** (`r=16`, `49,408` params): `ZeroShot_Frozen 0.6500`; `S3_1probe / S3_4probe 0.6500` (`meanDeltaNorm 0.0046 / 0.0029`, ES 분산 벽 재현); `BP_LoRA_Adam 0.8617` (`fullVocabKlDiv 0.6815`, `0.96s`)
  - **Stage 3-C** (`151,936` vocab, `K=32`, `epochs=3`, CPU): `ZeroShot_Frozen 0.6450`; `S3C_EOS_SymBa 0.8650` (`nKL 0.2131`, `31.98s`); `S3C_EOS_Rumsfeld 0.8417` (`writeRate 0.6533`, `nKL 0.0657`, `26.59s`, `repeat 0/8`, `EOS 8/8`, live gen `223 ms` vs frozen `646 ms` = `2.9x` 단축; 중립 사실 `3/3` 보존, `" Paris"`/`" moon"` 조기 EOS로 완전 일치 `1/3`)

---

## Intel AI Boost NPU (Zero-GPU) vs RTX 5080 (BF16 CUDA) — `Qwen/Qwen2.5-1.5B`

- **정밀도 / 그래프**; OpenVINO FP16 IR (`NPUW_F16IC=NO`, static `[1, 64]`); PyTorch CUDA BF16 (dynamic `batch=16-32`, `maxLen=128-160`)
- **메모리**; NPU `3.18 GB / 17.18 GB` (`18.5%`), dGPU **`0 B`**; dGPU VRAM `3.47-5.21 GB`
- **추출 처리량**; `1,616`샘플 `165.65s` (`102.5 ms`/샘플, 순수 prefill `87.7 ms`); `1,400`샘플 `45.95s` (`32.8 ms`/샘플, `~3.1x` 빠름)
- **Stage 1 (`raw` / `zscore`)**; NPU (`p=128`) `FF 0.3933 / 0.5333` vs `BP 0.3267 / 0.4750`; RTX 5080 (`p=256`) `FF 0.6258 / 0.7158` vs `BP 0.2625 / 0.7050` (`FF > BP` 재현)
- **Stage 2 (`r=16`, `49k`)**; NPU `S3_4p 0.6500` (`deltaNorm 0.0029`) / `BP_LoRA 0.8617` (`0.96s`); RTX 5080 `S3_4p 0.6900` (`deltaNorm 0.0027`) / `BP_LoRA 0.8283` (`1.25s`)
- **Stage 3-C (`Rumsfeld`)**; NPU (`ep=3`, CPU) `0.8417` (`w=0.6533`, `nKL 0.0657`, `26.59s`, `EOS 8/8`); RTX 5080 (`ep=5`, GPU) `0.8667` (`w=0.5290`, `nKL 0.0562`, `4.99s`, `EOS 8/8`)
- **결론**; 알고리즘 거동은 양쪽 백엔드에서 동일하게 재현됩니다. 대량 배치 추출(`~3.1x`), 다중 에폭 `151k lm_head` 학습(`~8.9x`/step), 긴 컨텍스트, `4B+` 모델에는 **RTX 5080**이 유리하며, `dGPU = 0 B` 저전력 상시 `batch=1` 온라인 루프(`1.5B` 기준 CPU 대비 `3.30x` 가속)에는 **Intel NPU + CPU**가 적합합니다.
