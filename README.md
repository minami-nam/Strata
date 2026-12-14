# Strata — RTX 3090 / 하이브리드 MoE 성능 최적화 포크

> **한국어** | [English](README.en.md)

[Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.30`)를 기반으로 **소비자용 GPU(VRAM) + 시스템 RAM 하이브리드 MoE 추론 성능**을 극대화하기 위해 프로파일링 기반으로 최적화한 포크입니다.  
**RTX 3090 24GB (`sm_86`)** 환경에서 **Qwen 3.8 Flash Next `IQ3_XXS_DENSE`** (128K 컨텍스트, `K8V4` KV 캐시, MTP `--spec 4`)를 기준으로 실측·검증했습니다.

모든 커널 최적화는 **100% 비트 동일성(`b6_mmvq_bench` 전 항목 `ok ok ok`)**을 보장하며, 기본 활성화(환경변수로 개별 비활성화 가능)되어 있습니다.

---

## 핵심 성능 향상 요약

**테스트 환경:** RTX 3090 24GB (`sm_86`) + 8C/16T CPU (Ryzen 7 9800X3D) + Windows 11 + CUDA 12.6  
**모델 및 옵션:** `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS_DENSE` (`--kv k8v4 --max-context 131072 --spec 4 --spec-min-p 0.5 --expert-cache auto --expert-cache-per-layer`)

- **평균 디코드 속도 최대 +27.3% 향상:** `97.29 → 123.85 tok/s` (피크 **`146.32 tok/s`**)
- **Verify 라운드 레이턴시 최대 -29.6% 단축:** 기존 서버 기본 설정 대비 `26.28 → 18.51 ms/round`, 384토큰 교차 벤치마크 기준 `20.32 → 18.83 ms/round` (**-7.3%**)
- **잘못된 `--pcie-frac` 자동 복구:** `--pcie-frac 0.50`으로 시작해도 동적 밸런서가 `0.37`로 자동 수렴해 GPU 대기 시간을 **`18.19 → 11.40 ms/round` (`-6.79 ms/round`)**로 단축
- **`Q6_K` MMVQ 커널 100% 비트 동일 가속:** `b6_mmvq_bench` 기준 커널당 **`-2.3% ~ -5.0%`** 단축

---

## 수행한 최적화 작업 (Nsight Systems 프로파일링 기반)

RTX 3090에서 `nsys profile --cuda-graph-trace=node`로 CUDA Graph 내부 커널 실행 시간을 실측한 결과, 실제 GPU 병목 상위 3개는 다음과 같았습니다.

1. **`fetch_blobs_kernel` (GPU 시간의 23.7%):** PCIe Cold Expert 전송이 연산 스트림 및 호스트 DDR 대역폭과 경합
2. **Hyper-Connection / GR (`12.3%`):** 48개 레이어에 걸쳐 약 14,000회의 Norm/Down/Up 커널 호출
3. **`Q6_K` Dense / Shared / Head MMVQ (`11.7%`):** `q6_q8_dot_impl` 내부의 `__vsubss4` 에뮬레이션 및 1/4-rate `I2F` 변환

이를 바탕으로 4가지 핵심 최적화를 적용했습니다.

### 1. 동적 Hill-Climbing `--pcie-frac` Auto-Balancer 구현
- **변경 파일:** `engine/include/strata/core/pcie_balancer.hpp`, `engine/src/program/generate.cpp`
- **배경:** 고정 `--pcie-frac`(예: `0.35`)은 VRAM 캐시 적중률이 올라가거나(`72% → 88%`) Speculative Window 크기(`T = 1..4`)가 바뀔 때 최적점에서 벗어납니다. 또한 단순 `wait == pool` 균등화는 Doorbell 이전 고정 GPU 연산(`~11.5 ms`)을 무시해 `pcie_frac`을 `0.00`까지 과도하게 낮추는 문제가 있습니다.
- **해결:** **총 Verify 라운드 시간(`ver.ms_wait + ver.ms_pool`) 자체를 직접 최소화**하는 폐루프 **Damped Hill-Climbing (Perturb-and-Observe) 제어기**(`strata::core::PcieBalancer`)를 구현해 `--serve` 및 단독 `generate` 루프 양쪽에서 `drive.d.pcie_num` (`0..256`)을 실시간 자동 조절합니다.
- **제어:** 기본 ON (`STRATA_PCIE_BALANCER=0`으로 비활성화, `STRATA_PCIE_BALANCER_MIN` / `_MAX` / `_STEP` / `_EVERY`로 세부 튜닝 가능).

### 2. Ampere `Q6_K` MMVQ 커널 비트 동일 최적화 (`lop3.b32` + `i2f_small`)
- **변경 파일:** `engine/src/kernels/cuda/native_mmvq.cu`
- **배경:** `native_q6_k_mmvq_kernel`과 `b6_mmvq_rows_kernel<Q6KTraits>`가 호출하는 `q6_q8_dot_impl` / `q6_q8_dot`이 `sm_86`에서 느린 8명령어 `__vsubss4`와 1/4-rate `I2F` 경로를 타고 있었습니다.
- **해결:** CUDA 경로에 아래 3가지를 적용했습니다.
  - 하위 4-bit + 상위 2-bit 병합을 단일 명령어 **`lop3.b32` (`0xF8 = A | (B & C)`)**로 대체
  - 2명령어 `sub32_bytes` (`(comb + 0x60606060) ^ 0x80808080`) 적용
  - Full-rate FMA 파이프에서 동작하는 IEEE-754 Magic Bias **`i2f_small` (`0x4B400000`)** 적용
- **검증:** `b6_mmvq_bench` 전 컬럼(`cols = 1..8`) **100% 비트 동일성(`ok ok ok`)** 통과.

### 3. 레지스터 기반 Hyper-Connection Split Norm 기본 활성화 (`sm_86`)
- **변경 파일:** `engine/src/kernels/cuda/fused_gr.cu`
- **해결:** CUDA 환경에서 `gr_norm_split_fast_kernel` (`STRATA_GR_NORM_FAST`)을 기본 ON으로 전환(`STRATA_GR_NORM_FAST=0`으로 해제 가능)해 Hyper-Connection GPU 시간을 **`-0.57 ms/round`** 단축했습니다.

### 4. 하이브리드 메모리·I/O 권장 설정
- **`--ple-io direct`:** 45 GB PLE 테이블 조회 시 `mmap` 대신 비버퍼 랜덤 I/O(`FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS`)를 사용해 Windows OS 페이지 캐시 스래싱을 제거하고, CPU Expert Pool 실효 대역폭을 **`32.1 → 38.5 GB/s` (+20%)**, Prefill을 **`65 → 95 tok/s`**로 끌어올렸습니다.
- **`--kv-grow`:** 시작 시 131K KV 캐시를 선할당하지 않고 동적 확장해 RTX 3090에서 **`+1.09 GiB` VRAM (+672개 Hot Expert 슬롯, `8,736 → 9,408`개)**을 추가 확보했습니다.
- **`STRATA_SPEC_GUMBEL=1`:** $T > 0$ 샘플링 시 Gumbel-Max Coupling을 활성화해 결정론적·재현 가능한 Speculative Decoding을 보장합니다.

---

## 벤치마크 실측 결과

### 1. 엔드투엔드 디코드 비교 (384 tokens, `T=0.7`, `seed=42`, `STRATA_SPEC_GUMBEL=1`, 2회 교차 반복 평균)

| 구성 | 평균 Decode 속도 | GPU (`wait`) | CPU (`pool`) | **라운드 합계 (`wait+pool`)** | VRAM Hit Rate (Slots) | CPU RAM 대역폭 |
| --- | --- | --- | --- | --- | --- | --- |
| **A. 순정 Strata (`v0.2.30`)** (`--ple-io mmap`) | 97.29 tok/s | 11.91 ms/rnd | 8.41 ms/rnd | **20.32 ms/rnd** | 83.84% (8,736) | 37.1 GB/s |
| **B. 순정 + 설정 최적화** (`--ple-io direct --kv-grow`) | 124.04 tok/s (+27.5%) | 12.73 ms/rnd | 6.40 ms/rnd | **19.13 ms/rnd (-5.9%)** | **88.20%** (9,408) | 37.7 GB/s |
| **C. 최적화 포크 풀스택** (B + 커널/밸런서 패치) | **123.85 tok/s (+27.3%)** *(피크 146.32)* | **11.62 ms/rnd (최저)** | 7.21 ms/rnd | **18.83 ms/rnd (-7.3%)** | 87.03% (9,408) | **38.1 GB/s (최고)** |

**동일 스펙 채택률(`tok/round`) 기준 1:1 비교 (스펙 변동성 배제):**
- **`~3.1 tok/round` 구간:** 순정+설정 `140.87 tok/s` (GPU `13.67 ms`, 합계 `18.76 ms/rnd`) → **최적화 포크 `146.32 tok/s` (GPU `11.98 ms` [-1.69 ms], 합계 `18.22 ms/rnd`)**
- **`~2.2 tok/round` 구간:** 순정 `90.95 tok/s` (GPU `11.71 ms`, 합계 `20.21 ms/rnd`) → **최적화 포크 `101.38 tok/s` (GPU `11.27 ms`, 합계 `19.45 ms/rnd`, `+11.5%`)**
- **비정상 `--pcie-frac 0.50` 자동 복구:** 고정 `0.50` 시 GPU `18.19 ms/rnd`로 병목이 발생하지만, **`PcieBalancer` 적용 시 `0.50 → 0.37`로 자동 수렴하며 GPU `11.40 ms/rnd` (`-6.79 ms/rnd`)** 유지.

### 2. 커널 단위 마이크로벤치마크 (`b6_mmvq_bench`, 500 reps 중앙값, RTX 3090 `sm_86`)

| 커널 (`Q6_K`) | Cols | 순정 (ms) | 최적화 (`lop3.b32` + `i2f_small`) | 개선폭 | 비트 동일성 |
| --- | --- | --- | --- | --- | --- |
| `gdn qkv Q6_K` | 2 / 4 | `0.0399` / `0.0430` | **`0.0379`** / **`0.0420`** | **-5.0% / -2.3%** | `ok ok ok` |
| `gdn out Q6_K` | 2 / 4 | `0.0246` / `0.0276` | **`0.0236`** / **`0.0266`** | **-4.1% / -3.6%** | `ok ok ok` |
| `qsa q Q6_K` | 3 / 8 | `0.0553` / `0.0840` | **`0.0532`** / **`0.0819`** | **-3.8% / -2.5%** | `ok ok ok` |

---

## 빌드 및 실행 방법

```bash
# 엔진 및 Q6_K 비트 동일성 벤치마크 빌드 (예: CUDA sm_86)
cmake -B build/rtx3090 -S engine -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/rtx3090 --target strata b6_mmvq_bench

# Q6_K 비트 동일성 검증
./build/rtx3090/b6_mmvq_bench
```

모든 최적화는 **별도 환경변수 없이 기본 적용**됩니다. 24GB VRAM + 시스템 RAM 환경의 권장 실행 플래그:
```bash
--ple-io direct --kv-grow --kv k8v4 --expert-cache auto --expert-cache-per-layer --pcie-frac 0.35
```

A/B 테스트를 위해 개별 기능을 끄려면:
```bash
STRATA_PCIE_BALANCER=0   # 동적 PCIe Auto-Balancer 비활성화
STRATA_GR_NORM_FAST=0    # 레지스터 기반 GR Split Norm 비활성화
```

---

## 크레딧

이 프로젝트는 **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (`v0.2.30`)를 기반으로 합니다. 기본 엔진 아키텍처, 양자화 커널, Speculative Verification 및 라이선스는 원본 Strata 프로젝트에 귀속됩니다.
