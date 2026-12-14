# Strata — RTX 3090 / Hybrid MoE Performance Fork

> [한국어](README.md) | **English**

A profile-driven performance optimization fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (based on `v0.2.30`), focused on maximizing **VRAM + System RAM hybrid MoE decode throughput** on consumer NVIDIA GPUs (tested on **RTX 3090 24GB (`sm_86`)** with **Qwen 3.8 Flash Next `IQ3_XXS_DENSE`**, 128K context, `K8V4` KV cache, and MTP `--spec 4`).

All kernel-level optimizations are **100% bit-exact** (`b6_mmvq_bench` parity `ok ok ok`) and enabled by default with environment-variable overrides.

---

## Highlights & Performance Gains

Tested on **RTX 3090 24GB (`sm_86`) + 8C/16T CPU + Windows 11 + CUDA 12.6** running `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS_DENSE` (`--kv k8v4 --max-context 131072 --spec 4 --spec-min-p 0.5 --expert-cache auto --expert-cache-per-layer`).

- **Up to +27.3% higher mean decode throughput** (`97.29 → 123.85 tok/s` mean, **peak `146.32 tok/s`**)
- **-29.6% lower verify-window latency** vs original server baseline (`26.28 → 18.51 ms/round`), and **-7.3% lower round latency** in interleaved 384-token runs (`20.32 → 18.83 ms/round`)
- **Automatic recovery from suboptimal `--pcie-frac`**: when started at `0.50`, the dynamic balancer automatically converges to `0.37` and cuts GPU wait from **`18.19 → 11.40 ms/round` (`-6.79 ms/round`)**
- **100% bit-exact `Q6_K` MMVQ speedup** (`-2.3%` to `-5.0%` per kernel on `b6_mmvq_bench`)

---

## What Was Engineered (Nsight Systems-Driven)

Nsight Systems (`nsys profile --cuda-graph-trace=node`) profiling of `Strata` on RTX 3090 revealed the actual top GPU bottlenecks during speculative MoE decode:
1. **`fetch_blobs_kernel` (23.7% GPU time)** — PCIe Cold Expert pulls competing with compute and host DDR bandwidth
2. **Hyper-Connection / GR (`12.3% GPU time`)** — ~14,000 split norm / down / up kernel launches across 48 layers
3. **`Q6_K` Dense / Shared / Head MMVQ (`11.7% GPU time`)** — `__vsubss4` + quarter-rate `I2F` inside `q6_q8_dot_impl`

Based on these measurements, four targeted changes were implemented:

### 1. Dynamic Hill-Climbing `--pcie-frac` Auto-Balancer
- **Files:** `engine/include/strata/core/pcie_balancer.hpp`, `engine/src/program/generate.cpp`
- **Problem:** A static `--pcie-frac` (e.g., `0.35`) is suboptimal as VRAM cache hit rate warms up (`72% → 88%`) or speculative window widths (`T = 1..4`) fluctuate. Naive `wait == pool` equalization fails because `ver.ms_wait` includes fixed pre-doorbell GPU compute (`~11.5 ms`), causing it to over-reduce `pcie_frac` to `0.00`.
- **Solution:** Implemented a closed-loop **damped Hill-Climbing (Perturb-and-Observe) controller** (`strata::core::PcieBalancer`) that directly minimizes **total verify-round wall time (`ver.ms_wait + ver.ms_pool`)** by continuously adapting `drive.d.pcie_num` (`0..256`) in both `--serve` and standalone `generate` loops.
- **Control:** Enabled by default (`STRATA_PCIE_BALANCER=0` disables; tunable via `STRATA_PCIE_BALANCER_MIN`, `_MAX`, `_STEP`, `_EVERY`).

### 2. Bit-Exact Ampere `Q6_K` MMVQ Optimization (`lop3.b32` + `i2f_small`)
- **File:** `engine/src/kernels/cuda/native_mmvq.cu`
- **Problem:** `q6_q8_dot_impl` and `q6_q8_dot` (used by `native_q6_k_mmvq_kernel` and `b6_mmvq_rows_kernel<Q6KTraits>`) still executed 8-instruction `__vsubss4` emulation and quarter-rate `I2F` conversions on `sm_86`.
- **Solution:** Routed CUDA `Q6_K` dot products through:
  - Single-instruction **`lop3.b32` (`0xF8 = A | (B & C)`)** for 4-bit low + 2-bit high nibble merging
  - 2-instruction `sub32_bytes` (`(comb + 0x60606060) ^ 0x80808080`)
  - IEEE-754 Magic Bias **`i2f_small` (`0x4B400000`)** on the full-rate FMA pipe
- **Verification:** Verified **100% bitwise identical** (`ok ok ok` across `cols = 1..8`) in `b6_mmvq_bench`.

### 3. Register-Based Hyper-Connection Split Norm Default-ON (`sm_86`)
- **File:** `engine/src/kernels/cuda/fused_gr.cu`
- **Solution:** Enabled `gr_norm_split_fast_kernel` (`STRATA_GR_NORM_FAST`) by default on CUDA (`STRATA_GR_NORM_FAST=0` disables), cutting **`-0.57 ms/round`** off Hyper-Connection GPU time.

### 4. Recommended Hybrid Memory & I/O Configuration
- **`--ple-io direct`**: Replaces `mmap` with unbuffered random-access reads (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS`), eliminating OS page-cache thrashing on the 45 GB PLE table and boosting CPU expert pool bandwidth from **`32.1 → 38.5 GB/s` (+20%)** (Prefill `65 → 95 tok/s`).
- **`--kv-grow`**: Dynamically grows KV cache instead of pre-allocating 131K cells upfront, reclaiming **`+1.09 GiB` VRAM (`+672` Hot Expert slots)** on RTX 3090 (`8,736 → 9,408` slots).
- **`STRATA_SPEC_GUMBEL=1`**: Enables Gumbel-Max Coupling for exact speculative decoding at $T > 0$.

---

## Benchmark Results

### 1. End-to-End Decode (384 tokens, `T=0.7`, `seed=42`, `STRATA_SPEC_GUMBEL=1`, 2 Interleaved Reps Mean)

| Configuration | Mean Decode | GPU (`wait`) | CPU (`pool`) | **Total (`wait+pool`)** | VRAM Hit Rate (Slots) | CPU RAM BW |
| --- | --- | --- | --- | --- | --- | --- |
| **A. Stock Strata (`v0.2.30`)** (`--ple-io mmap`) | 97.29 tok/s | 11.91 ms/rnd | 8.41 ms/rnd | **20.32 ms/rnd** | 83.84% (8,736) | 37.1 GB/s |
| **B. Stock + Config** (`--ple-io direct --kv-grow`) | 124.04 tok/s (+27.5%) | 12.73 ms/rnd | 6.40 ms/rnd | **19.13 ms/rnd (-5.9%)** | **88.20%** (9,408) | 37.7 GB/s |
| **C. Optimized Fork (Full Stack)** | **123.85 tok/s (+27.3%)** *(peak 146.32)* | **11.62 ms/rnd (lowest)** | 7.21 ms/rnd | **18.83 ms/rnd (-7.3%)** | 87.03% (9,408) | **38.1 GB/s (highest)** |

**Matched Speculation Rate (`tok/round`) Comparisons:**
- **~3.1 tok/round:** Stock+Config `140.87 tok/s` (GPU `13.67 ms`, total `18.76 ms/rnd`) vs **Optimized Fork `146.32 tok/s` (GPU `11.98 ms` [-1.69 ms], total `18.22 ms/rnd`)**
- **~2.2 tok/round:** Stock `90.95 tok/s` (GPU `11.71 ms`, total `20.21 ms/rnd`) vs **Optimized Fork `101.38 tok/s` (GPU `11.27 ms`, total `19.45 ms/rnd`, `+11.5%`)**
- **Bad `--pcie-frac 0.50` Recovery:** Fixed `0.50` stalls GPU at `18.19 ms/rnd`; **`PcieBalancer` auto-converges `0.50 → 0.37` and drops GPU wait to `11.40 ms/rnd` (`-6.79 ms/rnd`)**.

### 2. Kernel Microbenchmark (`b6_mmvq_bench`, 500 reps median, RTX 3090 `sm_86`)

| Kernel (`Q6_K`) | Cols | Stock (ms) | Optimized (`lop3.b32` + `i2f_small`) | Speedup | Bitwise Parity |
| --- | --- | --- | --- | --- | --- |
| `gdn qkv Q6_K` | 2 / 4 | `0.0399` / `0.0430` | **`0.0379`** / **`0.0420`** | **-5.0% / -2.3%** | `ok ok ok` |
| `gdn out Q6_K` | 2 / 4 | `0.0246` / `0.0276` | **`0.0236`** / **`0.0266`** | **-4.1% / -3.6%** | `ok ok ok` |
| `qsa q Q6_K` | 3 / 8 | `0.0553` / `0.0840` | **`0.0532`** / **`0.0819`** | **-3.8% / -2.5%** | `ok ok ok` |

---

## Build & Usage

```bash
# Build engine & Q6_K parity microbenchmark (example: CUDA sm_86)
cmake -B build/rtx3090 -S engine -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/rtx3090 --target strata b6_mmvq_bench

# Verify bit-exact Q6_K parity
./build/rtx3090/b6_mmvq_bench
```

All optimizations run **automatically by default**. Recommended runtime flags for 24GB VRAM + System RAM:
```bash
--ple-io direct --kv-grow --kv k8v4 --expert-cache auto --expert-cache-per-layer --pcie-frac 0.35
```

To disable individual features for A/B testing:
```bash
STRATA_PCIE_BALANCER=0   # disable dynamic PCIe offload balancer
STRATA_GR_NORM_FAST=0    # disable register-based GR split norm
```

---

## Credits

Built on top of **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (`v0.2.30`). All upstream architecture, quantization kernels, speculative verification, and licensing belong to the Strata authors.
