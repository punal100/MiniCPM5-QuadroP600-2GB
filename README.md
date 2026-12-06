# MiniCPM5-QuadroP600-2GB — Setup 2/3 (CPU + GPU): MiniCPM5-15B-A2.5B on 2 GB NVIDIA Quadro P600 (`sm_61`) + Ryzen 3400GE

Portable Windows x64 (`CUDA 12.2`, `sm_61` Pascal, FlashAttention all-quants) hybrid offload guide and verified benchmarks for running **OpenBMB `MiniCPM5-15B-A2.5B`** on a **2 GB GDDR5 NVIDIA Quadro P600 (`64.1 GB/s`, Pascal `sm_61`, `2,047 MiB` VRAM)** paired with a 35W AMD Ryzen 5 PRO 3400GE (`16 GB` DDR4).

> **AMD Ryzen 5 PRO 3400GE Multi-Setup Series:**
> - **Setup 1 — CPU + iGPU (Vega 11 Vulkan `VK24`):** [punal100/MiniCPM5-Ryzen3400GE-Vega11](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11) (`39/42 = 92.9%`, `9.09–10.00 tok/s`)
> - **Setup 2 — CPU + GPU (this repo — Quadro P600 2 GB):** [punal100/MiniCPM5-QuadroP600-2GB](https://github.com/punal100/MiniCPM5-QuadroP600-2GB)
> - **Setup 3 — CPU + iGPU + GPU (3-Way Heterogeneous):** [punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600)
> - **Engine Patches & Jetson Reference:** [punal100/MiniCPM5-Jetson-Orin-Looped-512K](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K)
> - **Pre-trained Binary Adapters & Overlays:** [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)

## Verified Quadro P600 (`CUDA sm_61`) Benchmark Results

| Configuration | Layer Placement | Prefill | Decode | VRAM (`nvidia-smi`) | Verification & Multi-Backend Loop Status |
|---|---|---:|---:|---:|---|
| **`cpu_gpu_p600_nonlooped_28L`** *(Recommended for 2 GB P600, `--no-mmap`)* | All 28 dense attn + shared experts + Q8_0 KV on `CUDA0`, routed MoE & embd/output on CPU (`28L`, non-looped) | **`20.46 tok/s`** | **`10.24–11.13 tok/s`** | **`727 MiB / 2,048 MiB`** (`45°C`) | ✅ **PASS `arith_17x23` (`391`, `11.13 tok/s`) & 673-tok CRT `math_crt_808` (`\boxed{808}`, `10.24 tok/s`)** — clean 2 GB VRAM acceleration with `1.3 GiB` VRAM headroom |
| `quadro_p600_cuda61_looped_split` *(Warning: Split `L12..17`)* | Dense/attn/Loop `L12..17` + Set 1 on `CUDA0`, routed MoE `L0..27` on CPU | `17.70 tok/s` | `8.31–8.85 tok/s` | `1,929 MiB / 2,047 MiB` (`56°C`) | ⚠️ Passes simple single-turn (`391`), **degrades on multi-step Looped hard suite (`5–6/16`, `44–50%` cycles)** due to splitting `blk.12..17` across CPU & GPU |
| `quadro_p600_cuda61_dense_ngl12` *(Do NOT use with Looped + Set 1)* | Splits `blk.0..11` on `CUDA0`, `blk.12..27` on CPU | `17.45 tok/s` | `9.71 tok/s` | `1,951 MiB` | ❌ **Corrupts `L12..27`** (cross-device mismatch with `CUDA0` loop/overlay tensors) |

Raw JSON artifacts: [`benchmarks/amd_quadro_cuda61_nonlooped_verified.json`](./benchmarks/amd_quadro_cuda61_nonlooped_verified.json) and [`benchmarks/amd_quadro_cuda61_bench.json`](./benchmarks/amd_quadro_cuda61_bench.json).

## Critical Architectural Finding for 2 GB Pascal GPUs (Unified-Loop Rule)
Across all five test machines, empirical ablations uncovered a **strict Unified-Loop placement rule** for our 34-layer Looped Transformer (`blk.12..17`, `T=2`):
- **Keeping ALL of `blk.12..17` (both dense attention/shared AND routed MoE experts) on a single backend** preserves full accuracy (`0.0%` cycles):
  - **Jetson Orin Nano Super (CUDA `sm_87`, 100% GPU via LCO):** `41/42 (97.6%)`, `0.0%` cycles
  - **MacBook Air M1 (Metal, 100% GPU via LCO):** `41/42 (97.6%)`
  - **iPhone 17 Pro Max (A19 Pro Metal 4, 100% GPU via LCO):** `16/16 (100.0%)` Quick-16
  - **RTX 3060 Ti (`blk.1..9,26..27` only on CPU → `blk.12..17` 100% GPU):** `39/48 (81.3%)` unseen `hfval48`
  - **AMD Vega 11 UMA (`blk.24..27` only on CPU → `blk.12..17` 100% GPU):** `9.2–10.0 tok/s`, full Unified-Loop execution
  - **Pure CPU AVX2 (`-dev none -ngl 0 -t 8` → `blk.12..17` 100% CPU):** `14/16 (87.5%)`, `0.0%` cycles, `7.76 tok/s`
- **Splitting `blk.12..17` across GPU (dense/loop) and CPU (routed MoE experts)** — unavoidable on a **2 GB Quadro P600** when running Looped mode because `blk.12..17` routed MoE experts alone need `~1.8 GB` alongside dense + KV — causes cross-backend loop divergence (`5–6/16`, `44–50%` cycles) on hard multi-step reasoning tasks even though single arithmetic probes (`17×23=391`) pass at `8.3–8.85 tok/s`.

**Practical Recommendation on a 2 GB Quadro P600 Host:**
- Use the **Quadro P600 (`CUDA sm_61`)** for fast **non-looped** (`28L`) acceleration (`-ngl 99 --no-mmap -ot "\.ffn_.*_exps\.weight=CPU" -ot "(token_embd|output)\.weight=CPU"`, **`10.24–11.13 tok/s`** inside just **`727 MiB / 2,048 MiB`** VRAM at `45 °C`).
- For **full Looped (`34L`) reasoning accuracy** on the same workstation, use **Setup 1: CPU + iGPU** ([punal100/MiniCPM5-Ryzen3400GE-Vega11](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11), `39/42 = 92.9%`, `9.09 tok/s`) or **Setup 3: 3-Way CPU + iGPU + GPU** ([punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600), `8.27–10.37 tok/s`, `966 MiB` P600).

## Quick Launch
See [`launch_quadro_p600_looped.ps1`](./launch_quadro_p600_looped.ps1).
