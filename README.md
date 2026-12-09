# MiniCPM5-15B-A2.5B on NVIDIA Quadro P600 (Setup 2/3: CPU + Dedicated 2 GB GPU)

[![Hugging Face Hub (Apache-2.0)](https://img.shields.io/badge/Hugging%20Face-MiniCPM5--Looped--15B--A2.5B%20(Apache--2.0)-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B)
[![Main Core Repo](https://img.shields.io/badge/Main%20Core%20Repo-MiniCPM5--Looped--512K-1D4ED8?logo=github)](https://github.com/punal100/MiniCPM5-Looped-512K)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Portable Windows x64 (`CUDA 12.2`, Pascal `sm_61`, FlashAttention) hybrid offload guide and verified benchmarks for running **OpenBMB `MiniCPM5-15B-A2.5B`** (15B total / 2.5B active Mixture-of-Experts) in just **`727 MiB` of VRAM** on an entry-level **2 GB GDDR5 NVIDIA Quadro P600** (`64.1 GB/s`) paired with a 35W AMD Ryzen 5 PRO 3400GE (`16 GB` DDR4).

- **Setup 1 — CPU + Integrated GPU (Radeon Vega 11 Vulkan, Looped 34L):** [punal100/MiniCPM5-Ryzen3400GE-Vega11](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11) (`42/42` local, `38/48` unseen, `9.6–10.6 tok/s`)
- **Setup 2 — CPU + Dedicated 2 GB GPU (this repo — Quadro P600 CUDA):** [punal100/MiniCPM5-QuadroP600-2GB](https://github.com/punal100/MiniCPM5-QuadroP600-2GB)
- **Setup 3 — CPU + Integrated GPU + Dedicated GPU (3-Way Hybrid):** [punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600)
- **Engine Patches, Full Zero-Overlap Benchmarks & Training Code:** [punal100/MiniCPM5-Looped-512K](https://github.com/punal100/MiniCPM5-Looped-512K)
- **Pre-trained Looped Adapters & Overlays (~24 MB total):** [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B) *(100% Apache-2.0)*

---

## 1. Verified Quadro P600 (`CUDA sm_61`) Benchmarks

All benchmarks use deterministic greedy decoding (`temperature=0.0`, `700`-token thinking cap, empty-answer guard, `16 MiB` FP16 shared-expert overlay).

| Configuration | Layer Placement | Benchmark & Score | Prefill | Decode (Peak) | Peak VRAM (Temp) | Stability |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Standard 28-Layer Hybrid (Recommended for 2 GB P600)** | All 28 dense attention + shared experts + 8-bit KV cache on Quadro P600; routed MoE experts + embeddings on CPU | **42-Task Suite: `41/42` (97.6%)** (`12/12` Math · `9/10` Code · `12/12` Abstention · `8/8` Anti-Rep)<br>**48 Unseen Code & Math: `37/48` (77.1%)** (`24/28` coding · `0` timeouts)<br>**100 Unseen Code & Math: `70/100` (70.0%)** (`42/56` coding · `15/22` math · `0` timeouts) | `20.5 tok/s` | **`10.46 tok/s`** (`11.05`) | **`727 / 2,048 MiB`** (`45 °C`) | `2.4%` loops on 42-task; `1.3 GiB` VRAM free |
| *Split Looped Mode (Do NOT use on 2 GB VRAM)* | Dense attention + looped adapters on Quadro P600; routed MoE experts on CPU | 16-Task Hard Subset: `5–6/16` (Degraded) | `17.7 tok/s` | `8.31–8.85 tok/s` | `1,929 / 2,047 MiB` (`56 °C`) | `44–50%` loops (looped layers 12–17 split across GPU & CPU) |
| *Partial GPU Layer Offload (`-ngl 12` with loop)* | Layers 0–11 on GPU, 12–27 on CPU | — | `17.5 tok/s` | `9.71 tok/s` | `1,951 MiB` | Incompatible with GPU-resident looped/overlay tensors |

---

## 2. Model Landscape & Cross-Device Fleet Context

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/model_landscape_comparison_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/model_landscape_comparison_light.png">
    <img src="assets/model_landscape_comparison_light.png" alt="Model Landscape: Base Capability Density and Weight Footprint" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fleet_cross_device_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/fleet_cross_device_light.png">
    <img src="assets/fleet_cross_device_light.png" alt="Cross-Architecture Edge Fleet Verification" width="100%">
  </picture>
</p>

| Model / Precision Tier | Params (Total / Active) | Weight Size *(4-Bit)* | Runs in `2 GB` VRAM + `16 GB` RAM? | Verified Standing |
| :--- | :---: | :---: | :---: | :--- |
| **Ours: `MiniCPM5-15B` 4-Bit Hybrid (`727 MiB` VRAM)** | **`15B` / `2.5B`** MoE | **`8.58 GiB`** | **Yes** (`10.46 tok/s`, `45 °C`) | **`41/42`, `37/48`, `70/100`** on a 2 GB Pascal GPU! On 8+ GB unified GPUs, adding our `5.46 MiB` Looped `v1.1` adapter lifts 4-bit by `2.90×` on Olympiads & `-29 pp` SimpleQA hallucinations. |
| `MiniCPM5-15B` Original BF16 / 8-Bit (`Q8_0`) | `15B` / `2.5B` MoE | `28.0 GiB` / `14.9 GiB` | No (exceeds `16 GB` RAM) | Official BF16 unconstrained: `97.3%` AIME '25, `95.8%` AIME '26, `82.1%` LCB v6, `64.4` 36-bench avg. |
| `Qwen3.5-9B` / `Gemma 4 12B` *(similar size)* | `9B–12B` Dense | `18–24 GiB` (`5.5–7.5 GiB`) | CPU-bound (`9–12B` active/tok) | Official BF16 36-bench avg: `53.7` (`Qwen3.5-9B`), `51.9` (`Gemma 4 12B`). |
| `Gemma 4 26B-A4B` / `Qwen3.5–3.6 35B-A3B` | `26B–35B` / `3–3.8B` MoE | `48–70 GiB` (`15–20 GiB`) | No (`16–24+ GB` RAM required) | Official BF16 36-bench avg: `55.1` (`Gemma 4 26B`), `58.7–59.9` (`Qwen3.5/3.6 35B`). |
| `Qwen4-35B-A3B` *(Dec 2026)* / `Qwen3.8-27B` / `Gemma 4 31B` | `27B–35B` *(+20B n-gram on Qwen4)* | `54–106 GiB` (`16–20 GiB`) | No (`24–32+ GB` RAM required) | Official BF16: `86.9` GPQA & `61.8` DeepSWE (`Qwen4-35B`); `90.3` LCB v6 (`Qwen3.8-27B`); `89.2` AIME '26 (`Gemma 4 31B`). |

*See the [main core repository](https://github.com/punal100/MiniCPM5-Looped-512K) for full 12-benchmark zero-overlap tables (`700`-token & `4K` budgets) and official model-card citations.*

---

## 3. Why `2 GB` VRAM Uses Standard 28-Layer Hybrid Mode

Across every tested device (Jetson Orin Nano, MacBook Air M1, iPhone 17 Pro Max, RTX 3060 Ti, AMD Vega 11, and pure CPU), keeping **all of layers 12–17 (both attention and routed MoE experts) on one compute backend** is required for full 34-layer Looped Transformer accuracy (`93–100%`, `0%` loops). Because layers 12–17's routed MoE experts need `~1.8 GB` alongside attention and KV cache, a 2 GB GPU cannot hold them together without spilling experts to CPU.

**Practical Guidance on a `2 GB` Quadro P600 System:**
- **Fast 28-Layer Hybrid on Quadro P600 only:** Offload dense attention + shared experts + 8-bit KV cache to CUDA (`-ngl 99 --no-mmap -ot "\.ffn_.*_exps\.weight=CPU,(token_embd|output)\.weight=CPU"`), delivering **`10.46 tok/s` (`41/42`, `37/48`, `70/100`)** inside just **`727 MiB`** of VRAM at `45 °C`.
- **Full 34-Layer Looped `v1.1` on the same PC:** Use **Setup 1 (Vega 11 Vulkan)** ([MiniCPM5-Ryzen3400GE-Vega11](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11)) or **Setup 3 (3-Way Hybrid CPU + Vega 11 + P600)** ([MiniCPM5-Ryzen3400GE-Vega11-QuadroP600](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600)).

## Quick Launch
See [`launch_quadro_p600_looped.ps1`](./launch_quadro_p600_looped.ps1).

---

## Licenses & Attribution

- **Repository, Commercial-Safe Adapters (minicpm5_loop_a2_c1_s0240.loopbin, spsa_v1.loopbin), & FP16 Overlay (ovl_set1_shexp20_27_bf16.f16ovl):** [Apache License 2.0](LICENSE) — available on the main hardware-agnostic hub [**punalmanalan/MiniCPM5-Looped-15B-A2.5B**](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B) and core repo [**punal100/MiniCPM5-Looped-512K**](https://github.com/punal100/MiniCPM5-Looped-512K).
- **Base Model:** [OpenBMB MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (Apache-2.0).
- **Legacy Stage 3 Research Preview (1.1, CC-BY-NC-4.0 — Non-Commercial Research Only):** Benchmarks citing 1.1 (minicpm5_loop_rc1_opsd_r16_s400.loopbin), jetson_stageb_v1, or 
lvr_v1 refer to non-commercial research-only checkpoints archived at [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters). For commercial deployments, use the 100% Apache-2.0 Stage 4 stack from [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B).
