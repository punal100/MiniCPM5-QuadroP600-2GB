# MiniCPM5-QuadroP600-2GB — Setup 2/3 (CPU + Dedicated 2 GB GPU): MiniCPM5-15B on an NVIDIA Quadro P600

Portable Windows x64 (`CUDA 12.2`, Pascal `sm_61`, FlashAttention) hybrid offload guide and verified benchmarks for running **OpenBMB `MiniCPM5-15B-A2.5B`** on a **2 GB GDDR5 NVIDIA Quadro P600** (`64.1 GB/s`, `2,047 MiB` VRAM) paired with a 35W AMD Ryzen 5 PRO 3400GE (`16 GB` DDR4).

> **AMD Ryzen 5 PRO 3400GE Multi-Setup Series:**
> - **Setup 1 — CPU + Integrated GPU (Radeon Vega 11 Vulkan):** [punal100/MiniCPM5-Ryzen3400GE-Vega11](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11) (`40/42 = 95.2%`, `9.8–10.6 tok/s`)
> - **Setup 2 — CPU + Dedicated 2 GB GPU (this repo — Quadro P600):** [punal100/MiniCPM5-QuadroP600-2GB](https://github.com/punal100/MiniCPM5-QuadroP600-2GB)
> - **Setup 3 — CPU + Integrated GPU + Dedicated GPU (3-Way Hybrid):** [punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600)
> - **Engine Patches & Jetson Reference Stack:** [punal100/MiniCPM5-Jetson-Orin-Looped-512K](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K)
> - **Pre-trained Looped Adapters & Overlays:** [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)

---

## Verified Quadro P600 (`CUDA sm_61`) Benchmarks

All accuracy benchmarks run deterministically (`temperature=0.0`, `max_tokens=1024`, 700-token reasoning budget, anti-empty-answer guard):

| Configuration | Layer Placement | Benchmark / Score | Prefill | Decode | Peak VRAM (Temp) | Verification & Loop Stability |
|---|---|---|---:|---:|---:|---|
| **Standard 28-Layer Hybrid (Recommended for 2 GB P600)** | All 28 dense attention + shared experts + 8-bit KV cache on Quadro P600; routed MoE experts + embeddings on CPU | **42-Task Suite: `41/42` (97.6%)** (`12/12` Math · `9/10` Code · `12/12` No-Hallu · `8/8` Anti-Rep)<br>**Unseen 48-Task Holdout: `37/48` (77.1%)** (`21/24` Python Assert · `3/4` Stdio · `6/10` Math · `4/6` Abstain · `3/4` QA · `0` timeouts) | `7.18 tok/s` | **`10.46 tok/s`** (`11.05` peak) | **`727 / 2,048 MiB`** (`45 °C`) | **`2.4%` cycles** on 42-task suite, `1.3 GiB` VRAM headroom |
| *Split Looped Mode (Not recommended on 2 GB VRAM)* | Dense attention + looped adapters on Quadro P600; routed MoE experts on CPU | 16-Task Hard Subset: `5–6/16` (Degraded) | `17.70 tok/s` | `8.31–8.85 tok/s` | `1,929 / 2,047 MiB` (`56 °C`) | `44–50%` cycles because looped layers 12–17 are split across GPU and CPU |
| *Partial GPU Layer Offload (`-ngl 12` with loop)* | Layers 0–11 on GPU, 12–27 on CPU | — | `17.45 tok/s` | `9.71 tok/s` | `1,951 MiB` | Incompatible with GPU-resident looped/overlay tensors |

---

## Why 2 GB VRAM Needs Either Standard 28-Layer Mode or a Unified GPU

Across every tested device (Jetson Orin Nano, MacBook Air M1, iPhone 17 Pro Max, RTX 3060 Ti, AMD Vega 11, and pure CPU), keeping **all of layers 12–17 (both attention and routed MoE experts) on a single compute backend** is mandatory for full Looped Transformer accuracy (`93–98%`, `0%` cycles). Because layers 12–17's routed MoE experts alone need `~1.8 GB` alongside attention weights and KV cache, a 2 GB GPU cannot hold them together without spilling experts onto CPU.

**Practical Guidance on a 2 GB Quadro P600 System:**
- **For fast 28-layer inference using only the Quadro P600:** Offload dense attention + KV cache to CUDA (`-ngl 99 --no-mmap -ot "\.ffn_.*_exps\.weight=CPU,(token_embd|output)\.weight=CPU"`), delivering **`10.2–11.1 tok/s`** inside just **`727 MiB`** of VRAM at `45 °C`.
- **For full 34-layer Looped Transformer accuracy (`95.2%`) on the same PC:** Use **Setup 1 (Vega 11 Vulkan)** ([MiniCPM5-Ryzen3400GE-Vega11](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11)) or **Setup 3 (3-Way Hybrid CPU + Vega 11 + Quadro P600)** ([MiniCPM5-Ryzen3400GE-Vega11-QuadroP600](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600)).

## Quick Launch
See [`launch_quadro_p600_looped.ps1`](./launch_quadro_p600_looped.ps1).
