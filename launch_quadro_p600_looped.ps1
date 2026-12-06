param(
    [string]$Workspace = "C:\llm_workspace",
    [int]$Threads = 8,
    [int]$ThinkBudget = 0,
    [int]$Port = 8080,
    [switch]$ExperimentalSplitLoop
)

# NOTE (Unified-Loop Rule on 2 GB VRAM):
# By default, runs clean non-looped (28L) CUDA sm_61 hybrid offload (10.24-11.13 tok/s inside 727 MiB / 2,048 MiB VRAM at 45 C).
# Splitting blk.12..17 routed MoE onto CPU while loop tensors stay on CUDA0 degrades hard multi-step reasoning;
# pass -ExperimentalSplitLoop only for speed/ablation testing, or use Setup 1 (Vega 11 VK24) or Setup 3 (3-Way CPU+iGPU+GPU) for full 34L Looped accuracy.
if ($ExperimentalSplitLoop) {
    $env:LLAMA_MINICPM5_LOOP_ADAPTER = Join-Path $Workspace "checkpoints\minicpm5_loop_12_18_t2_best.loopbin"
    $env:LLAMA_WSP_F16_OVERLAY = Join-Path $Workspace "overlays\ovl_set1_shexp20_27_bf16.f16ovl"
    $env:LLAMA_MINICPM5_LOOP_HARD_EE_COS = "0.0"
    $env:LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY = "1"
} else {
    Remove-Item Env:LLAMA_MINICPM5_LOOP_ADAPTER -ErrorAction SilentlyContinue
    Remove-Item Env:LLAMA_WSP_F16_OVERLAY -ErrorAction SilentlyContinue
}
if ($ThinkBudget -gt 0) {
    $env:LLAMA_MINICPM5_THINK_BUDGET = "$ThinkBudget"
} else {
    Remove-Item Env:LLAMA_MINICPM5_THINK_BUDGET -ErrorAction SilentlyContinue
}

& (Join-Path $Workspace "bin-cuda61\llama-server.exe") `
    -m (Join-Path $Workspace "models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf") `
    -a MiniCPM5-15B-A2.5B --host 127.0.0.1 --port $Port `
    -ngl 99 -t $Threads -b 128 -ub 64 -c 4096 -ctk q8_0 -ctv q8_0 -fa on -fit off -np 1 --no-mmap `
    -ot "\.ffn_.*_exps\.weight=CPU" -ot "(token_embd|output)\.weight=CPU" `
    --cache-ram 0 --ctx-checkpoints 0 --min-p 0 --jinja
