# AIMO3 GRPO Training Stack — `GPT-OSS-120B` on 2× Consumer Blackwell GPUs

**Headline Result (AIMO3 Competition):** **`43.5/50` Private LB — `26th / 4,138` total teams (Top `0.63%`, solo; `26th / 3,451` scored teams after post-competition DQ; `0.5` behind 1st place; `+3.0` above the `40.5` private mean of the 493-team public=40 cohort).**

Full competition paper & calibrated attribution analysis: **[docs/writeup.md](docs/writeup.md)**

---

## Overview

This repository releases the complete Dr.GRPO training and inference stack built for the [AI Mathematical Olympiad — Progress Prize 3 (AIMO3)](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3). It trains **GPT-OSS-120B** (a 65 GB, 128-expert MXFP4 MoE model) at up to 40K–52K context on **2× RTX PRO 6000 WS (96 GB Blackwell, SM120)** GPUs (~$2–4/hr), combining four required systems components with a reward-design finding (**the floor guarantee**) that prevents verification-skipping collapse.

### Verified Results

| Run / Configuration | Private LB | Canary (4 probs × 8 = 32) | Mean Tokens (Correct) | Notes |
|---|---|---|---|---|
| **GPT-OSS-120B base** (unpruned, 128 experts) | `40.5` *(public=40 cohort mean, n=493)* | `22/32` *(±7 variance)* | `20,454` | Pre-training baseline |
| **Submitted model** — attention-only `r=16` LoRA, 20-step GRPO (floor-guaranteed reward) | **`43.5/50`** (`26th / 4,138`, Top `0.63%`; `26th / 3,451` scored) | `28/32` | `17,248` (**−15.7%**) | Unpruned 128 experts; merged into BF16 attention at step 20 |
| **Post-submission `r=64` GRPO** (proximity + difficulty-weighted floor reward, step 60) | *Not submitted* | `29/32` | **−23%** vs baseline | Extends stable runway from ~20 steps (`r=16`) to ~80 steps (`r=64`) |
| **Cross-variant aggregate** (`v3`–`v10`, 8 runs / 6 reward designs) | — | 7/8 runs consistent compression | **−19.4%** mean *(−5% to −54%)* | Shared −0.5 unfinished penalty across runs; see [docs/writeup.md §6.3.1](docs/writeup.md#631-token-reduction-is-consistent-across-all-grpo-variants) |

> **Calibration note:** The private leaderboard is a single 50-problem realization (`n=1`) and the 4-problem canary carries ±7 sample variance; we report the +3.0 cohort delta and 7/8 cross-run token reduction honestly without overclaiming causality from a single seed. See [docs/writeup.md §6.2 & §7.2](docs/writeup.md#62-leaderboard-analysis-and-attribution-limitations).
>
> **Weights note:** The 65.4 GB merged weights previously hosted on Kaggle (`gpt-oss-120b-grpo-v3`) were removed after the competition for Kaggle storage quota. All training/inference code, kernels, configs, data, and logs are published in this repository to reproduce the stack directly from `openai/gpt-oss-120b`.

![AIMO3 Private Leaderboard Distribution](figures/fig7_leaderboard.png)

---

## Core Systems & Methodological Contributions

### 1. The Floor Guarantee Reward (`advantage >= +1.0` for verified-correct traces)
Any GRPO reward where a verified-correct trace can receive a negative advantage incentivizes the model to **skip verification and guess**, causing accuracy collapse on hard olympiad problems.
- **Submitted reward (#2 in [docs/writeup.md §4.1](docs/writeup.md#41-the-six-reward-functions)):** Every verified-correct trace receives `1.0 + length_bonus ∈ [1.0, 1.3]` relative to the problem's mean correct-trace length, while wrong answers score `<= -0.5` and unfinished traces score `[-0.9, -0.3]`.
- **Current `train.py` reward (`compute_length_advantages`):** Extends the floor guarantee with smooth difficulty weighting (`diff_weight = 2.0 - n_correct/K`) and triangular proximity to `LENGTH_TARGET_RATIO × mean_len` for long traces (`>= 12K` tokens), preserving the hard floor: correct traces always score `[1.0, 1.3] × diff_weight` (`>= +1.0`), wrong answers score `[-1.3, -1.0] × diff_weight`, and unfinished traces receive `-0.5`.

### 2. Consumer-GPU MoE GRPO Stack (~93 GB Peak on GPU 0)

![GPU 0 Training Memory Budget](figures/fig4_vram_waterfall.png)

- **FlexAttention sliding-window + attention-sink (`kernels/flex_attention_gptoss.py`):** Compiled `O(N)` `block_mask` (`_compile=True`) with learned per-head sink weights via an additive `score_mod` (avoiding `torch.where` NaN gradients under gradient checkpointing) and a PyTorch 2.8 / Blackwell SM120 symbolic-shape workaround.
- **MXFP4 QAT & custom Triton kernels (`kernels/mxfp4_triton.py`, `kernels/qat_all.py`):** Fused Triton MXFP4 dequantization, LoRA merge, and fake-quantization kernels validated at **0.9996 cosine similarity** against NVIDIA ModelOpt. Keeps all 128 MoE experts resident as packed uint8 MXFP4 (~60 GB) while training native BF16 attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) via LoRA with zero quantization noise; offloads expert buffers to pinned CPU memory automatically on long (`>16K`) sequences.
- **Liger fused linear cross-entropy:** Computes per-token NLL directly from decoder hidden states and `lm_head.weight` via `LigerFusedLinearCrossEntropyLoss`, avoiding materialization of the ~30 GB `40K × 201K` logit tensor.
- **Dual-vLLM rollout pool (`GPU0_ROLLOUTS` / `DUAL_VLLM`) & periodic LoRA merge-to-vLLM:** GPU 1 runs vLLM continuously for tool-augmented Harmony rollouts (`K=8` per problem, Jupyter Python sandboxes); when `GPU0_ROLLOUTS=1` (`DUAL_VLLM=1`), GPU 0 also serves rollouts between steps and is killed before each forward/backward pass. Every `SYNC_EVERY` steps, `sync_lora_to_vllm()` merges the attention LoRA deltas on CPU into a copy of the base safetensors shards (`<dirname(MODEL)>/grpo-merged`) and restarts vLLM — **leaving the GPU 0 training LoRA weights and FP32 AdamW optimizer state intact** (iterative merge-and-reset is discussed in [docs/writeup.md §4.3 & §6.6](docs/writeup.md#43-the-lora-capacity-ceiling) as future work).

---

## Quick Start

### Hardware Requirements
- **Minimum:** 2× GPUs with ≥80 GB VRAM each (e.g., A100 80 GB, RTX 6000 Ada)
- **Tested:** 2× RTX PRO 6000 WS (96 GB Blackwell, SM120) — ~$2–4/hr on [vast.ai](https://vast.ai)
- **Disk:** 400 GB (base weights ~65 GB + merged copy + checkpoints + KV cache)

```bash
git clone https://github.com/sethmoudry/aimo3-grpo && cd aimo3-grpo
pip install -r requirements.txt
pip install grouped_gemm
pip install unsloth unsloth_zoo --no-deps

# Download GPT-OSS-120B (~65 GB)
HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download openai/gpt-oss-120b --local-dir models/base

# Option A: Rank-16 length-reduction config (submitted model architecture)
set -a && source configs/length_reduction.env && set +a
MODEL=models/base python train.py

# Option B: Rank-64 dual-vLLM config (extended ~80-step runway)
set -a && source configs/recovery.env && set +a
MODEL=models/base python train.py
```

### Standalone Evaluation (`harness.py`)
`train.py` runs inline canary evaluations automatically every `EVAL_EVERY` steps (logging to `output/eval_log.csv`). To evaluate a merged checkpoint (written to `<dirname(MODEL)>/grpo-merged`) or saved LoRA adapter on the 10-problem AIMO3 reference set:

```bash
# Merged weights (recommended for serving)
MODEL=models/grpo-merged SKIP_LORA=1 REFERENCE_CSV=data/reference.csv python harness.py

# Or LoRA adapter directly over base weights
MODEL=models/base LORA_PATH=output/checkpoint-20 REFERENCE_CSV=data/reference.csv python harness.py
```

---

## Repository Structure

```
aimo3-grpo/
├── train.py                     # Dr.GRPO training loop, CPU LoRA merge sync, & inline canary eval
├── harness.py                   # Competition inference harness (vLLM + Harmony + Jupyter tool sandbox)
├── data_prep.py                 # Problem-set extraction & token-length tiering script
├── requirements.txt             # Python dependencies
├── kernels/
│   ├── flex_attention_gptoss.py # FlexAttention sliding-window + learned attention-sink
│   ├── mxfp4_triton.py          # Fused Triton MXFP4 dequantization & fake-quantization kernels
│   └── qat_all.py               # MXFP4 model loader, QAT hooks, & hybrid grouped-GEMM forward
├── configs/
│   ├── length_reduction.env     # Run 1 profile: rank-16, LR=2e-5, single-vLLM
│   └── recovery.env             # Run 2 profile: rank-64, LR=8e-5, dual-vLLM
├── data/
│   ├── problems.jsonl           # 200 goldilocks-filtered training problems (short/med/long tiers)
│   ├── eval_problems.jsonl      # 5 canary eval problems (4 used in training eval loop)
│   └── reference.csv            # 10-problem published AIMO3 reference set
├── results/                     # Loss curves & canary eval logs for 8 runs (v3, v4, v5, v5lr, v7, v8, v9, v10)
├── figures/                     # Paper figures & figures/generate_figures.py
└── docs/
    └── writeup.md               # Full competition writeup, ablations, & bug taxonomy
```

---

## Training Configs & Environment Variables

| Parameter | `configs/length_reduction.env` | `configs/recovery.env` | `train.py` Default | Description |
|---|---|---|---|---|
| `MODEL` | `./models/base` | `./models/base` | `./models/base` | Path to MXFP4 base model |
| `RANK` / `ALPHA` | `16` / `16` | `64` / `64` | `64` / `64` | Attention-only LoRA rank & alpha |
| `LR` | `2e-5` | `8e-5` | `6e-6` | FP32 AdamW learning rate (`weight_decay=0.0`) |
| `K` | `8` | `8` | `8` | Rollouts per problem |
| `N_PROBLEMS` | `4` | `10` | `10` | Rollout worker scaling (`workers = K * N_PROBLEMS`) |
| `MAX_STEPS` | `200` | `200` | `200` | Total training steps (`r=16` peaks ~20, `r=64` ~80) |
| `MAX_TOKENS` / `MAX_SEQ` | `40960` | `40960` | `52000` | Max rollout / training sequence length |
| `SYNC_EVERY` | `10` | `10` | `10` | CPU LoRA merge → vLLM restart interval |
| `EVAL_EVERY` | `999` (off) | `10` | `10` | Inline 4-problem canary eval interval |
| `KL_BETA` | `0.0` | `0.0` | `0.0` | Optional KL penalty vs base model (`0` = off) |
| `LENGTH_TARGET_RATIO` | `0.60` | `0.60` | `0.60` | Target length multiplier for `>=12K`-token problems |
| `GPU0_ROLLOUTS` / `DUAL_VLLM` | `0` | `1` | `1` | Also run vLLM on GPU 0 between training steps (`DUAL_VLLM` is an alias) |

---

## Six Training Bugs Documented & Fixed

See **[docs/writeup.md §8](docs/writeup.md#8-bug-taxonomy)** and **[Appendix B](docs/writeup.md#b-the-six-bugs-in-code)** for full root-cause analysis and before/after code snippets:

1. **Phantom expert gradients** — Leaving `qat_*` expert LoRA parameters with `requires_grad=True` routed gradients through the fake-quant STE path even at `EXPERT_LR=0`, corrupting attention updates (`10/10 → 6/10` regression); fixed by explicitly freezing all `qat_*` parameters.
2. **Gradient checkpointing & `index_add_` in MoE expert routing** — CUDA `index_add_` atomics are non-deterministic and in-place mutation of shared buffers breaks reentrant checkpointing; fixed by pairing non-reentrant checkpointing (`use_reentrant=False`) with fresh-tensor `index_add_` accumulation (`kernels/qat_all.py`) and frozen expert LoRAs.
3. **LoRA weight decay** — Default AdamW `weight_decay` suppresses small LoRA `B`-matrix norms; fixed with `weight_decay=0.0`.
4. **8-bit optimizer noise** — `bitsandbytes.AdamW8bit` quantization error dominates small (~1e-3) LoRA updates; fixed by using FP32 `torch.optim.AdamW` (~0.3 GB at `r=16`, ~1.2 GB at `r=64`).
5. **SFT overwrites RL strategies** — Token-level cross-entropy on gold traces collapsed pass@K diversity in 3/3 experiments; replaced with on-policy/near-on-policy Dr.GRPO updates.
6. **"Shortest correct trace" advantage selection** — Using the minimum-length correct trace as exemplar rewarded lucky unverified guesses, expanding hard problem `dd7f5e` by +87% tokens via backtrack/retry loops; fixed by anchoring bonuses to mean correct-trace length with the `+1.0` floor guarantee.

---

## Citation

```bibtex
@misc{moudry2026aimo3,
  title={Reasoning Trace Compression via Mean-Length Normalization in GRPO},
  author={Moudry, Seth},
  year={2026},
  howpublished={AIMO3 Competition Writeup},
  url={https://github.com/sethmoudry/aimo3-grpo}
}
```

## License

MIT
