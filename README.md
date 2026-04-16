# AIMO3 GRPO Training Stack

Training GPT-OSS-120B for the [AIMO3 competition](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3) using Dr.GRPO with attention-only LoRA on consumer GPUs.

**Paper:** [docs/writeup.md](docs/writeup.md)

## Results

| Configuration | Canary (10 problems) | Tokens/attempt |
|---|---|---|
| GPT-OSS-120B baseline (8 agents) | 10/10 | 20,400 |
| + GRPO attention LoRA (rank-64, 80 steps) | 10/10 | 18,600 (−9%) |
| Pruned 100-expert + GRPO recovery | 10/10 | 21,100 (+3%) |

## Quick Start

```bash
git clone https://github.com/sethmoudry/aimo3-grpo && cd aimo3-grpo
pip install -r requirements.txt

# Download model (~60GB)
huggingface-cli download openai/gpt-oss-120b --local-dir models/base

# Train (rank-64 recovery config)
set -a && source configs/recovery.env && set +a
MODEL=models/base python train.py
```

## Hardware Requirements

- **Minimum:** 2× GPUs with 80+ GB VRAM each (e.g., RTX 6000 Ada, A100 80GB)
- **Recommended:** 2× RTX PRO 6000 WS (96 GB) — ~$4/hr on [vast.ai](https://vast.ai)
- **Disk:** 400 GB (model ~60 GB + checkpoints + vLLM KV cache)

```bash
# Find cheap 2-GPU instances on vast.ai
vastai search offers 'gpu_ram>=90 num_gpus=2 reliability>0.95 disk_space>=400 dph<4.0' -o 'dph'
vastai create instance <ID> --image pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel --disk 400 --ssh
```

## Repository Structure

```
├── train.py              # GRPO training loop (1500 lines)
├── harness.py            # Competition inference harness
├── eval.py               # Standalone evaluation
├── data_prep.py          # Problem set preparation
├── kernels/
│   ├── qat_all.py        # MXFP4 quantization-aware training
│   ├── mxfp4_triton.py   # Triton dequantization kernels
│   └── flex_attention_gptoss.py  # FlexAttention with sink tokens
├── configs/
│   ├── length_reduction.env      # Run 1: rank-16, LR=2e-5
│   └── recovery.env              # Run 2: rank-64, LR=8e-5
├── data/
│   ├── problems.jsonl    # 200 training problems (tiered)
│   ├── eval_problems.jsonl  # 5 canary eval problems
│   └── reference.csv     # 50-problem reference set
├── results/              # Loss curves and eval logs (v3–v11)
└── docs/writeup.md       # Competition writeup
```

## How It Works

### Architecture

```
GPU 0: MXFP4 base model + attention LoRA (training)
GPU 1: vLLM server with merged weights (rollout inference)

1. vLLM generates K=8 rollouts per math problem
2. Rollouts stream into a queue as they complete
3. GPU 0 trains on completed rollouts (bucketed padding)
4. Every 10 steps: merge LoRA into base shards, restart vLLM
```

### Key Design Decisions

- **Attention-only LoRA:** Expert weights are frozen. Only Q/K/V/O projections are trained. This preserves the RL-discovered reasoning strategies while recalibrating attention.
- **Pure accuracy reward:** +1 correct, −1 wrong, −0.5 timeout. No length penalty (length penalties teach "bail early" on hard problems).
- **Merge-and-restart:** LoRA capacity is finite (rank-r provides r learnable directions). Every 10 steps we merge deltas into the base, reinitialize fresh LoRA, and reset optimizer state.
- **Liger fused CE:** The 40K × 201K logit tensor would be ~30 GB. Liger fuses the lm_head matmul with cross-entropy, never materializing it.
- **FlexAttention:** GPT-OSS uses sliding-window + attention-sink (StreamingLLM-style). Standard Flash Attention doesn't support this mask at training time.

### Training Configs

| Parameter | Length Reduction | Recovery |
|---|---|---|
| LoRA rank | 16 | 64 |
| Learning rate | 2e-5 | 8e-5 |
| Problems/step | 4 | 10 |
| Saturation ceiling | ~20 steps | ~80 steps |
| Dual-GPU rollout | No | Yes |

## Environment Variables

All hyperparameters are configurable via environment variables:

| Variable | Default | Description |
|---|---|---|
| `MODEL` | `./models/base` | Path to MXFP4 model |
| `RANK` | `64` | LoRA rank |
| `ALPHA` | `64` | LoRA alpha scaling |
| `LR` | `6e-6` | Learning rate |
| `K` | `8` | Rollouts per problem |
| `N_PROBLEMS` | `10` | Problems per gradient step |
| `MAX_STEPS` | `200` | Total training steps |
| `SYNC_EVERY` | `10` | LoRA merge interval |
| `KL_BETA` | `0.0` | KL penalty (0 = off) |
| `DUAL_VLLM` | `0` | Use GPU 0 for rollouts too |

## Known Bugs We Fixed

See [docs/writeup.md §3](docs/writeup.md) for details on 5 critical bugs:

1. **Phantom expert gradients** — `requires_grad=True` on frozen expert LoRA caused corrupted attention gradients
2. **Nondeterministic gradient checkpointing** — `index_add_` in expert forward is non-deterministic on CUDA
3. **LoRA weight decay** — AdamW default `weight_decay=0.1` suppresses LoRA B-norm
4. **8-bit optimizer** — `bitsandbytes.AdamW8bit` quantization error on small LoRA parameters
5. **SFT overwrites strategies** — Cross-entropy training reduces diversity, hurting pass@K

## Citation

If you use this code, please cite:

```
@misc{moudry2026aimo3,
  title={The Narrow Sweet Spot: Fine-Tuning RL-Trained Reasoning Models Under Capability Ceilings},
  author={Moudry, Seth},
  year={2026},
  howpublished={AIMO3 Competition Writeup}
}
```

## License

MIT
