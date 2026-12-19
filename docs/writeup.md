# Reasoning Trace Compression via Mean-Length Normalization in GRPO

**AIMO3 Competition Writeup**

---

## Abstract

We present a complete, reproducible training stack that runs GRPO on GPT-OSS-120B (a 65 GB MoE model) using **two RTX PRO 6000 WS GPUs** at $2–4/hour, and document the reward-design finding that emerged from it. The stack integrates FlexAttention for GPT-OSS's sliding-window + attention-sink mask (enabling SFT/GRPO on a single GPU), MXFP4 quantization-aware training validated against NVIDIA ModelOpt, Liger-fused linear cross-entropy, and a dual-vLLM rollout pool with periodic LoRA merging. We also document six training bugs and the LoRA rank-saturation mechanism.

Our primary methodological finding is the **floor guarantee**: all correct traces should receive advantage ≥ +1.0, with length entering only as a small bonus within the correct category. We hypothesize that any GRPO reward where a correct trace can score net-negative incentivizes the model to skip verification — a likely root cause of accuracy collapse in length-penalty variants, consistent with the fundamental flaw identified by DRPO [2]. Across 8 training runs spanning 6 reward designs, 7 of 8 produced consistent token reduction on canary evaluations; all reward variants carried an implicit length signal via the −0.5 unfinished-trace penalty, so we cannot isolate compression from this shared pressure.

Our submitted model — 20 steps of rank-16 attention-only LoRA with this reward — scored **43.5/50** on the private leaderboard (26th / 4,138 total teams, top 0.63%, solo; 26th / 3,451 scored teams after post-competition disqualifications, 0.5 from 1st). Among 493 teams with our same public score (40/50), the mean private score was 40.5 — we scored +3.0 above this cohort mean with what is likely the exact same harness. The delta is consistent with a positive GRPO effect, though we cannot fully disentangle training from harness and single-seed variance without multi-seed ablations. All code is released at https://github.com/sethmoudry/aimo3-grpo.

---

## 1. Introduction

AIMO3 required solving 50 research-grade mathematics problems in 5 hours using a single open-weight model. GPT-OSS-120B, released in August 2025, is a 128-expert Mixture-of-Experts model trained with reinforcement learning on mathematical reasoning. Its pass@100 reported on the AIMO3 private test set is 49/50. The entire competition is therefore a pass@K compression problem: how do we turn a model that *can* solve 49 problems into one that *reliably* solves them within 8 attempts?

Recent work [5, 6] confirms that RLVR compresses search — it improves pass@1 by concentrating probability mass on strategies already present at pass@100 — but does not expand capability. Our project empirically validates this: no training intervention solved a problem the base model couldn't already solve at pass@100. Standard approaches — supervised fine-tuning on gold traces, logit distillation, preference optimization — all reduced accuracy. This paper documents why, and documents a consumer-hardware training stack for practitioners who lack 8×H100 nodes.

Our central finding: **correct traces must never receive negative advantages.** We believe any GRPO reward where a correct-but-long trace can score below zero incentivizes the model to skip verification and guess — likely catastrophic for hard problems where verification is the only path to correctness. Our floor-guaranteed reward (`advantage = 1.0 + small_length_bonus`) was the only design we tested that preserved accuracy while allowing trace compression to emerge. The submitted model (20 steps, rank-16) scored 43.5/50; later rank-64 experiments with difficulty weighting produced −23% token reduction on canary problems but were not validated on the full set due to budget constraints.

The negative finding is equally important: standard fine-tuning approaches (SFT, DPO, distillation, length-penalty GRPO) all degraded the model. A competing team that spent "thousands of H100 hours" reached the same conclusion independently. In our experience, the model's RL-trained reasoning strategies appear to be a fragile equilibrium — most perturbations we tried degraded performance rather than improving it.

### 1.1 Model selection

We selected GPT-OSS-120B because it was the highest-scoring open-weight model on olympiad-level mathematics at competition time, with pass@100 = 49/50. The 128-expert MoE architecture makes it uniquely amenable to expert pruning for memory savings, and the MXFP4 weight format allows a 65 GB memory footprint — within reach of consumer 96 GB GPUs. Other models such as Nemotron and Qwen were tested but scored lower on our reference set.

## 2. Problem Setup and Evaluation

### 2.1 Competition constraints
- 50 problems, 5 hours wall-clock, single inference host
- Answers are integers mod 100,000; majority vote across K samples is the standard aggregation
- Python code execution permitted during generation (tool use)
- Problems span olympiad-style combinatorics, number theory, geometry, and algebra, with difficulty ranging from "solvable in 1,400 tokens" to "requires 40,000+ tokens and still fails 80% of attempts"

### 2.2 Evaluation methodology
The public and private test problems are not publicly available. We inferred an approximate difficulty distribution through three methods:

1. **Reference problem timing.** We ran K=8 rollouts on the 10 published reference problems and measured solve time per problem (range: 28s for easiest to never-solved for 86e8e5).
2. **Probing submissions.** We submitted notebook variants with different time-cap thresholds — for example, skipping any problem where no worker produced an answer within N seconds. By comparing scores across submissions with different caps, we could infer how many test problems fell into each difficulty band. We also ran confidence probes (mean per-token entropy) mid-rollout to test whether low-confidence problems could be detected and skipped or given more time; this was not reliable (AUC insufficient to distinguish correct from wrong).
3. **Host's pass@n analysis.** The competition organizers published bootstrapped pass@n data from running two models 100 times each, confirming pass@100 ≈ 49–50/50 and pass@8 ≈ 40/50, with public and private sets at comparable difficulty.

From this we estimate:

- **Easy** (~15 problems): <90s solve time, pass@8 >95%
- **Medium** (~15 problems): 100–200s, pass@8 80–95%
- **Hard** (~12 problems): 200–400s, pass@8 50–80%
- **Very hard** (~6–8 problems): 400–1100s, pass@8 ~10%

All leaderboard-deciding variance comes from the hard and very-hard tiers — the ~30 easy+medium problems are nearly always correct with this model and the public harness. We report ablations on a 4-problem canary subset drawn from the competition reference set: 3 hard-tier problems (dd7f5e, 424e18, a295e9; 20K–29K tokens at baseline) and 1 medium-tier problem (26de63; 9K tokens), evaluated at K=8 samples each. (A 5th problem, 9c1c5f, is present in data/eval_problems.jsonl but was not included in the training eval loop.)

### 2.3 Pass@K compression math

The central quantity is per-attempt success probability $p$, and how it maps to pass@K:

$$\text{pass@K} = 1 - (1-p)^K$$

| Base $p$ | N=8 | N=16 | N=32 |
|---|---|---|---|
| 25% | 90.0% | 99.0% | 99.97% |
| 10% | 56.9% | 81.5% | 96.6% |
| 5% | 33.7% | 56.0% | 80.6% |
| 2% | 14.9% | 27.6% | 47.6% |

Every doubling of K contributes 15–25 percentage points on hard problems — typically more than any training intervention delivered. This observation drove our subsequent focus on inference efficiency over weight-level capability gains.

### 2.4 Time budget analysis

The 5-hour wall clock is the binding constraint. With 8 concurrent agents and average 6 minutes per attempt: 50 problems × 6 min = 300 min = exactly 5 hours. Hard problems (30K+ tokens) take ~15 minutes each, consuming 2–3× the time budget of medium problems.

Token reduction translates directly to time savings: −23% tokens on hard problems frees ~35 minutes = 2–3 extra agent-attempts on the hardest unsolved problems. This realization framed the entire strategy: the goal is not "solve more problems" (the model already solves 49/50 at pass@100) but "solve the same problems faster to fit more attempts in the budget."

### 2.5 Training data

GRPO requires problems at "goldilocks" difficulty — hard enough that the model doesn't solve them 8/8 (no contrastive signal), easy enough that it doesn't go 0/8 (no positive signal). We sourced candidate problems from NVIDIA's OpenMathReasoning dataset (Nemotron Math v2) and our own Prism Math corpus, then applied a goldilocks filter:

1. Run K=8 rollouts per problem via OpenRouter (`gpt-oss-120b:exacto`)
2. Classify: **golden** (2–7/8 correct), **too easy** (8/8), **too hard** (0–1/8)
3. Result: 267 golden, 1 too easy, 31 too hard out of 299 candidates

The golden set's signal distribution was heavily weighted toward ~60% solve rate (165 problems at 5/8), ideal for contrastive GRPO training:

| Solve rate | Problems |
|---|---|
| 2/8 (25%) | 30 |
| 3/8 (38%) | 32 |
| 4/8 (50%) | 28 |
| 5/8 (63%) | 165 |
| 6/8 (75%) | 5 |
| 7/8 (88%) | 7 |

From the 267 golden problems, we selected 200 for training, tiered by token consumption:

- **Short** (<4K tokens): 60 problems — skipped during training (already solved reliably)
- **Medium** (4K–12K): 80 problems — the primary training signal
- **Long** (12K–32K): 60 problems — high-value but slow to roll out

For evaluation, we maintained a fixed canary set of 4 problems spanning the hard and brutal tiers (IDs: dd7f5e, 424e18, a295e9, 26de63), evaluated at 8 samples each every 10 training steps. This canary set was never used for training.

## 3. Training Infrastructure

We dedicate substantial space to the infrastructure because it is arguably the most reusable contribution of this work. To our knowledge, **no other open-source implementation trains GRPO on a 65 GB MoE model at up to 40K context on consumer GPUs.** The released scripts (`train.py`, `kernels/`) solve four problems that are individually documented in the literature but have no integrated open solution:

1. **FlexAttention for GPT-OSS's sliding-window + attention-sink mask** (`kernels/flex_attention_gptoss.py`) — enables SFT and GRPO training on a single GPU with the correct attention pattern. Standard Flash Attention [12] does not support the StreamingLLM [13] mask at training time.
2. **MXFP4 quantization-aware training** (`kernels/qat_all.py`) — validated against NVIDIA ModelOpt (0.9996 cosine similarity). Keeps 128 expert weights in MXFP4 while training BF16 attention with LoRA, fitting in 93 GB peak.
3. **Liger-fused linear cross-entropy** [10] — avoids materializing the 40K × 201K logit tensor (~30 GB). Without this, training does not fit on any single GPU.
4. **Dual-vLLM rollout pool with LoRA merging** — continuous rollout generation on GPU 1 while GPU 0 trains, with LoRA merged into base for inference.

All four components are required simultaneously. Removing any one makes the training infeasible on 2× 96 GB GPUs.

### 3.1 Hardware target

Our training stack runs on two RTX PRO 6000 WS GPUs (96 GB VRAM each, 192 GB total, Blackwell architecture). On vast.ai spot markets this configuration rents for approximately $2–4/hour, an order of magnitude cheaper than 8×H100. Blackwell's SM120 compute capability required workarounds for grouped GEMM (num_stages capped to 1, CUDA synchronization before kernel launch) and Triton cache clearing — documented in `train.py`. The choice of target hardware was not arbitrary: at the MXFP4 weight-precision of GPT-OSS-120B, the model occupies ~60 GB resident, leaving ~36 GB on GPU 0 for activations and gradients — enough to fit a 40K-context forward pass with aggressive optimization, and no more.

### 3.2 Memory budget

The per-GPU budget on the training device (GPU 0) is the limiting constraint. Every component is accounted for:

| Component | VRAM | Notes |
|---|---:|---|
| Model weights (MXFP4) | 60 GB | 128 experts resident, attention in fp16 |
| LoRA adapters (rank 64, attention only) | 0.3 GB | ~300M parameters total |
| AdamW optimizer state (fp32) | 1.2 GB | 4× LoRA param count |
| Activations peak (fwd, 40K ctx) | 28 GB | with gradient checkpointing |
| Gradient storage | 2 GB | LoRA gradients only |
| CUDA/cuBLAS workspace | 2 GB | — |
| **Total peak** | **~93 GB** | 3 GB safety margin |

The dominant line item is activations. Without gradient checkpointing this peaks at ~78 GB — infeasible. Without Liger-fused linear cross-entropy (§3.5), a 40K × 201K logit tensor materializes at ~30 GB, also infeasible.

### 3.3 FlexAttention for GPT-OSS

GPT-OSS uses a sliding-window attention pattern with attention-sink tokens (a form of StreamingLLM). Standard Flash Attention kernels do not support this mask out of the box at training time. We implement the mask using PyTorch's FlexAttention:

```python
def gptoss_mask_mod(b, h, q_idx, kv_idx):
    is_sink = kv_idx < NUM_SINK_TOKENS
    in_window = (q_idx - kv_idx) < SLIDING_WINDOW
    is_causal = q_idx >= kv_idx
    return is_causal & (is_sink | in_window)
```

FlexAttention JIT-compiles this to a fused kernel that matches Flash Attention performance within 5–10% while supporting the custom mask. The patch replaces the attention forward in the base model's config. Full implementation: `kernels/flex_attention_gptoss.py`.

### 3.4 MXFP4 quantization-aware training

The base model ships in MXFP4 (4-bit microscaled floating point) for expert weights, but **attention weights are stored in native BF16**. Our QAT implementation (`kernels/qat_all.py`) supports LoRA on both experts and attention, with fake-quantization through the straight-through estimator validated against NVIDIA ModelOpt (0.9996 cosine similarity). However, we ultimately **trained only attention projections**, reasoning that the model already has the knowledge (pass@100 = 49/50 on private) and may primarily need brevity and consistency — properties we hypothesize are more associated with attention (where to attend, when to stop exploring) than expert weights (which encode domain knowledge). Training only the BF16 attention also meant clean gradients with no quantization noise.

Our implementation:

- **Freeze experts entirely** — `requires_grad_(False)` on both expert weights and any LoRA parameters attached to them (Bug #1)
- **Safe gradient checkpointing with `index_add_` expert routing** — accumulate routed expert outputs via `next_states.index_add_(0, gather_indices, ...)` into a freshly allocated `torch.zeros_like(hidden_states)` (`kernels/qat_all.py`) paired with non-reentrant checkpointing (`use_reentrant=False` in `train.py`) and frozen expert LoRAs (Bug #2)
- **Wrap attention projections with LoRA** [11] via PEFT, targeting `q_proj, k_proj, v_proj, o_proj`

We explicitly skip fake-quantization on the forward pass during training when `skip_fake_quant=True` is set, since the LoRA is learning in fp16 space and will be merged into the MXFP4 base at sync time.

Our custom Triton MXFP4 kernels (`kernels/mxfp4_triton.py`) were validated against NVIDIA ModelOpt 0.42.0's reference implementation: **0.9996 cosine similarity** on weight quantization across multiple distributions (normal, uniform, sparse), with identical STE gradient semantics. This confirms our fake-quantization numerics match the NVIDIA reference while supporting the MoE expert structure that ModelOpt cannot natively handle.

### 3.5 Liger-fused linear cross-entropy [10]

The full-vocabulary logit tensor at 40K context with GPT-OSS's 201K vocabulary occupies ~30 GB. Materializing it blows the memory budget. Liger Kernel's `LigerFusedLinearCrossEntropyLoss` fuses the `lm_head` matmul and the cross-entropy computation into a single tiled kernel that never instantiates the full logits:

```python
_decoder = model.base_model.model.model     # GptOssModel (no lm_head)
_lm_head_w = model.base_model.model.lm_head.weight
_liger_ce = LigerFusedLinearCrossEntropyLoss(reduction='sum', ignore_index=-100)

hidden = _decoder(input_ids=ids, attention_mask=mask).last_hidden_state
loss = _liger_ce(_lm_head_w, hidden[:, :-1], labels[:, 1:])
```

This saves approximately 30 GB of peak memory at the cost of ~5% training throughput. It is not optional.

### 3.6 Rollout architecture: vLLM pool + trainer

GPU 0 trains while GPU 1 runs vLLM for rollouts. The architecture supports additional GPUs but our 2-GPU setup used a single vLLM server:

```
┌──────────────────────────────────────────────────────────────┐
│  Training GPU (GPU 0)                                        │
│  ┌────────────────┐      ┌──────────────────────────────┐    │
│  │ MXFP4 base +   │◄──── │  forward_pass_loss           │    │
│  │ attention LoRA │      │  (bucketed padding, Liger)   │    │
│  └────────────────┘      └──────────────┬───────────────┘    │
│          ▲                              │                    │
│          │ sync every N steps           ▼                    │
│          │                     ┌──────────────────┐          │
│          │                     │ completed_queue  │          │
└──────────┼─────────────────────┴────────┬─────────┴──────────┘
           │                              ▲
           │ merge LoRA                   │
           │ into base shards             │ result_queue
           ▼                              │
┌──────────────────────────────────────────────────────────────┐
│   vLLM GPU 1 (merged model)                                  │
└────────────────────────────┬─────────────────────────────────┘
                             │
                    sample_queue (problems × K)
                        ▲
                        │ dispatch
                  ┌─────┴──────┐
                  │ main loop  │
                  └────────────┘
```

Key design decisions:

- **Asymmetric model placement**: training GPU holds base + LoRA, vLLM GPUs hold base + merged-LoRA weights. Rollouts are technically off-policy for the steps between merges (up to 10 steps), but at our perturbation scale (0.016% ΔW) the policy drift per step is negligible — the rollout distribution is close enough to on-policy that GRPO advantages remain valid.
- **LoRA merge for inference**: after training, the LoRA is merged into fresh copies of the base-model shards on CPU for vLLM serving.
- **Continuous rollout**: workers pull samples from a shared queue and push results to a shared result queue. The trainer does not wait for rollout batches to complete — it consumes whatever is available, maintaining throughput during the long tail of brutal-tier problems.
- **Bucketed padding**: sequences are padded to fixed bucket boundaries (`{4K, 8K, 16K, 32K, 49K, 52K}`, capped at `40K` in the shipped `.env` configs), limiting Triton autotune to a handful of kernel shapes rather than one per unique length. Saves ~30% compilation time over the course of training.

### 3.7 LoRA merge for vLLM inference

After training, the LoRA adapter is merged into the base model's safetensors shards on CPU for vLLM inference. The merge iterates over attention projection weights (`q_proj`, `k_proj`, `v_proj`, `o_proj`), applying `delta = (B @ A) * (alpha / rank)` to each shard. This produces a standalone model that vLLM serves without adapter overhead. The merge code is in `train.py:sync_lora_to_vllm()`.

## 4. Training Interventions: What Failed and Why

The base model solves 49/50 at pass@100. The task is search compression: concentrating that capability into pass@8 within a time budget. RLVR can compress search but cannot expand capability. Therefore the productive interventions are inference-side (more agents, faster traces) not training-side (new capability). We spent four weeks learning this empirically. Below is every variant we tried, including those that never reached the eval stage.

| Intervention | Config | Accuracy change | Token change | Root cause |
|---|---|---|---|---|
| Attention LoRA SFT | rank=64, LR=1e-4 | 10/10 → 6/10 | −5% | Overwrote attention patterns |
| SFT on FCS+1 compressed traces | truncated gold traces | Degraded | −6% | Shorter traces ≠ better traces |
| LM-head tuning | 20 steps, LR=1e-5 | 10/10 → 10/10 | 0% | Target was inference-side bug |
| SimPO/DPO | margin=0.5, MXFP4 | 10/10 → 9/10 | −3% | SFT component degraded model |
| Logit distillation (pruned→full) | 500 steps, cached top-K | 0.69 top-1 agreement | 0% | No eval improvement despite good KL |
| KL distillation (full fine-tune) | sparse KL loss | 0% accuracy | — | Catastrophic forgetting |
| GRPO length penalty | β_len varies | −2 to −4 problems | −20% | Teaches "bail early" |
| GRPO shaped reward | floor + length tiebreaker | 9/10 | Mixed | Same tradeoff, less severe |
| GRPO pure accuracy | no explicit length signal | 31/32 canary (once) | 0% | Unreproducible; 4-problem eval noise |
| GRPO mean-correct-length | proximity reward | Neutral | −3% | Within noise |
| GRPO KL-constrained | β_KL=0.01 | 10/10 → 10/10 | **−23%** | KL too strong, marginal gains |

We also attempted several inference-side optimizations that did not ship:

| Approach | Goal | Outcome |
|---|---|---|
| Hogwild shared-KV parallel decoding | Lock-free K-parallel inference | Could not handle tool-use start/stop cycles |
| TriAttention KV compression | Reduce KV cache for more agents | Incompatible with Harmony multi-turn tool format |
| TurboQuant inference | FP4 KV cache quantization | Same Harmony integration failure |
| Confidence-guided K allocation | Allocate more attempts to uncertain problems | Built (AUC=0.71), not shipped — insufficient signal |
| Synthetic data (DNA system + ShinkaEvolve) | Generate training problems | System worked but generated problems not used |
| Dewriter LoRA | Rewrite synthetic formulas into competition problems | Trained on gpt-oss-20b, part of synthetic pipeline |
| Nemotron-3 / Qwen-35 | Alternative base models | Briefly evaluated; GPT-OSS clearly stronger on reference set |

### 4.1 The six reward functions

We iterated through six distinct reward designs. The version-to-reward mapping:

| # | Reward function | Outcome |
|---|---|---|
| 1 | Length-primary: shorter = higher reward regardless of correctness | Teaches "bail early"; accuracy collapses on hard problems |
| 2 | **Floor-guaranteed (+1.0) + length bonus** (submitted model) | Worked. Shipped model scored 43.5/50 |
| 3 | Pure accuracy: +1 correct, −1 wrong, −0.5 none | Stable but no token reduction; net neutral vs baseline |
| 4 | Proximity to mean-correct-length + difficulty weighting | Best canary result (29/32); −23% tokens at step 60 |
| 5 | Mean-length proximity without difficulty weighting | Too noisy; −3% within noise |
| 6 | KL-constrained (β=0.01) + pure accuracy | KL strong enough to prevent drift also prevents learning |

**The floor guarantee.** The critical insight, discovered empirically through reward #1 failing: we hypothesize that any reward function where a correct trace can score net-negative incentivizes the model to skip verification and guess. Our submitted model's reward guarantees all correct traces receive advantage ≥ +1.0:

```python
baseline = mean_length_of_correct_traces
length_bonus = 0.3 * clamp(1.0 - trace_length / baseline, min=0.0)
advantage_correct = 1.0 + length_bonus   # range: [1.0, 1.3], never negative
advantage_wrong   = -0.5 - 0.3 * (trace_length / baseline)
advantage_none    = -0.3 - 0.2 * (trace_length / baseline)
```

Key invariants: `worst_correct (+1.0) > best_wrong (-0.5)` — correctness always dominates length. Also `worst_unfinished (-0.9) > worst_wrong (-1.4)` — running out of context while still trying is penalized less harshly than confidently submitting a wrong answer after a long trace.

This distinguishes our approach from GRPO-LEAD [1], which uses exponential decay `r = exp(-α × (len - mean) / σ)` that can push correct-but-long traces below zero. DRPO [2] identified the same fundamental flaw — GRPO's group-relative advantage can assign negative advantages to correct-but-long answers — and solved it by decoupling positive/negative normalization. Our floor guarantee achieves a similar effect through simpler reward engineering.

### 4.2 Why SFT fails (expanded)

The most robust finding across our experiments: SFT on gold reasoning traces reduces pass@K on this model in every configuration we tested. Three mechanisms contribute:

1. **Distribution mismatch.** Gold traces come from different models (or different temperature settings of the same model). Their token-level distribution differs from GPT-OSS's native reasoning distribution. SFT pulls the policy toward the gold distribution, which scored high under the generating model but scores lower under GPT-OSS's value function.

2. **Diversity collapse.** Cross-entropy training reduces output diversity — the model becomes more confident in a narrower set of continuations. Pass@K benefits directly from diversity; reducing it reduces majority-vote quality even when per-attempt accuracy appears stable.

3. **Strategy disruption.** We hypothesize that the RL training that produced GPT-OSS-120B discovered specific reasoning strategies encoded jointly across attention and experts. SFT on different reasoning strategies may disrupt these rather than adding capability.

We also attempted Hogwild parallel decoding, TriAttention KV compression, and TurboQuant FP4 KV cache — all failed to integrate with GPT-OSS's proprietary multi-turn tool-use format (Harmony), which requires exact token-level alignment across code-execution boundaries. Any optimization touching the KV cache or generation loop must account for tool-use interrupts.

### 4.3 The LoRA capacity ceiling

Rank-$r$ LoRA provides $r$ learnable directions in weight space. We observed that with 2 problems per step × 8 rollouts, rank-16 accuracy peaked around step 20, after which further training degraded earlier gains: accuracy on one problem improved while another regressed.

Our hypothesis for this behavior: each step produces gradient vectors competing for $r$ learnable directions. For rank-16, all directions may be allocated by step ~20, after which new gradients must overwrite earlier ones. This would explain why accuracy *oscillated between problems* rather than declining uniformly — directional competition in a saturated subspace rather than random noise. Rank-64 appeared to extend this runway to ~80 steps, consistent with $4r$ scaling, though we present this as an empirical observation from a small number of runs.

A potential solution is iterative LoRA merging (merge deltas into base, reinitialize fresh LoRA, resume) — we implemented this but did not use it in the submitted model.

### 4.4 Learning curves across variants (post-submission experiments)

We trained 8 GRPO variants, each with different reward functions, learning rates, and LoRA configurations. Training metrics (loss, mean reward, mean tokens per rollout) are logged every step. Key observations from the learning curves (see Figure 2):

| Reward variant | Steps | Avg Reward | Reward σ | Avg Tokens | Notes |
|---|---|---|---|---|---|
| Length penalty | 92 | 0.515 | 0.273 | 10,590 | Tokens dropped but accuracy collapsed |
| Shaped reward | 30 | 0.724 | 0.243 | 12,410 | Better reward, still fragile |
| Pure accuracy | 51 | 0.683 | 0.263 | 15,224 | Stable accuracy, no token reduction |
| Pure accuracy (higher LR) | 39 | 0.721 | **0.225** | 16,788 | Lowest variance, highest reward |
| Mean-length proximity | 55 | 0.500 | **0.299** | 13,839 | Noisiest reward, least stable |
| Proximity + difficulty weight | 50 | 0.637 | **0.300** | 15,024 | Best canary (29/32); −23% at step 60 |
| Difficulty-weighted | 52 | 0.555 | 0.266 | 13,325 | Hard problems downweight easy signal |
| KL-constrained (β=0.01) | 61 | 0.586 | 0.280 | 14,133 | Token reduction but fragile |

Reward signal variance directly correlated with training instability. The submitted model's floor-guaranteed reward (reward #2) maintained high reward (0.80 mean) with moderate variance (~0.24), while noisier designs (mean-length: 0.30, proximity: 0.30) produced oscillating eval results. Submission count on the leaderboard showed no correlation with private scores above 40.5 — teams with 50+ submissions averaged 40.52, identical to the 21–50 group — suggesting that iterative submission tuning hit a hard ceiling that training could potentially bypass.

### 4.5 Rank-16 vs rank-64 comparison (post-submission)

Our first GRPO runs used rank-16 LoRA. Eval accuracy at step 20 was often strong but degraded by step 40–50 as the rank-16 subspace saturated. Switching to rank-64 extended useful training from ~20 to ~80 steps. The eval logs confirm this:

| Step | Rank-16 correct/32 | Rank-64 correct/32 |
|---|---|---|
| 20 | 19/32 (59%) | 22/32 (69%) |
| 40 | 18/32 (56%) | 20/32 (63%) |
| 60 | 13/32 (41%) ← degraded | 19/32 (59%) |
| 80 | 9/32 (28%) ← collapsed | 18/32 (56%) |

Note that rank-64 step-20 starts at 22/32 — the same as baseline. The rank-64 run did not *improve* accuracy; it *prevented collapse*. Across all runs, no checkpoint reliably beat baseline on the full eval. Rank-64's contribution is stability, not improvement. This empirically validates the $4r$ runway scaling for the collapse boundary.

## 5. Inference-Side Experiments (Not Shipped)

We attempted three inference-side optimizations, none of which made it into the submitted model:

- **Expert pruning (128→100)** via REAP [14] saved ~10 GB VRAM, enabling 16 concurrent agents instead of 8. However, pruning perturbed the residual stream, increasing tokens per attempt by 19–62%. The pruned model scored 35/50 vs. unpruned at 40/50 (public) — the attention-uncertainty tax exceeded the sampling gain. We attempted attention recalibration via GRPO on the pruned model but could not fully recover the damage. **Pruning was reverted for the final submission.**
- **Expert offloading** (47 iterations) was architecturally incompatible with vLLM's CUDA graph capture — graphs capture fixed tensor addresses while offloading mutates them.
- **Post-submission experiments** with rank-64 LoRA and proximity+difficulty reward on the unpruned base produced −23% token reduction on the canary, but were not validated on the full set due to budget constraints (§6.6).

## 6. Results

### 6.1 Final configuration
- Base: GPT-OSS-120B, 128 experts, unpruned (pruning reverted after recalibration experiments)
- Training: GRPO with floor-guaranteed reward (§4.1, reward #2), rank-16 attention-only LoRA [11], 20 steps, merged at step 20. We submitted this early checkpoint due to Kaggle GPU unavailability in the competition's final days and exhausted submission slots; later experiments (§4.4, §4.5) explored rank-64 and alternative rewards but could not be submitted.
- Inference: 8 concurrent agents, vLLM with MXFP4 weights + FP8 KV cache

**Private leaderboard: 43.5/50** (26th / 4,138 total teams, top 0.63%, solo; 26th / 3,451 scored teams after post-competition disqualifications, 0.5 points from 1st place).

**Model artifact availability:** The 65.4 GB merged weights previously uploaded to Kaggle (`gpt-oss-120b-grpo-v3`, corresponding to the step-20 merge of the rank-16 attention-only LoRA into unpruned 128-expert `openai/gpt-oss-120b`) were removed after the competition to free Kaggle storage quota. All training and inference code (`train.py`, `harness.py`, `kernels/`), hyperparameters (`configs/`), goldilocks-filtered training data (`data/`), and training/canary evaluation logs (`results/`) are published in this repository so the full stack can be reproduced directly from the public `openai/gpt-oss-120b` base weights.

### 6.2 Leaderboard analysis and attribution limitations

The competition had 4,138 total teams and 3,451 scored teams on the final private leaderboard (after post-competition disqualifications). The private score distribution (Figure 7) shows a median of 40.0. Our score of 43.5 places us at 26th (top 0.63% of all 4,138 teams; top 0.75% of 3,451 scored teams; 43.5 was shared with 26 other teams, ranked 5th–31st).

**Public-private decorrelation.** Public scores above 40 were effectively uncorrelated with private scores. The 25 teams that reached public 44 averaged 40.5 on private, with zero holding 44. Teams with high submission counts overwhelmingly regressed — the top of public was an overfit cluster. Our public score of 40 is the open-notebook ecosystem's normal range; our private placement reflects not chasing the public leaderboard.

**Baseline comparison.** Our notebook is a fork of a widely-used public notebook that scored 42 on the public leaderboard with the same harness and unmodified weights. The cleanest population-level comparison is the 493 teams that scored 40 on public (the open-notebook ecosystem's normal range, which our public score matched). These teams averaged 40.5 on private; we scored 43.5 — a +3.0 delta. Most of these teams used the same or similar harness with minor prompt differences; the primary variable is model weights.

**What we cannot determine.** This is a single submission on a single private realization. We did not run multi-seed ablations because the private set is not available for re-evaluation, and proper ablation would require ~160 H100-hours (10 seeds × 2 models × 50 problems × 8 attempts at ~10 min each). The +3.0 delta vs the public=40 cohort mean (40.5) is consistent with several hypotheses: a small positive GRPO effect plus favorable variance, a larger GRPO effect, or no GRPO effect plus favorable variance alone. We present the result and the contributions; we do not claim training caused the placement.

For reference, among the 493 teams with our public score (40/50), only 7 reached 43.5+ on private (Figure 8). The mean for this group was 40.5.

### 6.3 Submitted model training details

The submitted model was trained for 20 steps using the floor-guaranteed reward (§4.1, reward #2). Each step consisted of multiple problems × K=8 rollouts per problem, so 20 steps represents approximately 40–80 problems seen and 320–640 total rollouts generated — not 20 gradient updates on 20 samples. Canary evaluations at step 10 and step 20:

| Eval | Correct/32 | Mean tokens (correct) | vs Baseline |
|---|---|---|---|
| **Baseline** (pre-training) | 22 (±7 variance) | 20,454 | — |
| Step 10 | 28 | 18,599 | −9.1% |
| **Step 20 (submitted)** | **28** | **17,248** | **−15.7%** |

The +6 accuracy delta (22→28) is within the ±7 canary noise band (§6.5). The −15.7% token reduction is more informative as a continuous variable, and is corroborated by the aggregate analysis below.

### 6.3.1 Token reduction is consistent across all GRPO variants

Across 8 GRPO training runs spanning 6 reward designs and 29 canary evaluations, **7 of 8 runs produced consistent token reduction across all evaluated checkpoints** (mean −19% vs baseline, range −5% to −54%).

| Category | Runs | Mean token reduction | Range |
|---|---|---|---|
| **Implicit length only** (unfinished penalty, no explicit length term) | 2 | −12.5% | −9% to −22% |
| **Explicit + implicit length signal** (floor-guaranteed, proximity, KL) | 5 | −22.4% | −5% to −54% |
| **All GRPO runs** | 7/8 consistent reduction | −19.4% | −5% to −54% |

**Important caveat:** all 8 runs included the −0.5 unfinished-trace penalty (context exhaustion vs +1.0 for correct), so we have no true length-free baseline. The consistency across runs reflects a shared implicit pressure toward shorter traces. Variants with explicit length terms roughly doubled the compression, consistent with the explicit signal acting additively on top of the implicit penalty. The hardest canary problem (a295e9) showed the largest reduction, while the medium-tier problem (26de63) compressed most consistently across variants.

This is reproducible in-sample evidence that GRPO training at sub-canonical perturbation scales (0.016% ΔW) can shape the model toward shorter correct traces. Whether this compression generalizes proportionally to the held-out problem distribution is the question we cannot resolve from competition data alone (§6.2).

### 6.4 LoRA norm analysis: did 20 steps actually change the model?

A natural skepticism: can 20 steps of training meaningfully affect a 120B-parameter model? We answer with the adapter norm analysis. GPT-OSS-120B stores expert (MoE) weights in MXFP4 but **attention weights in native BF16** — no quantization, no fake-quant noise. The LoRA adapter trains directly on these BF16 attention weights, so the gradient signal is clean.

Analysis of the submitted step-20 adapter (288 tensors, rank-16):

| Projection | Mean B-norm | Mean delta norm (B×A) |
|---|---|---|
| Q (query) | 0.012 | 0.0075 |
| K (key) | 0.005 | 0.0027 |
| V (value) | 0.005 | 0.0026 |
| O (output) | 0.010 | 0.0062 |

The perturbation is sub-canonical — ~0.016% of base weight magnitude, roughly 6× below the effective fine-tuning range reported in Hu et al. [11] (10⁻³ to 10⁻²) and ~100× below activation-steering detection thresholds. However, the Q/O vs K/V asymmetry (2.5× larger updates on Q and O) is structurally consistent with attention recalibration rather than random noise, and we present it as a single-seed observation without claiming it isolates a specific mechanistic effect.

**In-sample behavioral evidence.** The 28/29 token-reduction consistency rate (§6.3.1) — including variants with *no* length signal — establishes that this perturbation scale is sufficient for GRPO to shape behavior. This is in-sample evidence that "training did something measurable." Whether the behavioral shift generalizes proportionally to held-out accuracy is the separate question addressed by the leaderboard delta in §6.2, which remains at the n=1 resolution limit.

### 6.5 Canary reliability caveat

The 4-problem canary was useful for direction-finding but unreliable for precise measurement. Step-20 evaluations across different runs on the *same checkpoint* produced: 22, 26, 27, 29, 31 correct out of 32 — ±7 variance on 32 samples. The pure-accuracy reward once scored 31/32 at step 20, the highest canary result ever, but this was not reproducible.

In later experiments with the proximity+difficulty reward (reward #4), rank-64 training produced −23% token reduction at step 60 on the canary. This was not validated on the full set due to budget constraints, but the LoRA norm trajectory was self-correcting (sublinear growth at rank-64) — suggesting stable convergence over longer runs at lower LR.

### 6.6 What we'd test if we ran it again

The in-sample length reduction was reproducible; whether it translates to held-out gains is unresolved. The experiments we'd run:

1. **Lower LR (5e-6), rank-64, 200+ steps on the full 745-problem dataset.** The rank-64 run showed sublinear norm growth — self-correcting gradient behavior that rank-16 never achieved. At 5e-6 this extends to 500+ steps without saturation.
2. **Merge-and-restart cycles with mean-length reward.** Each cycle bakes compression into base weights and frees LoRA capacity. Three cycles of 60 steps each could compound compression while maintaining accuracy through fresh capacity.
3. **Full 50-problem validation at each merge point.** Budget for full eval at every merge boundary, not the 4-problem canary that oscillated ±7 on 32 samples.

### 6.7 Comparison with state of the art

The private leaderboard distribution (3,451 scored teams out of 4,138 total, Figure 7):

| Score | Teams | Cumulative |
|---|---|---|
| 44.0 | 4 | 4 |
| 43.5 | 27 | 31 (us) |
| 43.0 | 72 | 103 |
| 42.5 | 147 | 250 |
| 42.0 | 274 | 524 |
| 41.0–41.5 | 764 | 1,288 |
| 40.0–40.5 | 638 | 1,926 |
| <40.0 | 1,525 | 3,451 |

The top 4 teams scored 44.0/50 — only +0.5 above us. The gap between 1st and 26th place (our assigned rank within the 27-team 43.5 tie group) was a single half-problem across 50 problems scored twice.

- **DeepSeek-R1 distillation** approaches, which dominated AIMO2, were not competitive here because GPT-OSS-120B's native reasoning is already stronger on this problem set than most frontier models.
- A competing team noted that "simple inverse-entropy voting with 3-line prompts" outperformed complex inference strategies (verbose prompts −9, Bayesian voting −11, self-refinement −4 problems). This aligns with our finding that inference engineering matters more than training.

## 7. Discussion

### 7.1 On the limits of RLVR fine-tuning

In our experience, the fine-tuning sweet spot for RL-trained models at ceiling appears narrow — most interventions we tried degraded performance. SFT, DPO, SimPO, distillation, and 4 of 6 GRPO reward variants all produced at best noise around baseline on the full evaluation. A competitor's independent observation that "the sweet spot of FT is very narrow for this model" matches our experience.

However, the mean-correct-length reward function was qualitatively different: it produced consistent compression on the canary without accuracy collapse, and the rank-64 LoRA norm trajectory was self-correcting. We hypothesize that the sweet spot may exist for *trace compression specifically* — not capability expansion — and may require (a) the right reward function (mean-length normalization, not length penalty), (b) sufficient LoRA rank to prevent saturation, and (c) enough compute for low-LR convergence over the full problem set. Our budget constrained (c).

This aligns with the RLVR literature: reinforcement learning from verifiable rewards compresses the model's existing search distribution (pass@100 → pass@K) but does not expand its capability boundary. The productive direction is not "solve more problems" but "solve the same problems faster" — freeing time budget for additional attempts.

In post-submission experiments, we tested KL penalties (β=0.01 and β=0.003) to prevent policy drift — both either prevented learning or were insufficient. Higher-rank LoRA provided stability more effectively than KL constraints.

### 7.2 The structural impossibility of ablation

No participant in this competition can make clean causal claims about training interventions. The evaluation structure — 100 problems split 50/50 into public and private, T=1.0 sampling with non-deterministic inference, ~10 minutes per problem at K=8 on H100 — makes proper ablation prohibitively expensive. A controlled comparison (10 seeds × 2 models × 50 problems) requires ~160 H100-hours (~$300–600) per checkpoint pair, and the private set is not available for re-evaluation. The public and private problem sets have not been released. The leaderboard is a tournament outcome, not a controlled experiment, and the appropriate response is calibrated language about what the data can and cannot support.

### 7.3 What we would do differently

1. **Skip SFT entirely.** After 3 months of inference optimization, we spent a month on SFT/DPO/distillation — all degraded accuracy. We should have gone directly to GRPO.
2. **Invest in a larger eval set.** Our 4-problem canary (drawn from the 10 publicly available reference problems) oscillated ±7 between evaluations of the same checkpoint. The public and private test sets are not available, so we had no way to evaluate on the full 50-problem distribution. Generating a larger synthetic eval set matched to the competition's difficulty distribution would have given more reliable signal.
3. **Start GRPO with rank-64 and the floor-guaranteed reward.** We spent weeks iterating through reward functions at rank-16 before discovering the floor guarantee and the saturation ceiling. The final submitted configuration could have been the first one tried.

### 7.4 Open questions

- Does the fragility generalize to other RL-trained models, or is it specific to the GPT-OSS training recipe?
- Would rank-128 provide further runway, or do other saturation effects intervene?
- Is the "attention as steering wheel, experts as engine" framing correct at a mechanistic level?

## 8. Bug Taxonomy

We document six distinct bugs encountered during training, each of which has likely tripped other practitioners. Concise before-and-after code snippets grounded in `train.py` and `kernels/qat_all.py` appear in Appendix B.

**Bug #1 — Phantom expert gradients.** When training attention-only LoRA on the MXFP4-quantized model, expert LoRA parameters with `requires_grad=True` caused gradients to flow through the fake-quantization straight-through estimator even when `EXPERT_LR=0`. The computational graph at training time did not match the inference graph, and attention gradients became corrupted. Fix: explicitly `requires_grad_(False)` on all `qat_*` expert LoRA parameters when they are frozen (`train.py`). *Impact: 10/10 → 6/10 regression eliminated.*

**Bugs #2–4** (code snippets in Appendix B):
- **Bug #2 — Gradient checkpointing & `index_add_` in MoE expert routing:** CUDA `index_add_` uses non-deterministic atomic adds and in-place mutation breaks autograd if applied to shared buffers under reentrant gradient checkpointing. In the released stack, we pair non-reentrant checkpointing (`use_reentrant=False` in `train.py`) with accumulating `next_states.index_add_(0, gather_indices, dn_out.to(hidden_states.dtype))` into a freshly allocated `next_states = torch.zeros_like(hidden_states)` (`kernels/qat_all.py`) and frozen expert LoRAs (noting that bitwise determinism would require a deterministic scatter/gather reduction if training experts directly).
- **Bug #3 — LoRA weight decay:** default AdamW weight decay (`0.1` in HF Trainer / `0.01` in PyTorch) suppresses small LoRA `B`-matrix norms (fix: explicit `weight_decay=0.0`).
- **Bug #4 — 8-bit optimizer quantization error:** `bitsandbytes.AdamW8bit` quantizes small LoRA momentum/variance states to noise (fix: full-precision FP32 `torch.optim.AdamW`, which uses only ~1.2 GB at rank 64).

**Bug #5 — SFT degrades accuracy.** Supervised fine-tuning on gold reasoning traces — even high-quality traces from stronger models — reduced accuracy in 3 of 3 experiments. Our hypothesis: the model's native reasoning strategy is a local optimum of RL training; token-level cross-entropy pushes the model toward a different strategy that may score lower on the actual metric.

**Bug #6 — "Shortest correct trace" advantage selection.** Our early diverse-selection and advantage logic favored the shortest correct trace as the exemplar, giving it the highest advantage weight. But the shortest correct traces are often short because they *skipped verification and got lucky* — they guessed correctly without confirming. Training on these teaches "skip verification" globally, which is catastrophic on hard problems where verification is the only path to correctness. Problem dd7f5e expanded +87% in tokens at the step-90 full eval — the model had learned to guess, fail, backtrack, and retry rather than verify incrementally. Fix: use mean correct-trace length as the baseline, not minimum, paired with the `+1.0` floor guarantee. *This bug is more insidious than all five above because it produces a plausible-looking improvement on easy problems while silently destroying hard-problem performance.*

## 9. Conclusion

The floor guarantee — ensuring all correct traces receive advantage ≥ +1.0 regardless of length — is the single most important design decision in our GRPO reward function. Any reward where a correct trace can score negative teaches the model to skip verification, which is catastrophic for hard problems. Our submitted model used this floor-guaranteed reward for 20 steps of rank-16 LoRA training and scored 43.5/50 (26th / 4,138 total teams, top 0.63%, solo; 26th / 3,451 scored teams, +3.0 above the public=40 cohort mean). Most other interventions (SFT, DPO, distillation, length-penalty GRPO) were destructive.

We release a complete training stack that runs GRPO on a 65 GB MoE model using two consumer GPUs, with six training bugs, the LoRA saturation mechanism, and the open question of whether the in-sample length reduction generalizes to held-out accuracy at longer training horizons. We cannot make strong causal claims about our leaderboard placement from a single submission — but the infrastructure, the reward-design findings, and the negative results are reproducible regardless. Our hope is that the next practitioner facing this regime spends their time on the scientific question, not on rediscovering that `AdamW8bit` quantizes LoRA optimizer state to garbage.

---

## Appendices

### A. Full Reproducibility Recipe

**Hardware:** 2× GPUs with ≥80 GB VRAM each. We used RTX PRO 6000 WS (96 GB) at ~$2–4/hr on vast.ai. 400 GB disk minimum.

**Step 1: Install dependencies**
```bash
pip install -r requirements.txt
# Grouped GEMM for MoE training (required for Blackwell GPUs)
pip install grouped_gemm
# Unsloth for efficient LoRA (install without deps to avoid conflicts)
pip install unsloth unsloth_zoo --no-deps
```

**Step 2: Download GPT-OSS-120B (~60 GB)**
```bash
pip install huggingface_hub[hf_xfer] hf_transfer
HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download openai/gpt-oss-120b --local-dir models/base
```

**Step 3: Prepare training data**
```bash
# Use bundled goldilocks-filtered data (200 pre-tiered training problems + 5 canary eval problems):
ls data/problems.jsonl data/eval_problems.jsonl data/reference.csv

# To regenerate from your own Harmony traces, update GOLDEN_V5 / REFERENCE_CSV / OUTPUT_DIR
# at the top of data_prep.py and run:
python data_prep.py
```

**Step 4: Launch training**
```bash
# Load config profile (configs/length_reduction.env for rank-16 or configs/recovery.env for rank-64)
set -a && source configs/recovery.env && set +a

# Set model path and launch
MODEL=models/base python train.py
```

Training logs to `output/loss_curve.csv` (`step,loss,reward,tokens,n_valid,elapsed`) and runs inline canary evaluations every `EVAL_EVERY` steps, logging to `output/eval_log.csv`. Monitor with:
```bash
tail -f output/loss_curve.csv
# Key metrics: reward should hover 0.5–0.8, tokens 10K–20K
```

**Step 5: Merged weights and standalone evaluation**
Every `SYNC_EVERY` steps, `train.py:sync_lora_to_vllm()` saves a versioned LoRA adapter to `output/adapter_step_{step:04d}/` and merges attention LoRA deltas on CPU into `<dirname(MODEL)>/grpo-merged` (e.g., `models/grpo-merged` when `MODEL=models/base`), then restarts the rollout vLLM pool while leaving the GPU 0 training LoRA and AdamW state intact.

To run standalone evaluation of the merged model (or a saved adapter) on the 10-problem AIMO3 reference set using `harness.py` (which launches vLLM and Jupyter tool sandboxes automatically):
```bash
# Evaluate merged weights on data/reference.csv
MODEL=models/grpo-merged SKIP_LORA=1 REFERENCE_CSV=data/reference.csv python harness.py

# Or evaluate a saved LoRA checkpoint directly on top of the base model
MODEL=models/base LORA_PATH=output/checkpoint-20 REFERENCE_CSV=data/reference.csv python harness.py
```

**Expected runtimes** (2× RTX PRO 6000 WS):
- Model download: ~10 minutes (with `hf_transfer`)
- Training (80 steps, rank-64): ~5 hours
- LoRA merge + vLLM restart: ~90 seconds per sync
- Canary eval (4 problems × 8 samples, automatic every `EVAL_EVERY` steps): ~15 minutes

**Total reproduction time: ~6 hours** from bare instance to trained model.

### A.1 Complete hyperparameter reference

| Parameter | Length Reduction (Run 1) | Recovery (Run 2) | Notes |
|---|---|---|---|
| `RANK` | 16 | 64 | LoRA rank |
| `ALPHA` | 16 | 64 | LoRA scaling factor |
| `LR` | 2e-5 | 8e-5 | AdamW learning rate |
| `K` | 8 | 8 | Rollouts per problem |
| `N_PROBLEMS` | 4 | 10 | Rollout concurrency scaling (`workers = K * N_PROBLEMS`) |
| `MAX_STEPS` | 200 | 200 | Total training steps |
| `MAX_TOKENS` / `MAX_SEQ` | 40960 | 40960 | Max sequence length (`train.py` default: 52000) |
| `SYNC_EVERY` | 10 | 10 | CPU LoRA merge → vLLM reload interval |
| `SAVE_EVERY` | 25 | 10 | Checkpoint interval |
| `EVAL_EVERY` | 999 (off) | 10 | Inline canary eval interval |
| `KL_BETA` | 0.0 | 0.0 | KL penalty (off) |
| `SKIP_SHORT` | 1 | 1 | Skip <4K token problems |
| `GPU0_ROLLOUTS` / `DUAL_VLLM` | 0 | 1 | Share GPU 0 for vLLM rollouts between steps |
| `QUEUE_BEFORE_TRAIN` | N/A | 20 | Rollout queue target |
| `LENGTH_TARGET_RATIO` | 0.60 | 0.60 | Target length multiplier for >=12K mean traces |
| Optimizer | AdamW (fp32) | AdamW (fp32) | `weight_decay=0.0` |
| Gradient checkpointing | On (`use_reentrant=False`) | On (`use_reentrant=False`) | Required for VRAM budget |
| Padding buckets | 4K, 8K, 16K, 32K, 49K, 52K | 4K, 8K, 16K, 32K, 49K, 52K | Capped by `MAX_SEQ`; limits Triton autotune shapes |

### B. The Six Bugs in Code

Each bug below pairs the failure pattern from early runs with the fix implemented in the released codebase (`train.py`, `kernels/qat_all.py`).

**Bug #1 — Phantom expert gradients (`train.py`)**
```python
# Before: expert QAT LoRA params left with requires_grad=True even with EXPERT_LR=0
patch_mxfp4_model_for_qat(model, rank=RANK, alpha=ALPHA, model_path=MODEL, skip_fake_quant=True)

# After: explicitly freeze all expert QAT parameters so gradients never enter expert STE paths
patch_mxfp4_model_for_qat(model, rank=RANK, alpha=ALPHA, model_path=MODEL, skip_fake_quant=True)
for n, p in model.named_parameters():
    if "qat_" in n:
        p.requires_grad_(False)
```

**Bug #2 — Gradient checkpointing & `index_add_` in MoE expert routing (`train.py`, `kernels/qat_all.py`)**
```python
# Before: reentrant checkpointing (use_reentrant=True) + mutating shared buffers across
# non-deterministic CUDA index_add_ recomputation

# After: non-reentrant checkpointing + fresh output allocation per forward + frozen experts
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

# Inside kernels/qat_all.py:_make_mxfp4_expert_forward:
next_states = torch.zeros_like(hidden_states)
...
next_states.index_add_(0, gather_indices, dn_out.to(hidden_states.dtype))
```

**Bug #3 — AdamW default weight decay suppressing LoRA B-norms (`train.py`)**
```python
# Before: default weight_decay (0.01 in PyTorch / 0.1 in HF Trainer) decays small LoRA B matrices toward 0
optimizer = torch.optim.AdamW(trainable_params, lr=LR)

# After: zero weight decay on attention LoRA adapters
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0
)
```

**Bug #4 — 8-bit optimizer quantization error on LoRA states (`train.py`)**
```python
# Before: 8-bit quantization noise dominates small (~1e-3) LoRA updates
optimizer = bnb.optim.AdamW8bit(trainable_params, lr=LR, weight_decay=0.0)

# After: full-precision FP32 AdamW (~0.3 GB state at r=16, ~1.2 GB at r=64)
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0
)
```

**Bug #5 — SFT overwrites RL-discovered strategies**
```python
# Before: token-level cross-entropy on external/gold traces collapses pass@K diversity
loss = F.cross_entropy(logits.view(-1, vocab), labels.view(-1), ignore_index=-100)

# After: Dr.GRPO advantage-weighted update over on-policy/near-on-policy rollouts (train.py)
nll_sum = _liger_ce(_lm_head_w, h, labels)
rollout_loss = torch.clamp(adv_t * nll_sum / MAX_TOKENS, -5.0, 5.0)
```

**Bug #6 — "Shortest correct trace" advantage selection (`train.py:compute_length_advantages`)**
```python
# Before: selecting shortest correct trace (min length) rewards lucky unverified guesses
exemplar = min(correct_rollouts, key=lambda r: r["tokens"])

# After: anchor length bonus to mean correct length with a hard +1.0 floor for all correct traces
mean_len = lengths[correct].mean().item()
target_len = mean_len * LENGTH_TARGET_RATIO if mean_len >= 12000 else mean_len
proximity = (1.0 - (lengths - target_len).abs() / target_len).clamp(0.0, 1.0)
correct_mag = 1.0 + 0.3 * proximity  # guaranteed >= +1.0 for every verified-correct trace
```

### C. Hyperparameter Tables

Summary of training runs and reward variants appears in §4.4, with runnable environment profiles in `configs/length_reduction.env` (rank-16) and `configs/recovery.env` (rank-64) and full flag reference in Appendix A.1.

### D. Released Per-Problem Canary & Training Logs

All 8 training runs (`v3`, `v4`, `v5`, `v5lr`, `v7`, `v8`, `v9`, `v10`) are published under `results/`:
- **`results/eval_log_{ver}.csv`** — per-step, per-problem canary results across the 4 held-out reference problems (`dd7f5e`, `424e18`, `a295e9`, `26de63`), recording `step, id, correct, wrong, none, avg_correct_tok, avg_wrong_tok, elapsed`.
- **`results/loss_curve_{ver}.csv`** — per-step training telemetry (`step, loss, reward, tokens, n_valid, elapsed`).

*(Competition public and private 50-problem test sets are closed/unreleased by Kaggle, so per-problem results are reported on the published AIMO3 reference set.)*

### E. Repo Structure

```
aimo3-grpo/
├── README.md                  # Overview, verified results, and quick start
├── train.py                   # Dr.GRPO training loop + inline canary eval (run_eval)
├── harness.py                 # Competition inference harness (vLLM + Harmony + Jupyter tool sandbox)
├── data_prep.py               # Problem set tiering & preparation script
├── requirements.txt           # Python dependencies
├── kernels/
│   ├── flex_attention_gptoss.py  # FlexAttention sliding-window + learned attention-sink
│   ├── mxfp4_triton.py           # Fused Triton MXFP4 dequantization & fake-quant kernels
│   └── qat_all.py                # MXFP4 loader, QAT hooks, and hybrid grouped-GEMM forward
├── configs/
│   ├── length_reduction.env   # Run 1 profile: rank-16, LR=2e-5
│   └── recovery.env           # Run 2 profile: rank-64, LR=8e-5, dual-vLLM
├── data/
│   ├── problems.jsonl         # 200 goldilocks-filtered training problems (short/med/long tiers)
│   ├── eval_problems.jsonl    # 5 canary eval problems (4 used in training eval loop)
│   └── reference.csv          # 10-problem published AIMO3 reference set
├── results/                   # Loss curves & canary eval logs for 8 runs (v3, v4, v5, v5lr, v7–v10)
├── figures/                   # Paper figures + figures/generate_figures.py
└── docs/
    └── writeup.md             # This document
```

### F. Bibliography

[1] **GRPO-LEAD**: Li et al., "GRPO-LEAD: Length-Dependent Accuracy Reward for Reinforcement Learning from Verifiable Rewards," arXiv:2504.09696, April 2025. *Introduces exponential decay reward relative to mean correct length. Our work differs by guaranteeing a +1.0 floor for all correct traces.*

[2] **DRPO**: "Decoupled Reward Policy Optimization," arXiv:2510.04474, October 2025. *Identifies that GRPO can assign negative advantages to correct-but-long answers; decouples positive/negative normalization. Achieved 77% length reduction with 1.1% accuracy loss.*

[3] **Dr.GRPO**: "Dr-GRPO: Debiased and Robust Group Relative Policy Optimization," arXiv:2503.20783, March 2025. *Documents length normalization bias in standard GRPO (1/|o| favoring short responses) and introduces constant normalization (1/C).*

[4] **DAPO**: "DAPO: Dynamic Advantage Policy Optimization," arXiv:2503.14476, March 2025. *Dynamic sampling to remove flat-reward samples; decoupled clipping; per-token normalization across batch.*

[5] **DeepSeek-R1**: Guo et al., "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning," arXiv:2501.12948, January 2025. *Demonstrated GRPO at scale with rule-based rewards; 71% AIME 2024; pioneered β=0 (no KL penalty).*

[6] **DeepSeekMath**: Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models," arXiv:2402.03300, February 2024. *Original GRPO formulation; demonstrated 50% memory reduction vs PPO.*

[7] **NovaSky "Think Less, Achieve More"**: Luo et al., "Towards Efficient Reasoning: A Journey from NovaSky to SkyThought," January 2025. *Uses shortest-vs-longest correct preference pairs + SimPO for length reduction. 30–57% length reduction without accuracy loss.*

[8] **LoRA Without Regret**: Thinking Machines Lab, 2025. *Constant LR for LoRA training; rank-64 for SFT, rank-16 for preference optimization; manual dequantization for bf16 attention.*

[9] **AIMO2 Winners**: Chen et al., "Solving Math Competition Problems with Open Models," arXiv:2504.16891, April 2025. *Reference standard for AIMO writeups.*

[10] **Liger Kernel**: Hsu et al., "Liger Kernel: Efficient Triton Kernels for LLM Training," 2024. *Fused linear cross-entropy that avoids materializing the full logit tensor.*

[11] **LoRA**: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," arXiv:2106.09685, 2021. *Low-rank adapter training.*

[12] **Flash Attention**: Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness," arXiv:2205.14135, 2022.

[13] **StreamingLLM**: Xiao et al., "Efficient Streaming Language Models with Attention Sinks," arXiv:2309.17453, 2023. *Attention-sink pattern used by GPT-OSS.*

[14] **REAP**: "REAP: Runtime Expert Activation Pruning for Mixture-of-Experts Models," 2025. *Saliency-based expert pruning used in our 128→100 experiments.*

---

## Figures

Figures 4, 7, and 8 are checked into `figures/`; Figures 1–5 and 7 can be regenerated from `results/` and published leaderboard counts via `python figures/generate_figures.py`.

1. **Figure 1 — Pass@K curves** — per-attempt success probability vs pass@K at K=8 (§2.3)
2. **Figure 2 — Learning curves across variants** — loss, mean reward, mean tokens/rollout for all 8 training runs (§4.4)
3. **Figure 3 — Token-accuracy Pareto frontier** — reward vs tokens scatter across training variants (§4.4)
4. **Figure 4 — VRAM budget waterfall** — the 93 GB stacking chart ([figures/fig4_vram_waterfall.png](../figures/fig4_vram_waterfall.png), §3.2)
5. **Figure 5 — Eval accuracy over training** — rank-16 canary accuracy by step (§4.5)
6. **Figure 6 — Submitted model training** — per-step reward and tokens for the 20-step submitted run (§6.3)
7. **Figure 7 — Private leaderboard distribution** — full competition score histogram + top tier zoom ([figures/fig7_leaderboard.png](../figures/fig7_leaderboard.png), §6.7)
8. **Figure 8 — Base model comparison** — teams with public=40 private score distribution ([figures/fig8_base_model_comparison.png](../figures/fig8_base_model_comparison.png), §6.2)
