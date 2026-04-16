"""
Flex Attention with Sink Tokens for gpt-oss (training only).

Standalone module — no Unsloth dependency. Uses PyTorch's native flex_attention
with compiled block masks for O(N) memory instead of O(N²).

Based on Unsloth's implementation (unsloth_zoo/flex_attention/attention_sink.py)
with fixes for Blackwell SM 12.0 and standalone operation.

Key design:
- Sink token at KV position 0 (zero-padded K/V row)
- score_mod replaces score at kv_idx=0 with learned sink weight
- block_mask with _compile=True avoids O(N²) memory in create_block_mask
- Separate masks for full-attention (causal+sink) and SWA (sliding+sink)

Usage:
    from flex_attention_gptoss import patch_attention_for_training

    # After model loading + PEFT, patch all attention layers:
    patch_attention_for_training(model)
"""

import torch
import torch.nn.functional as F
import functools
import os

from torch.nn.attention.flex_attention import (
    flex_attention as _flex_attention,
    create_block_mask as _create_block_mask,
)

# ═══════════════════════════════════════════════════════════════════════════════
# Compile flex_attention for fused Triton kernels
# ═══════════════════════════════════════════════════════════════════════════════

_torch_compile_options = {
    "epilogue_fusion": True,
    "max_autotune": True,
    "shape_padding": True,
    "trace.enabled": os.environ.get("FLEX_COMPILE_DEBUG", "0") == "1",
    "triton.cudagraphs": False,
}

# Compile flex_attention with dynamic=True.
# Workaround for PyTorch 2.8 Inductor 'Symbol.get_device' bug on Blackwell:
# Monkey-patch Symbol to add get_device() returning 'cuda' so the lowering pass
# doesn't crash on symbolic shapes.
import torch.fx.experimental.symbolic_shapes as _sym_mod
_SymbolCls = getattr(_sym_mod, 'SymInt', None) or type(torch.tensor(1).shape[0])
if not hasattr(_SymbolCls, 'get_device'):
    _SymbolCls.get_device = lambda self: torch.device('cuda')
import sympy as _sympy
if not hasattr(_sympy.core.symbol.Symbol, 'get_device'):
    _sympy.core.symbol.Symbol.get_device = lambda self: torch.device('cuda')

compiled_flex_attention = torch.compile(
    _flex_attention, dynamic=True, options=_torch_compile_options
)
# Fallback for gradient checkpointing (FX tracing can't trace through torch.compile)
uncompiled_flex_attention = _flex_attention


# ═══════════════════════════════════════════════════════════════════════════════
# Mask functions for gpt-oss attention patterns
# ═══════════════════════════════════════════════════════════════════════════════

def causal_mask_with_sink(batch, head, q_idx, kv_idx):
    """Full causal attention with sink at position 0.
    KV position 0 is the sink (always visible). Real KV starts at position 1.
    Shift q_idx+1 to account for the sink offset."""
    causal = (q_idx + 1) >= kv_idx
    sink = kv_idx == 0
    return causal | sink


@functools.lru_cache
def generate_sliding_window_with_sink(window_size: int):
    """Sliding window attention with sink at position 0.
    Uses < window_size (not <=) per GPT-OSS/HuggingFace convention."""
    def sliding_window(batch, head, q_idx, kv_idx):
        causal = (q_idx + 1) >= kv_idx
        windowed = (q_idx + 1) - kv_idx < window_size
        sink = kv_idx == 0
        return (causal & windowed) | sink
    sliding_window.__name__ = f"sliding_window_{window_size}_sink"
    return sliding_window


# ═══════════════════════════════════════════════════════════════════════════════
# Score mod for learned sink weights
# ═══════════════════════════════════════════════════════════════════════════════

@functools.lru_cache
def generate_sink_score_mod(sink_weights: torch.Tensor):
    """Add learned sink weight at kv_idx=0 (sink position).

    Since K[0]=zeros, QK score at kv_idx=0 is already 0. Adding sink_weight
    gives the same effect as replacing the score.

    DO NOT replace with torch.where — it produces NaN gradients under gradient
    checkpointing recomputation (the branch condition confuses autograd on
    Blackwell/PyTorch 2.8). The additive form is mathematically equivalent
    and grad-safe. This was debugged and validated experimentally.
    """
    def sink_score_mod(score, batch, head, q_idx, kv_idx):
        is_sink = (kv_idx == 0).to(score.dtype)
        return score + is_sink * sink_weights[head].to(score.dtype)
    return sink_score_mod


# ═══════════════════════════════════════════════════════════════════════════════
# Block mask creation with _compile=True (O(N) memory, not O(N²))
# ═══════════════════════════════════════════════════════════════════════════════

@functools.lru_cache(maxsize=64)
def _get_block_mask(mask_mod_name, Q_LEN, KV_LEN, device_str):
    """Cached compiled block mask creation. The _compile=True flag is CRITICAL —
    without it, create_block_mask materializes the full N×N mask (72GB at 16K)."""
    if "sliding_window" in mask_mod_name:
        ws = int(mask_mod_name.split("_")[2])
        mask_fn = generate_sliding_window_with_sink(ws)
    else:
        mask_fn = causal_mask_with_sink

    device = torch.device(device_str)
    return _create_block_mask(
        mask_fn, None, None, Q_LEN, KV_LEN,
        device=device, _compile=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Main attention function
# ═══════════════════════════════════════════════════════════════════════════════

def flex_attention_with_sink(
    self_attn,
    query,      # [B, H_q, S, D]
    key,        # [B, H_kv, S, D]
    value,      # [B, H_kv, S, D]
    scale=None,
    sliding_window=None,
):
    """
    Flex attention with learned sink token for gpt-oss training.

    Prepends a zero KV row at position 0 (the sink slot). The score_mod
    replaces the QK score at kv_idx=0 with the learned sink weight. Since
    V[0]=0, attending to the sink produces no output — it just absorbs
    "junk" attention mass via the softmax normalization.

    Memory: O(N) via compiled block masks (not O(N²)).
    Only for training — inference needs KV cache handling (not implemented).
    """
    assert hasattr(self_attn, 'sinks'), "Attention module must have 'sinks' parameter"
    sink_weights = self_attn.sinks
    enable_gqa = getattr(self_attn, 'num_key_value_groups', 1) != 1
    if scale is None:
        scale = getattr(self_attn, 'scaling', None) or (self_attn.head_dim ** -0.5)

    bsz, heads_Q, qlen_Q, dim = query.shape
    _, heads_KV, qlen_KV, _ = key.shape

    # Prepend zero KV row as sink position
    key_padded = torch.cat([key.new_zeros(bsz, heads_KV, 1, dim), key], dim=2)
    value_padded = torch.cat([value.new_zeros(bsz, heads_KV, 1, dim), value], dim=2)

    # Select mask: sliding window or full causal
    sliding_window = sliding_window or getattr(self_attn, 'sliding_window', None)
    if isinstance(sliding_window, int) and sliding_window != 0:
        mask_name = f"sliding_window_{sliding_window}_sink"
    else:
        mask_name = "causal_sink"

    # Get compiled block mask (cached, O(N) memory)
    block_mask = _get_block_mask(mask_name, qlen_Q, qlen_KV + 1, str(key.device))

    # Get score_mod for this layer's sink weights
    score_mod = generate_sink_score_mod(sink_weights)

    # Use compiled flex_attention for fused Triton kernels (~20x faster).
    # The torch.where NaN bug was in score_mod, not in compilation.
    attn_output = compiled_flex_attention(
        query,
        key_padded,
        value_padded,
        block_mask=block_mask,
        score_mod=score_mod,
        enable_gqa=enable_gqa,
        scale=scale,
    )

    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output


# ═══════════════════════════════════════════════════════════════════════════════
# Model patching helper
# ═══════════════════════════════════════════════════════════════════════════════

def _make_flex_attn_forward(attn_module):
    """Create a patched forward that uses flex_attention_with_sink."""
    from transformers.models.gpt_oss.modeling_gpt_oss import apply_rotary_pos_emb

    head_dim = attn_module.head_dim
    num_heads = attn_module.config.num_attention_heads
    num_kv_heads = attn_module.config.num_key_value_heads

    def patched_forward(hidden_states, position_embeddings=None, attention_mask=None,
                        past_key_values=None, cache_position=None, **kwargs):
        B, S, _ = hidden_states.shape
        q = attn_module.q_proj(hidden_states).view(B, S, num_heads, head_dim).transpose(1, 2)
        k = attn_module.k_proj(hidden_states).view(B, S, num_kv_heads, head_dim).transpose(1, 2)
        v = attn_module.v_proj(hidden_states).view(B, S, num_kv_heads, head_dim).transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        attn_out = flex_attention_with_sink(attn_module, q, k, v)
        attn_out = attn_out.reshape(B, S, -1)
        return attn_module.o_proj(attn_out), None

    return patched_forward


def patch_attention_for_training(model):
    """Patch all attention layers to use flex_attention_with_sink.
    Call AFTER PEFT so the projections go through LoRA."""
    import re
    pat = re.compile(r"layers\.(\d+)\.self_attn$")

    inner = model
    for attr in ['base_model', 'model', 'model']:
        if hasattr(inner, attr):
            inner = getattr(inner, attr)
            if hasattr(inner, 'layers'):
                break

    n_patched = 0
    for layer in inner.layers:
        if hasattr(layer, 'self_attn'):
            # Save original forward for eval_guard (flex doesn't support KV cache / generate)
            layer.self_attn._original_forward = layer.self_attn.forward
            layer.self_attn.forward = _make_flex_attn_forward(layer.self_attn)
            n_patched += 1

    print(f"Patched {n_patched} attention layers with flex_attention_with_sink")
    return n_patched
