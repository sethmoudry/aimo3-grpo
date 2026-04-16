"""Fused Triton kernels for MXFP4 QAT training.

Replaces _fake_mxfp4_gpu() and dequant_mxfp4_to_bf16() from qat_all.py with
single-kernel implementations that eliminate intermediate HBM traffic.

Kernel A: fused_fake_mxfp4_kernel — fake quantize BF16 → MXFP4 → BF16 in one pass
Kernel B: fused_dequant_mxfp4_kernel — unpack uint8 + scales → BF16 in one pass

Drop-in replacements: same signatures, bit-exact output vs PyTorch reference.
"""

import torch
import triton
import triton.language as tl


# ═══════════════════════════════════════════════════════════════════════════════
# KERNEL A: Fused Fake MXFP4 Quantization
# ═══════════════════════════════════════════════════════════════════════════════
#
# Replaces _fake_mxfp4_gpu: 7 CUDA kernels → 1 Triton kernel, 384MB intermediates → 0
# Algorithm: load BF16 → FP32 → block amax → E8M0 scale → normalize → quantize
#            via nested comparisons → dequantize → store BF16
#
# E2M1 representable values: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
# Midpoint thresholds for round-to-nearest: {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 32 * 32}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 64 * 32}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 128 * 32}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 256 * 32}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 512 * 32}, num_warps=8),
    ],
    key=["n_elements"],
)
@triton.jit
def fused_fake_mxfp4_kernel(
    input_ptr,
    output_ptr,
    n_elements,
    GROUP_SIZE: tl.constexpr,  # 32 (MXFP4 block size)
    BLOCK_SIZE: tl.constexpr,  # autotuned, must be multiple of GROUP_SIZE
):
    pid = tl.program_id(0)
    start = pid * BLOCK_SIZE
    offsets = start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # Load BF16 → FP32 for precision
    x = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    # Reshape to groups of GROUP_SIZE for per-block processing
    x_grouped = tl.reshape(x, (BLOCK_SIZE // GROUP_SIZE, GROUP_SIZE))

    # Per-block amax and E8M0 scale
    amax = tl.max(tl.abs(x_grouped), axis=1, keep_dims=True)  # [n_groups, 1]
    # descale = amax / 6.0, then E8M0: ceil(log2(descale)), clamped to [-127, inf)
    descale = amax / 6.0
    # Use -127.0 as floor for log2 (handles amax=0 → log2(0)=-inf → clamped to -127)
    e8m0_exp = tl.math.ceil(tl.maximum(tl.math.log2(descale), -127.0))
    scale = tl.math.exp2(e8m0_exp)  # [n_groups, 1]

    # Normalize
    w_norm = x_grouped / scale  # [n_groups, GROUP_SIZE]

    # Extract sign and absolute value
    w_abs = tl.abs(w_norm)
    w_sign = tl.where(w_norm >= 0, 1.0, -1.0)

    # Quantize via nested tl.where (E2M1 round-to-nearest midpoints)
    # Values: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    # Midpoints: {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}
    w_quant = tl.where(
        w_abs > 5.0, 6.0,
        tl.where(
            w_abs > 3.5, 4.0,
            tl.where(
                w_abs > 2.5, 3.0,
                tl.where(
                    w_abs > 1.75, 2.0,
                    tl.where(
                        w_abs > 1.25, 1.5,
                        tl.where(
                            w_abs > 0.75, 1.0,
                            tl.where(
                                w_abs > 0.25, 0.5,
                                0.0,
                            )
                        )
                    )
                )
            )
        )
    )

    # Dequantize: apply sign and scale back
    w_deq = w_quant * w_sign * scale

    # Flatten and store as BF16
    w_flat = tl.reshape(w_deq, (BLOCK_SIZE,))
    tl.store(output_ptr + offsets, w_flat.to(tl.bfloat16), mask=mask)


# ═══════════════════════════════════════════════════════════════════════════════
# KERNEL B: Fused MXFP4 Dequantization
# ═══════════════════════════════════════════════════════════════════════════════
#
# Replaces dequant_mxfp4_to_bf16: 5 CUDA kernels → 1 Triton kernel, 128MB intermediates → 0
# Algorithm: load packed uint8 → unpack nibbles → decode E2M1 via nested comparisons
#            → load scale byte → exp2(scale - 127) → multiply → store BF16
#
# Packing order (NVIDIA convention): low nibble = even index, high nibble = odd index
# PyTorch reference: stack([low, high], dim=-1).reshape(..., n*2)
# So output order is: [low_0, high_0, low_1, high_1, ...]

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_COL": 16}, num_warps=4),
        triton.Config({"BLOCK_COL": 32}, num_warps=4),
        triton.Config({"BLOCK_COL": 64}, num_warps=4),
        triton.Config({"BLOCK_COL": 128}, num_warps=8),
    ],
    key=["n_packed_cols"],
)
@triton.jit
def fused_dequant_mxfp4_kernel(
    packed_ptr,         # [n_rows, n_packed_cols] uint8
    scales_ptr,         # [n_rows, n_scale_cols] uint8
    output_ptr,         # [n_rows, n_packed_cols * 2] bf16
    n_packed_cols,      # number of packed uint8 columns
    n_scale_cols,       # number of scale columns (= n_packed_cols // 16)
    packed_row_stride,  # stride between rows in packed tensor
    scales_row_stride,  # stride between rows in scales tensor
    output_row_stride,  # stride between rows in output tensor
    BLOCK_COL: tl.constexpr,  # packed columns per program
):
    row_id = tl.program_id(0)
    col_block = tl.program_id(1)

    col_offsets = col_block * BLOCK_COL + tl.arange(0, BLOCK_COL)
    col_mask = col_offsets < n_packed_cols

    # Load packed bytes for this row
    packed_ptrs = packed_ptr + row_id * packed_row_stride + col_offsets
    packed = tl.load(packed_ptrs, mask=col_mask, other=0).to(tl.int32)

    # Unpack nibbles: low = even index, high = odd index (NVIDIA convention)
    low = packed & 0x0F     # even positions in output
    high = (packed >> 4) & 0x0F  # odd positions in output

    # Decode E2M1 for low nibble
    low_sign = tl.where(low >= 8, -1.0, 1.0)
    low_mag_idx = low & 7
    low_mag = tl.where(
        low_mag_idx == 0, 0.0,
        tl.where(low_mag_idx == 1, 0.5,
        tl.where(low_mag_idx == 2, 1.0,
        tl.where(low_mag_idx == 3, 1.5,
        tl.where(low_mag_idx == 4, 2.0,
        tl.where(low_mag_idx == 5, 3.0,
        tl.where(low_mag_idx == 6, 4.0, 6.0)))))))
    low_val = low_sign * low_mag

    # Decode E2M1 for high nibble
    high_sign = tl.where(high >= 8, -1.0, 1.0)
    high_mag_idx = high & 7
    high_mag = tl.where(
        high_mag_idx == 0, 0.0,
        tl.where(high_mag_idx == 1, 0.5,
        tl.where(high_mag_idx == 2, 1.0,
        tl.where(high_mag_idx == 3, 1.5,
        tl.where(high_mag_idx == 4, 2.0,
        tl.where(high_mag_idx == 5, 3.0,
        tl.where(high_mag_idx == 6, 4.0, 6.0)))))))
    high_val = high_sign * high_mag

    # Compute scale for each packed byte.
    # Each block of 32 output values shares one scale.
    # 32 output values = 16 packed bytes, so scale_idx = col_offset // 16
    scale_col = col_offsets // 16
    scale_ptrs = scales_ptr + row_id * scales_row_stride + scale_col
    scale_byte = tl.load(scale_ptrs, mask=col_mask, other=0).to(tl.float32)
    scale = tl.math.exp2(scale_byte - 127.0)

    # Apply scale to both nibble values
    low_scaled = (low_val * scale).to(tl.bfloat16)
    high_scaled = (high_val * scale).to(tl.bfloat16)

    # Store interleaved: [low_0, high_0, low_1, high_1, ...]
    # Output position for packed byte at col_offset:
    #   low  → 2 * col_offset
    #   high → 2 * col_offset + 1
    out_base = output_ptr + row_id * output_row_stride
    out_low_offsets = col_offsets * 2
    out_high_offsets = col_offsets * 2 + 1
    out_col_limit = n_packed_cols * 2

    tl.store(out_base + out_low_offsets, low_scaled, mask=col_mask & (out_low_offsets < out_col_limit))
    tl.store(out_base + out_high_offsets, high_scaled, mask=col_mask & (out_high_offsets < out_col_limit))


# ═══════════════════════════════════════════════════════════════════════════════
# PYTHON WRAPPERS
# ═══════════════════════════════════════════════════════════════════════════════

@torch.compiler.disable()
def fake_mxfp4_triton(W: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Fused fake MXFP4 quantization. Drop-in replacement for _fake_mxfp4_gpu.

    Single Triton kernel: read BF16 → quantize → dequantize → write BF16.
    Zero intermediate HBM allocations.
    """
    W_contig = W.contiguous()
    n_elements = W_contig.numel()
    # Pad to multiple of block_size if needed
    assert n_elements % block_size == 0, f"numel ({n_elements}) must be divisible by block_size ({block_size})"
    output = torch.empty_like(W_contig)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    fused_fake_mxfp4_kernel[grid](W_contig, output, n_elements, GROUP_SIZE=block_size)
    return output


class FakeMXFP4Triton(torch.autograd.Function):
    """STE wrapper for Triton fake MXFP4. Identical backward to FakeMXFP4Quantize."""
    @staticmethod
    def forward(ctx, W_bf16, block_size=32):
        return fake_mxfp4_triton(W_bf16, block_size)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def fake_mxfp4(W_bf16, block_size=32, chunk_size=None):
    """Drop-in replacement for qat_all.fake_mxfp4.

    No chunking needed — Triton kernel has zero intermediate allocations.
    chunk_size parameter accepted but ignored for API compatibility.
    """
    return FakeMXFP4Triton.apply(W_bf16, block_size)


# ═══════════════════════════════════════════════════════════════════════════════
# KERNEL C: Fused Dequant + LoRA + Fake Quant
# ═══════════════════════════════════════════════════════════════════════════════
#
# Merges Kernel A + Kernel B + LoRA BMM into a single kernel launch.
# Per output tile [BLOCK_M, BLOCK_N]:
#   1. Dequant: unpack uint8 nibbles → E2M1 → scale → W_base (BF16 in registers)
#   2. LoRA: tiled matmul lora_B[row, r] * lora_A[r, col] → delta (FP32 accum)
#   3. Add: W_merged = W_base + delta * scaling
#   4. Fake quant (optional): per-block-of-32 amax → E8M0 → normalize → round → dequant
#
# Grid: (cdiv(out_dim, BLOCK_M), cdiv(in_dim, BLOCK_N), N_experts)

@triton.jit
def fused_dequant_lora_fakequant_kernel(
    # Dequant inputs
    blocks_ptr,     # [N, out_dim, n_packed_cols] uint8
    scales_ptr,     # [N, out_dim, n_scale_cols] uint8
    # LoRA inputs
    lora_B_ptr,     # [N, out_dim, rank] bf16
    lora_A_ptr,     # [N, rank, in_dim] bf16
    # Output
    output_ptr,     # [N, out_dim, in_dim] bf16
    # Dimensions
    out_dim,        # rows of weight matrix
    in_dim,         # columns of weight matrix (= n_packed_cols * 2)
    n_packed_cols,  # number of packed uint8 columns
    n_scale_cols,   # n_packed_cols // 16
    rank,           # LoRA rank
    # Scaling
    lora_scaling,   # alpha / rank (float)
    # Strides for blocks [N, out_dim, n_packed_cols]
    stride_blk_n, stride_blk_row, stride_blk_col,
    # Strides for scales [N, out_dim, n_scale_cols]
    stride_sc_n, stride_sc_row, stride_sc_col,
    # Strides for lora_B [N, out_dim, rank]
    stride_lb_n, stride_lb_row, stride_lb_r,
    # Strides for lora_A [N, rank, in_dim]
    stride_la_n, stride_la_r, stride_la_col,
    # Strides for output [N, out_dim, in_dim]
    stride_out_n, stride_out_row, stride_out_col,
    # Constexpr
    BLOCK_M: tl.constexpr,   # 64 — rows per tile
    BLOCK_N: tl.constexpr,   # 64 — output cols per tile
    BLOCK_K: tl.constexpr,   # 16 or 32 — LoRA rank tile
    GROUP_SIZE: tl.constexpr, # 32 — MXFP4 block size for fake quant
    SKIP_FQ: tl.constexpr,   # 1 to skip fake quant
):
    pid_m = tl.program_id(0)  # output row block
    pid_n = tl.program_id(1)  # output col block
    expert = tl.program_id(2) # expert index

    # Row and column ranges for this tile
    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # [BLOCK_M]
    col_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # [BLOCK_N]
    row_mask = row_offs < out_dim
    col_mask = col_offs < in_dim

    # ─── Step 1: Dequant ───
    # For each output column, compute packed byte index and nibble position
    packed_byte_idx = col_offs // 2           # [BLOCK_N]
    is_high_nibble = (col_offs % 2)           # [BLOCK_N], 0=low, 1=high
    scale_col_idx = packed_byte_idx // 16     # [BLOCK_N]

    # Base pointers for this expert
    blk_base = blocks_ptr + expert * stride_blk_n
    sc_base = scales_ptr + expert * stride_sc_n

    # Load and decode all rows x cols in this tile
    # We iterate over rows within the tile
    # Accumulator for merged weight (FP32 for precision)
    # We'll build the full BLOCK_M x BLOCK_N tile

    # Load packed bytes: [BLOCK_M, BLOCK_N] — one byte per output col pair
    # packed_ptrs[m, n] = blk_base + row_offs[m] * stride_blk_row + packed_byte_idx[n] * stride_blk_col
    packed_ptrs = (blk_base
                   + row_offs[:, None] * stride_blk_row
                   + packed_byte_idx[None, :] * stride_blk_col)
    tile_mask = row_mask[:, None] & col_mask[None, :]
    packed = tl.load(packed_ptrs, mask=tile_mask, other=0).to(tl.int32)  # [BLOCK_M, BLOCK_N]

    # Unpack the correct nibble based on is_high_nibble
    # low nibble = packed & 0x0F, high nibble = (packed >> 4) & 0x0F
    nibble = tl.where(
        is_high_nibble[None, :] == 1,
        (packed >> 4) & 0x0F,
        packed & 0x0F,
    )  # [BLOCK_M, BLOCK_N]

    # Decode E2M1
    sign = tl.where(nibble >= 8, -1.0, 1.0)
    mag_idx = nibble & 7
    mag = tl.where(
        mag_idx == 0, 0.0,
        tl.where(mag_idx == 1, 0.5,
        tl.where(mag_idx == 2, 1.0,
        tl.where(mag_idx == 3, 1.5,
        tl.where(mag_idx == 4, 2.0,
        tl.where(mag_idx == 5, 3.0,
        tl.where(mag_idx == 6, 4.0, 6.0)))))))
    decoded = sign * mag  # [BLOCK_M, BLOCK_N] in FP32

    # Load scales: [BLOCK_M, BLOCK_N] — same scale for each group of 32 output cols
    scale_ptrs = (sc_base
                  + row_offs[:, None] * stride_sc_row
                  + scale_col_idx[None, :] * stride_sc_col)
    scale_byte = tl.load(scale_ptrs, mask=tile_mask, other=0).to(tl.float32)
    scale = tl.math.exp2(scale_byte - 127.0)

    W_base = decoded * scale  # [BLOCK_M, BLOCK_N] FP32

    # ─── Step 2: LoRA delta ───
    # delta[m, n] = sum_r lora_B[expert, row_offs[m], r] * lora_A[expert, r, col_offs[n]]
    # Tiled inner loop over rank in steps of BLOCK_K
    delta = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    lb_base = lora_B_ptr + expert * stride_lb_n
    la_base = lora_A_ptr + expert * stride_la_n

    for r_start in range(0, rank, BLOCK_K):
        r_offs = r_start + tl.arange(0, BLOCK_K)  # [BLOCK_K]
        r_mask = r_offs < rank

        # lora_B[expert, row_offs, r_offs]: [BLOCK_M, BLOCK_K]
        lb_ptrs = (lb_base
                   + row_offs[:, None] * stride_lb_row
                   + r_offs[None, :] * stride_lb_r)
        lb_tile = tl.load(lb_ptrs,
                          mask=row_mask[:, None] & r_mask[None, :],
                          other=0.0).to(tl.bfloat16)  # [BLOCK_M, BLOCK_K]

        # lora_A[expert, r_offs, col_offs]: [BLOCK_K, BLOCK_N]
        la_ptrs = (la_base
                   + r_offs[:, None] * stride_la_r
                   + col_offs[None, :] * stride_la_col)
        la_tile = tl.load(la_ptrs,
                          mask=r_mask[:, None] & col_mask[None, :],
                          other=0.0).to(tl.bfloat16)  # [BLOCK_K, BLOCK_N]

        # Accumulate: BF16 inputs, FP32 accumulation (tl.dot returns FP32)
        delta += tl.dot(lb_tile, la_tile)  # [BLOCK_M, BLOCK_N]

    # ─── Step 3: Merge ───
    W_merged = W_base + delta * lora_scaling  # [BLOCK_M, BLOCK_N] FP32

    # ─── Step 4: Fake quant (optional) ───
    if SKIP_FQ == 0:
        # Per-block-of-32 along N dimension
        # BLOCK_N must be multiple of GROUP_SIZE (32). With BLOCK_N=64, we have 2 groups.
        # Reshape to [BLOCK_M, BLOCK_N // GROUP_SIZE, GROUP_SIZE]
        n_groups: tl.constexpr = BLOCK_N // GROUP_SIZE
        W_grouped = tl.reshape(W_merged, (BLOCK_M * n_groups, GROUP_SIZE))

        # Per-group amax
        amax = tl.max(tl.abs(W_grouped), axis=1, keep_dims=True)  # [BLOCK_M * n_groups, 1]
        descale = amax / 6.0
        e8m0_exp = tl.math.ceil(tl.maximum(tl.math.log2(descale), -127.0))
        fq_scale = tl.math.exp2(e8m0_exp)  # [BLOCK_M * n_groups, 1]

        # Normalize
        w_norm = W_grouped / fq_scale

        # Quantize via nested tl.where
        w_abs = tl.abs(w_norm)
        w_sign = tl.where(w_norm >= 0, 1.0, -1.0)
        w_quant = tl.where(
            w_abs > 5.0, 6.0,
            tl.where(
                w_abs > 3.5, 4.0,
                tl.where(
                    w_abs > 2.5, 3.0,
                    tl.where(
                        w_abs > 1.75, 2.0,
                        tl.where(
                            w_abs > 1.25, 1.5,
                            tl.where(
                                w_abs > 0.75, 1.0,
                                tl.where(
                                    w_abs > 0.25, 0.5,
                                    0.0,
                                )
                            )
                        )
                    )
                )
            )
        )

        # Dequantize
        w_deq = w_quant * w_sign * fq_scale
        W_merged = tl.reshape(w_deq, (BLOCK_M, BLOCK_N))

    # ─── Store output ───
    out_base = output_ptr + expert * stride_out_n
    out_ptrs = (out_base
                + row_offs[:, None] * stride_out_row
                + col_offs[None, :] * stride_out_col)
    tl.store(out_ptrs, W_merged.to(tl.bfloat16), mask=tile_mask)


@torch.compiler.disable()
def fused_dequant_lora_fakequant(
    blocks: torch.Tensor,    # [N, out_dim, n_packed_cols] uint8
    scales: torch.Tensor,    # [N, out_dim, n_scale_cols] uint8
    lora_A: torch.Tensor,    # [N, rank, in_dim] bf16
    lora_B: torch.Tensor,    # [N, out_dim, rank] bf16
    scaling: float,           # alpha / rank
    skip_fq: bool = False,
) -> torch.Tensor:
    """Fused dequant + LoRA + fake quant in a single Triton kernel.

    Returns: [N, out_dim, in_dim] BF16
    """
    blocks = blocks.contiguous()
    scales = scales.contiguous()
    lora_A = lora_A.contiguous()
    lora_B = lora_B.contiguous()

    N = blocks.shape[0]
    out_dim = blocks.shape[1]
    n_packed_cols = blocks.shape[2]
    in_dim = n_packed_cols * 2
    n_scale_cols = scales.shape[2]
    rank = lora_A.shape[1]

    assert lora_B.shape == (N, out_dim, rank), f"lora_B shape {lora_B.shape} != ({N}, {out_dim}, {rank})"
    assert lora_A.shape == (N, rank, in_dim), f"lora_A shape {lora_A.shape} != ({N}, {rank}, {in_dim})"
    assert rank >= 16, f"rank must be >= 16 for tl.dot (got {rank}). Use rank=16 or 64."

    output = torch.empty((N, out_dim, in_dim), dtype=torch.bfloat16, device=blocks.device)

    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 16  # LoRA rank tile size (min 16 for tl.dot)

    grid = (triton.cdiv(out_dim, BLOCK_M), triton.cdiv(in_dim, BLOCK_N), N)

    fused_dequant_lora_fakequant_kernel[grid](
        blocks, scales,
        lora_B, lora_A,
        output,
        out_dim, in_dim, n_packed_cols, n_scale_cols, rank,
        scaling,
        # Strides for blocks
        blocks.stride(0), blocks.stride(1), blocks.stride(2),
        # Strides for scales
        scales.stride(0), scales.stride(1), scales.stride(2),
        # Strides for lora_B
        lora_B.stride(0), lora_B.stride(1), lora_B.stride(2),
        # Strides for lora_A
        lora_A.stride(0), lora_A.stride(1), lora_A.stride(2),
        # Strides for output
        output.stride(0), output.stride(1), output.stride(2),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        GROUP_SIZE=32,
        SKIP_FQ=0 if not skip_fq else 1,
    )
    return output


class FusedDequantLoRAFQ(torch.autograd.Function):
    """Autograd wrapper for fused dequant + LoRA + fake quant.

    Forward: single Triton kernel for dequant → LoRA → merge → fake_quant
    Backward: STE for fake_quant (identity), standard gradients for LoRA A/B
    """
    @staticmethod
    def forward(ctx, blocks, scales, lora_A, lora_B, scaling, skip_fq):
        ctx.save_for_backward(lora_A, lora_B)
        ctx.scaling = scaling
        return fused_dequant_lora_fakequant(blocks, scales, lora_A, lora_B, scaling, skip_fq)

    @staticmethod
    def backward(ctx, grad_output):
        lora_A, lora_B = ctx.saved_tensors
        # STE: fake_quant gradient is identity, passes through to LoRA params
        # grad_output: [N, out_dim, in_dim]
        # d_lora_B: [N, out_dim, rank] = grad_output @ lora_A^T * scaling
        # d_lora_A: [N, rank, in_dim] = lora_B^T @ grad_output * scaling
        d_lora_B = torch.bmm(grad_output, lora_A.transpose(-1, -2)) * ctx.scaling
        d_lora_A = torch.bmm(lora_B.transpose(-1, -2), grad_output) * ctx.scaling
        return None, None, d_lora_A, d_lora_B, None, None


def fused_dequant_lora_fq(blocks, scales, lora_A, lora_B, scaling, skip_fq=False):
    """Drop-in replacement for dequant + bmm + fake_mxfp4 pipeline.

    Usage:
        W_fq = fused_dequant_lora_fq(blocks, scales, lora_A, lora_B, scaling, skip_fq)
    Replaces:
        W_base = dequant_mxfp4_to_bf16(blocks, scales)
        W_merged = (W_base + torch.bmm(lora_B, lora_A) * scaling).to(bf16)
        W_fq = fake_mxfp4(W_merged) if not skip_fq else W_merged
    """
    return FusedDequantLoRAFQ.apply(blocks, scales, lora_A, lora_B, scaling, skip_fq)


@torch.compiler.disable()
def dequant_mxfp4_to_bf16(weight_uint8: torch.Tensor, scale_uint8: torch.Tensor,
                            block_size: int = 32) -> torch.Tensor:
    """Fused MXFP4 dequantization. Drop-in replacement for qat_all.dequant_mxfp4_to_bf16.

    Single Triton kernel: read packed uint8 + scales → unpack → decode → scale → write BF16.
    Zero intermediate HBM allocations.
    """
    weight_contig = weight_uint8.contiguous()
    scale_contig = scale_uint8.contiguous()

    # Flatten all dims except last into rows
    orig_shape = weight_contig.shape
    n_packed_cols = orig_shape[-1]
    n_rows = weight_contig.numel() // n_packed_cols

    # Output shape: same leading dims, last dim doubled
    out_shape = list(orig_shape)
    out_shape[-1] = n_packed_cols * 2
    output = torch.empty(out_shape, dtype=torch.bfloat16, device=weight_contig.device)

    # Scale columns: 16 packed bytes = 32 output values = 1 scale
    n_scale_cols = n_packed_cols // 16

    # Compute strides for the flattened 2D view
    packed_row_stride = weight_contig.stride(-2) if weight_contig.dim() >= 2 else n_packed_cols
    scales_row_stride = scale_contig.stride(-2) if scale_contig.dim() >= 2 else n_scale_cols
    output_row_stride = n_packed_cols * 2

    # 2D grid: (n_rows, cdiv(n_packed_cols, BLOCK_COL))
    grid = lambda meta: (n_rows, triton.cdiv(n_packed_cols, meta["BLOCK_COL"]))
    fused_dequant_mxfp4_kernel[grid](
        weight_contig, scale_contig, output,
        n_packed_cols, n_scale_cols,
        packed_row_stride, scales_row_stride, output_row_stride,
    )
    return output
