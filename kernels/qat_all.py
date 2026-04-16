"""QAT-LoRA: GPU-native MXFP4 fake-quant + batched expert LoRA.

Extracted from qat-qlora/archive/qat_e2e_v2.py as standalone module.

Key functions:
- patch_model_for_qat(): Inject batched LoRA + fake MXFP4 on expert MoE layers
- merge_expert_lora(): Merge LoRA deltas into BF16 weights for export
- quantize_to_mxfp4(): Pack BF16 weights to MXFP4 format
- dequant_mxfp4_to_bf16(): Dequantize MXFP4 to BF16
"""

import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

# ═══════════════════════════════════════════════════════════════════════════════
# TRITON KERNEL IMPORTS (required — no PyTorch fallback, it's 5x slower)
# ═══════════════════════════════════════════════════════════════════════════════

try:
    from kernels.mxfp4_triton import (
        fake_mxfp4 as _triton_fake_mxfp4,
        dequant_mxfp4_to_bf16 as _triton_dequant,
        fused_dequant_lora_fq as _triton_fused_dequant_lora_fq,
    )
except ImportError as e:
    raise RuntimeError(
        f"mxfp4_triton import failed: {e}\n"
        "Triton kernels are REQUIRED (PyTorch fallback is 5x slower).\n"
        "Ensure mxfp4_triton.py is in the same directory as qat_all.py."
    ) from e

# Grouped GEMM (required for hybrid forward)
try:
    from grouped_gemm.interface import grouped_gemm as _grouped_gemm_fn
    from grouped_gemm.kernels.tuning import (
        KernelConfigForward, KernelConfigBackward_dX, KernelConfigBackward_dW,
    )
    # Fixed configs for K=2880: BLOCK_SIZE_K=64 (only valid divisor >= 64)
    _GG_FWD_CFG = KernelConfigForward(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64,
                                       num_warps=4, num_stages=3)
    _GG_BW_DX_CFG = KernelConfigBackward_dX(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64,
                                              num_warps=4, num_stages=3)
    _GG_BW_DW_CFG = KernelConfigBackward_dW(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64,
                                              num_warps=4, num_stages=3)
except ImportError as e:
    raise RuntimeError(
        f"grouped_gemm import failed: {e}\n"
        "Grouped GEMM is REQUIRED for hybrid forward.\n"
        "Run setup.sh to install unsloth + grouped_gemm symlink."
    ) from e

# ═══════════════════════════════════════════════════════════════════════════════
# MXFP4 PRIMITIVES
# ═══════════════════════════════════════════════════════════════════════════════

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

_E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
                             dtype=torch.float32)
_E2M1_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
                             dtype=torch.float32)

_DEVICE_LUT_CACHE = {}

def _get_device_luts(device):
    if device not in _DEVICE_LUT_CACHE:
        _DEVICE_LUT_CACHE[device] = {
            'lut': E2M1_LUT.to(device),
            'bounds': _E2M1_BOUNDS.to(device),
            'values': _E2M1_VALUES.to(device),
            'min_val': torch.tensor(-127.0, device=device),
        }
    return _DEVICE_LUT_CACHE[device]


def _pytorch_dequant_mxfp4_to_bf16(weight_uint8, scale_uint8, block_size=32):
    """Dequantize packed MXFP4 weights to BF16. (PyTorch reference implementation)"""
    lut = _get_device_luts(weight_uint8.device)['lut']
    high = (weight_uint8 >> 4) & 0x0F
    low = weight_uint8 & 0x0F
    # NVIDIA nibble convention: even index = low nibble, odd index = high nibble
    unpacked = torch.stack([low, high], dim=-1).reshape(
        *weight_uint8.shape[:-1], weight_uint8.shape[-1] * 2
    )
    values = lut[unpacked.long()]
    exponents = scale_uint8.to(torch.int32) - 127
    scales = torch.pow(2.0, exponents.float())
    num_elements = values.shape[-1]
    num_blocks = num_elements // block_size
    flat_shape = values.shape[:-1]
    values_blocked = values.reshape(*flat_shape, num_blocks, block_size)
    scales_expanded = scales.reshape(*flat_shape, num_blocks, 1)
    result = values_blocked * scales_expanded
    result = result.reshape(*flat_shape, num_elements)
    return result.to(torch.bfloat16)


# ═══════════════════════════════════════════════════════════════════════════════
# GPU-NATIVE FAKE MXFP4 (matches NVIDIA MXFP4QTensor exactly, no CPU roundtrip)
# ═══════════════════════════════════════════════════════════════════════════════

def _fake_mxfp4_gpu(W, block_size=32):
    """Fake-quantize W to MXFP4: quantize then immediately dequantize.
    All ops on GPU tensors. Uses searchsorted for O(1) extra memory.
    Validated to match NVIDIA MXFP4QTensor within 0.00 max_diff."""
    orig_shape = W.shape
    orig_dtype = W.dtype
    W_flat = W.reshape(-1, block_size)
    amax = W_flat.float().abs().max(dim=-1, keepdim=True).values
    descale = amax / 6.0
    cache = _get_device_luts(W.device)
    min_val = cache['min_val']
    e8m0_exp = torch.ceil(torch.maximum(torch.log2(descale), min_val))
    scale = torch.exp2(e8m0_exp)
    W_norm = W_flat / scale
    W_abs = W_norm.abs()
    bounds = cache['bounds']
    values = cache['values']
    idx = torch.searchsorted(bounds, W_abs.contiguous())
    W_quant = values[idx]
    W_quant = W_quant * W_norm.sign()
    W_deq = (W_quant * scale).reshape(orig_shape).to(orig_dtype)
    return W_deq


class FakeMXFP4Quantize(torch.autograd.Function):
    """STE wrapper: forward fake-quantizes, backward passes gradient through."""
    @staticmethod
    def forward(ctx, W_bf16, block_size=32):
        return _fake_mxfp4_gpu(W_bf16, block_size)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None



# Dispatch: Triton kernels only (no PyTorch fallback)
fake_mxfp4 = _triton_fake_mxfp4
dequant_mxfp4_to_bf16 = _triton_dequant
print("[QAT] Using fused Triton kernels for fake_mxfp4 + dequant + fused_dequant_lora_fq")


# ═══════════════════════════════════════════════════════════════════════════════
# MXFP4 PACKING (for export)
# ═══════════════════════════════════════════════════════════════════════════════

def _e2m1_code(absv, sign_neg):
    thresholds = _E2M1_BOUNDS.to(absv.device)
    idx = torch.searchsorted(thresholds, absv.contiguous())
    idx = idx.clamp(max=7)
    is_nonzero = idx > 0
    return idx + (sign_neg & is_nonzero).to(torch.int64) * 8


def quantize_to_mxfp4(W_bf16, block_size=32):
    """Quantize BF16 weights to packed MXFP4 format."""
    assert W_bf16.shape[-1] % block_size == 0
    W = W_bf16.float()
    flat_shape = W.shape[:-1]
    num_blocks = W.shape[-1] // block_size
    W_blocked = W.reshape(*flat_shape, num_blocks, block_size)
    block_max = W_blocked.abs().amax(dim=-1)
    safe_max = block_max.clamp(min=1e-38)
    descale = safe_max / 6.0
    min_val = torch.tensor(-127.0, device=W.device)
    e8m0_exp = torch.ceil(torch.maximum(torch.log2(descale), min_val))
    scale_float = torch.exp2(e8m0_exp)
    scale_byte = (e8m0_exp + 127).clamp(0, 254).to(torch.uint8)
    W_norm = W_blocked / scale_float.unsqueeze(-1).clamp(min=1e-38)
    absv = W_norm.abs()
    sign_neg = W_norm < 0
    codes = _e2m1_code(absv, sign_neg)
    codes = codes.reshape(*flat_shape, num_blocks * block_size)
    assert codes.shape[-1] % 2 == 0
    codes_even = codes[..., 0::2]
    codes_odd = codes[..., 1::2]
    packed = ((codes_odd << 4) | codes_even).to(torch.uint8)
    return packed, scale_byte


# ═══════════════════════════════════════════════════════════════════════════════
# BATCHED QAT LORA PATCH
# ═══════════════════════════════════════════════════════════════════════════════

_EXPERTS_MODULE_RE = re.compile(r"layers\.(\d+)\.mlp\.experts$")


def _download_original_safetensors(base_model_id):
    from huggingface_hub import snapshot_download
    import glob
    path = snapshot_download(base_model_id, allow_patterns=["*.safetensors"])
    files = sorted(glob.glob(f"{path}/**/*.safetensors", recursive=True))
    return files


def _build_safetensors_index(files):
    from safetensors import safe_open
    index = {}
    for f in files:
        with safe_open(f, framework="pt") as sf:
            for key in sf.keys():
                index[key] = f
    return index


def attach_mxfp4_buffers(model, base_model_id="openai/gpt-oss-20b", lazy=False):
    """Attach stacked MXFP4 blocks/scales to each experts module.

    First checks if the model already has blocks/scales as native parameters
    (common when loading gpt-oss directly). If so, reuses them instead of
    downloading again.

    If lazy=True, buffers are stored on CPU and moved to GPU on demand in the
    pre-forward hook, then freed. Saves ~57GB VRAM for 120b.
    """
    count = 0
    reused = 0
    downloaded = 0
    index = None

    for name, module in model.named_modules():
        if not (hasattr(module, 'gate_up_projs') and hasattr(module, 'down_projs')):
            continue
        m = _EXPERTS_MODULE_RE.search(name)
        if not m:
            continue
        layer_idx = int(m.group(1))

        for proj_type in ['gate_up_proj', 'down_proj']:
            existing_blocks = getattr(module, f'{proj_type}_blocks', None)
            existing_scales = getattr(module, f'{proj_type}_scales', None)

            if existing_blocks is not None and existing_scales is not None:
                if lazy:
                    cpu_blocks = existing_blocks.data.reshape(
                        existing_blocks.shape[0], existing_blocks.shape[1], -1).cpu()
                    cpu_scales = existing_scales.data.cpu()
                    if hasattr(module, f'{proj_type}_blocks'):
                        delattr(module, f'{proj_type}_blocks')
                    if hasattr(module, f'{proj_type}_scales'):
                        delattr(module, f'{proj_type}_scales')
                    del existing_blocks, existing_scales
                    module.register_buffer(
                        f'_mxfp4_{proj_type}_blocks', cpu_blocks, persistent=False)
                    module.register_buffer(
                        f'_mxfp4_{proj_type}_scales', cpu_scales, persistent=False)
                else:
                    blocks = existing_blocks.data.reshape(
                        existing_blocks.shape[0], existing_blocks.shape[1], -1)
                    module.register_buffer(
                        f'_mxfp4_{proj_type}_blocks', blocks, persistent=False)
                    module.register_buffer(
                        f'_mxfp4_{proj_type}_scales', existing_scales.data, persistent=False)
                count += 1
                reused += 1
                continue

            if index is None:
                try:
                    from safetensors import safe_open
                    files = _download_original_safetensors(base_model_id)
                    index = _build_safetensors_index(files)
                except Exception as e:
                    print(f"WARNING: Could not download {base_model_id}: {e}")
                    index = {}

            blocks_key = f"model.layers.{layer_idx}.mlp.experts.{proj_type}_blocks"
            scales_key = f"model.layers.{layer_idx}.mlp.experts.{proj_type}_scales"

            if blocks_key not in index or scales_key not in index:
                print(f"WARNING: Missing {blocks_key}")
                continue

            from safetensors import safe_open
            with safe_open(index[blocks_key], framework="pt") as sf:
                blocks = sf.get_tensor(blocks_key)
            with safe_open(index[scales_key], framework="pt") as sf:
                scales = sf.get_tensor(scales_key)

            blocks = blocks.reshape(blocks.shape[0], blocks.shape[1], -1)

            if lazy:
                module.register_buffer(
                    f'_mxfp4_{proj_type}_blocks', blocks.cpu(), persistent=False)
                module.register_buffer(
                    f'_mxfp4_{proj_type}_scales', scales.cpu(), persistent=False)
            else:
                module.register_buffer(
                    f'_mxfp4_{proj_type}_blocks', blocks, persistent=False)
                module.register_buffer(
                    f'_mxfp4_{proj_type}_scales', scales, persistent=False)
            count += 1
            downloaded += 1

        module._mxfp4_lazy = lazy

    mode = "LAZY (CPU offload)" if lazy else "eager (GPU)"
    src = f"reused={reused}, downloaded={downloaded}" if reused > 0 else f"from {base_model_id}"
    print(f"Attached {count} stacked MXFP4 buffer pairs [{mode}] ({src})")
    return count


def _experts_pre_forward_hook(module, args):
    """Batch-compute fake-quantized weights for all experts in one call per proj type."""
    device = args[0].device if len(args) > 0 else next(module.parameters()).device
    lazy = getattr(module, '_mxfp4_lazy', False)
    skip_fq = getattr(module, '_skip_fake_quant', False)
    for proj_type in ['gate_up_proj', 'down_proj']:
        blocks = getattr(module, f'_mxfp4_{proj_type}_blocks')
        scales = getattr(module, f'_mxfp4_{proj_type}_scales')
        blocks_gpu = blocks.to(device, non_blocking=True)
        scales_gpu = scales.to(device, non_blocking=True)
        lora_A = getattr(module, f'qat_{proj_type}_lora_A')
        lora_B = getattr(module, f'qat_{proj_type}_lora_B')

        W_fq = _triton_fused_dequant_lora_fq(
            blocks_gpu, scales_gpu, lora_A, lora_B,
            module.qat_scaling, skip_fq)
        if lazy:
            del blocks_gpu, scales_gpu

        setattr(module, f'_cached_fq_{proj_type}', W_fq)


def _experts_post_forward_hook(module, args, output):
    """Free cached BF16 weights after forward."""
    if module.training:
        for proj_type in ['gate_up_proj', 'down_proj']:
            attr = f'_cached_fq_{proj_type}'
            if hasattr(module, attr):
                delattr(module, attr)


def _make_cached_expert_forward(expert_mod, expert_idx, proj_type, experts_parent):
    """Per-expert forward: F.linear with pre-computed cached weight."""
    def forward(x, *args, **kwargs):
        cache = getattr(experts_parent, f'_cached_fq_{proj_type}')
        W_fq = cache[expert_idx]
        bias = getattr(expert_mod, 'bias', None)
        if isinstance(bias, nn.Parameter):
            return F.linear(x.to(torch.bfloat16), W_fq, bias.to(torch.bfloat16))
        return F.linear(x.to(torch.bfloat16), W_fq, None)
    return forward


def patch_model_for_qat(model, rank=8, alpha=16, base_model_id="openai/gpt-oss-20b",
                        skip_fake_quant=False, lazy_buffers=False):
    """Inject batched LoRA + QAT fake MXFP4 on expert MoE layers.
    48 fake_mxfp4 calls per forward (24 layers x 2 proj types) instead of 1536."""
    attach_mxfp4_buffers(model, base_model_id, lazy=lazy_buffers)

    scaling = alpha / rank
    total_new_params = 0
    num_experts_modules = 0

    for name, module in list(model.named_modules()):
        if not (hasattr(module, 'gate_up_projs') and hasattr(module, 'down_projs')):
            continue
        if not _EXPERTS_MODULE_RE.search(name):
            continue

        num_experts = len(module.gate_up_projs)
        device = next(module.gate_up_projs[0].parameters()).device

        for proj_type, projs in [('gate_up_proj', module.gate_up_projs),
                                  ('down_proj', module.down_projs)]:
            in_f = projs[0].in_features
            out_f = projs[0].out_features

            lora_A = nn.Parameter(torch.empty(num_experts, rank, in_f,
                                              dtype=torch.bfloat16, device=device))
            lora_B = nn.Parameter(torch.zeros(num_experts, out_f, rank,
                                              dtype=torch.bfloat16, device=device))
            nn.init.kaiming_uniform_(lora_A)

            module.register_parameter(f'qat_{proj_type}_lora_A', lora_A)
            module.register_parameter(f'qat_{proj_type}_lora_B', lora_B)
            total_new_params += num_experts * (rank * in_f + rank * out_f)

            for idx, expert in enumerate(projs):
                expert.weight.requires_grad_(False)
                expert.forward = _make_cached_expert_forward(
                    expert, idx, proj_type, module)

        module.qat_scaling = scaling
        module._skip_fake_quant = skip_fake_quant
        module.register_forward_pre_hook(_experts_pre_forward_hook)
        module.register_forward_hook(_experts_post_forward_hook)
        num_experts_modules += 1

    mode = "NO fake_mxfp4 (BF16 LoRA only)" if skip_fake_quant else "with fake_mxfp4"
    print(f"QAT-injected batched LoRA on {num_experts_modules} experts modules "
          f"({total_new_params:,} new params, rank={rank}, alpha={alpha}) — {mode}")
    return model


@torch.no_grad()
def merge_expert_lora(model):
    """Merge batched expert LoRA deltas into BF16 weights for export.
    Works for both NF4 (ModuleList) and MXFP4 (stacked Parameter) models."""
    merged = 0

    for name, module in list(model.named_modules()):
        if not hasattr(module, 'qat_gate_up_proj_lora_A'):
            continue

        is_mxfp4_module = getattr(module, '_is_mxfp4_experts', False)

        for proj_type in ['gate_up_proj', 'down_proj']:
            blocks = getattr(module, f'_mxfp4_{proj_type}_blocks')
            scales = getattr(module, f'_mxfp4_{proj_type}_scales')
            lora_A = getattr(module, f'qat_{proj_type}_lora_A')
            lora_B = getattr(module, f'qat_{proj_type}_lora_B')
            num_experts = blocks.shape[0]

            # Merge per-expert on CPU to avoid OOM (each expert is ~33MB BF16)
            W_merged_list = []
            for e in range(num_experts):
                b = blocks[e].reshape(blocks[e].shape[0], -1)  # [out_dim, n_packed]
                s = scales[e]
                W_e = _pytorch_dequant_mxfp4_to_bf16(b.unsqueeze(0), s.unsqueeze(0))[0]
                delta_e = (lora_B[e].cpu() @ lora_A[e].cpu()) * module.qat_scaling
                W_e = (W_e.cpu() + delta_e).to(torch.bfloat16)
                W_merged_list.append(W_e)
                del b, s, delta_e
            W_merged = torch.stack(W_merged_list)  # [E, out_dim, in_dim] on CPU
            del W_merged_list

            if is_mxfp4_module:
                # MXFP4 model: replace stacked parameter
                setattr(module, proj_type, nn.Parameter(W_merged))
                merged += W_merged.shape[0]
            else:
                # NF4 model: replace per-expert linears
                projs = getattr(module, f'{proj_type}s')  # gate_up_projs / down_projs
                for idx, expert in enumerate(projs):
                    in_f = expert.in_features
                    out_f = expert.out_features
                    bias = getattr(expert, 'bias', None)
                    has_bias = isinstance(bias, nn.Parameter)
                    new_linear = nn.Linear(in_f, out_f, bias=has_bias,
                                           dtype=torch.bfloat16, device=W_merged.device)
                    new_linear.weight.data = W_merged[idx]
                    if has_bias:
                        new_linear.bias.data = bias.data.to(torch.bfloat16)
                    projs[idx] = new_linear
                    merged += 1

    print(f"Merged {merged} expert LoRA layers into BF16 weights")
    return merged


# ═══════════════════════════════════════════════════════════════════════════════
# MXFP4 MODEL SUPPORT (AutoModelForCausalLM loaded, not Unsloth NF4)
# ═══════════════════════════════════════════════════════════════════════════════

def load_mxfp4_model(model_path, device="cuda"):
    """Load MXFP4 model with experts on CPU, everything else on GPU.

    HF's default MXFP4 loading dequantizes ALL experts to BF16 on GPU (~52GB).
    This custom loader keeps expert blocks/scales as uint8 on CPU (~7GB) and
    only loads attention/embeddings/router/layernorms to GPU (~4GB).

    Returns model with expert buffers as _mxfp4_{proj_type}_{blocks|scales}.
    Use with patch_mxfp4_model_for_qat() to inject LoRA + QAT forward.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from safetensors import safe_open
    import glob as glob_mod

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config.quantization_config = None  # Prevent Mxfp4 deserialization
    # Monkey-patch eager attention to use F.scaled_dot_product_attention for O(n) memory
    config._attn_implementation = "eager"

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    files = sorted(glob_mod.glob(f"{model_path}/*.safetensors"))
    if not files:
        files = sorted(glob_mod.glob(f"{model_path}/**/*.safetensors", recursive=True))

    for f in files:
        with safe_open(f, framework="pt") as sf:
            for key in sf.keys():
                tensor = sf.get_tensor(key)
                parts = key.split(".")
                try:
                    mod = model
                    for p in parts[:-1]:
                        mod = getattr(mod, p)
                    attr_name = parts[-1]
                except AttributeError:
                    continue

                if "_blocks" in key or "_scales" in key:
                    # Expert MXFP4 buffers stay as uint8.
                    # GPU_BUFFERS=1 (default): keep on GPU (~47GB uint8). Eliminates PCIe transfers.
                    # GPU_BUFFERS=0: CPU pinned memory. Slower but frees 47GB VRAM.
                    import os as _os
                    if _os.environ.get("GPU_BUFFERS", "1") == "1":
                        mod.register_buffer(f"_mxfp4_{attr_name}", tensor.to(device), persistent=False)
                    else:
                        mod.register_buffer(f"_mxfp4_{attr_name}", tensor.cpu().pin_memory(), persistent=False)
                elif "experts" in key and "bias" not in key:
                    # Expert weight tensors — skip (we use blocks/scales in QAT forward)
                    pass
                else:
                    # Non-expert weights (attention, embeddings, router, layernorms, biases) → GPU BF16
                    t_bf16 = tensor.to(torch.bfloat16).to(device)
                    # Check if it's a registered parameter or buffer
                    is_param = attr_name in dict(mod.named_parameters(recurse=False))
                    if is_param:
                        setattr(mod, attr_name, nn.Parameter(t_bf16, requires_grad=False))
                    else:
                        # Could be a buffer or regular attribute
                        try:
                            mod.register_buffer(attr_name, t_bf16, persistent=True)
                        except Exception:
                            setattr(mod, attr_name, t_bf16)

    # Materialize remaining meta tensors (e.g. inv_freq for rotary embeddings)
    # Skip expert weights — they stay as meta (we use MXFP4 buffers in forward instead)
    for name, param in list(model.named_parameters()):
        if param.device.type == "meta":
            if "experts" in name and ("gate_up_proj" in name or "down_proj" in name) and "bias" not in name:
                continue  # Expert weights handled by QAT forward, leave on meta
            _setattr_nested(model, name, nn.Parameter(
                torch.zeros(param.shape, dtype=torch.bfloat16, device=device), requires_grad=False))
    for name, buf in list(model.named_buffers()):
        if buf.device.type == "meta":
            parts = name.split(".")
            mod = model
            for p in parts[:-1]:
                mod = getattr(mod, p)
            mod.register_buffer(parts[-1], torch.zeros(buf.shape, dtype=torch.bfloat16, device=device))

    # Recompute rotary_emb.inv_freq from config (not stored in safetensors, zeroed by meta materialization)
    dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    base = getattr(config, "rope_theta", 150000.0)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    for module in model.modules():
        if hasattr(module, "inv_freq"):
            module.inv_freq = inv_freq.to(device)

    return model, tokenizer


def _setattr_nested(model, name, value):
    """Set a nested attribute by dotted name."""
    parts = name.split(".")
    mod = model
    for p in parts[:-1]:
        mod = getattr(mod, p)
    setattr(mod, parts[-1], value)


def _load_mxfp4_buffers_from_safetensors(model_path):
    """Build index of MXFP4 blocks/scales from safetensors files."""
    from safetensors import safe_open
    import glob as glob_mod
    files = sorted(glob_mod.glob(f"{model_path}/*.safetensors"))
    if not files:
        files = sorted(glob_mod.glob(f"{model_path}/**/*.safetensors", recursive=True))
    index = {}
    for f in files:
        with safe_open(f, framework="pt") as sf:
            for key in sf.keys():
                if '_blocks' in key or '_scales' in key:
                    index[key] = f
    return index


def _make_mxfp4_expert_forward(module):
    """Create a QAT forward for MXFP4 experts that dequants only active experts.

    Uses hybrid forward: sequential dequant + grouped GEMM (requires Triton + grouped_gemm).
    """
    num_experts = module.num_experts
    alpha = getattr(module, 'alpha', 1.702)
    limit = getattr(module, 'limit', 7.0)

    def _apply_gate(gate_up):
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
        gate = gate.clamp(min=None, max=limit)
        up = up.clamp(min=-limit, max=limit)
        glu = gate * torch.sigmoid(gate * alpha)
        return (up + 1) * glu

    def _hybrid_forward(hidden_states, routing_weights, expert_mask, active_ids, next_states):
        """Hybrid: batched dequant (1 launch for all experts) + grouped GEMM matmuls.

        Batched dequant processes all active experts in one fused kernel launch.
        Grouped GEMM does all expert matmuls in one kernel launch.
        W_gu freed before W_dn allocated to keep memory bounded.
        """
        skip_fq = getattr(module, '_skip_fake_quant', False)
        device = hidden_states.device
        N = len(active_ids)

        # Build token assignments and grouped GEMM routing
        token_lists = []
        topk_lists = []
        m_counts = []
        for expert_idx in active_ids:
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            token_lists.append(token_idx)
            topk_lists.append(top_k_pos)
            m_counts.append(len(token_idx))

        m_sizes = torch.tensor(m_counts, dtype=torch.int32, device=device)
        if m_sizes.sum() == 0:
            return next_states

        gather_indices = torch.cat(token_lists)   # [total_tokens]
        topk_positions = torch.cat(topk_lists)    # [total_tokens]
        gather_idx_i32 = gather_indices.to(torch.int32)

        expert_local_ids = torch.repeat_interleave(
            torch.arange(N, device=device), m_sizes.long()
        )
        bias_global_ids = torch.tensor(active_ids, device=device)[expert_local_ids]

        # routing_weights may be [num_tokens, num_experts] or [num_tokens, topk]
        if routing_weights.shape[1] > N:
            # Full expert scores: index by expert id
            weights_sorted = routing_weights[gather_indices, bias_global_ids]
        else:
            # Already top-k weights: index by topk position
            weights_sorted = routing_weights[gather_indices, topk_positions]

        X_grouped = hidden_states[gather_indices].to(torch.bfloat16)

        # === GATE_UP: batched dequant (1 launch) + grouped GEMM (1 launch) ===
        idx_cpu = torch.tensor(active_ids)
        idx_gpu = idx_cpu.to(device)
        buf_device = module._mxfp4_gate_up_proj_blocks.device
        idx_buf = idx_cpu if buf_device.type == 'cpu' else idx_gpu

        gu_b = module._mxfp4_gate_up_proj_blocks.index_select(0, idx_buf).to(device, non_blocking=True)
        gu_s = module._mxfp4_gate_up_proj_scales.index_select(0, idx_buf).to(device, non_blocking=True)
        gu_lora_A = module.qat_gate_up_proj_lora_A.index_select(0, idx_gpu)
        gu_lora_B = module.qat_gate_up_proj_lora_B.index_select(0, idx_gpu)
        W_gu = _triton_fused_dequant_lora_fq(
            gu_b.reshape(N, gu_b.shape[1], -1), gu_s,
            gu_lora_A, gu_lora_B, module.qat_scaling, skip_fq)
        del gu_b, gu_s, gu_lora_A, gu_lora_B

        gu_out = _grouped_gemm_fn(
            X=X_grouped, W=W_gu, m_sizes=m_sizes, topk=1,
            gather_indices=gather_idx_i32,
            permute_x=False, permute_y=False,
            autotune=False, is_first_gemm=True,
            kernel_config_fwd=_GG_FWD_CFG,
            kernel_config_bwd_dX=_GG_BW_DX_CFG,
            kernel_config_bwd_dW=_GG_BW_DW_CFG,
        )
        del W_gu

        gu_out = gu_out + module.gate_up_proj_bias[bias_global_ids]
        gated = _apply_gate(gu_out)
        del gu_out

        # === DOWN_PROJ: batched dequant (1 launch) + grouped GEMM (1 launch) ===
        buf_device_dn = module._mxfp4_down_proj_blocks.device
        idx_buf_dn = idx_cpu if buf_device_dn.type == 'cpu' else idx_gpu
        dn_b = module._mxfp4_down_proj_blocks.index_select(0, idx_buf_dn).to(device, non_blocking=True)
        dn_s = module._mxfp4_down_proj_scales.index_select(0, idx_buf_dn).to(device, non_blocking=True)
        dn_lora_A = module.qat_down_proj_lora_A.index_select(0, idx_gpu)
        dn_lora_B = module.qat_down_proj_lora_B.index_select(0, idx_gpu)
        W_dn = _triton_fused_dequant_lora_fq(
            dn_b.reshape(N, dn_b.shape[1], -1), dn_s,
            dn_lora_A, dn_lora_B, module.qat_scaling, skip_fq)
        del dn_b, dn_s, dn_lora_A, dn_lora_B

        dn_out = _grouped_gemm_fn(
            X=gated.to(torch.bfloat16), W=W_dn, m_sizes=m_sizes, topk=1,
            gather_indices=gather_idx_i32,
            permute_x=False, permute_y=False,
            autotune=False, is_first_gemm=False,
            kernel_config_fwd=_GG_FWD_CFG,
            kernel_config_bwd_dX=_GG_BW_DX_CFG,
            kernel_config_bwd_dW=_GG_BW_DW_CFG,
        )
        del W_dn, gated

        dn_out = dn_out + module.down_proj_bias[bias_global_ids]
        dn_out = dn_out * weights_sorted.unsqueeze(-1).to(dn_out.dtype)
        next_states.index_add_(0, gather_indices, dn_out.to(hidden_states.dtype))

        return next_states

    def forward(hidden_states, router_indices=None, routing_weights=None):
        orig_shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, orig_shape[-1])
        next_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(router_indices, num_classes=num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        active_ids = [e[0].item() for e in expert_hit if e[0].item() < num_experts]
        if not active_ids:
            return next_states.reshape(orig_shape)

        result = _hybrid_forward(hidden_states, routing_weights, expert_mask, active_ids, next_states)
        return result.reshape(orig_shape)

    return forward


def patch_mxfp4_model_for_qat(model, rank=16, alpha=32, model_path=None,
                                skip_fake_quant=False, **_kwargs):
    """Inject QAT expert LoRA on MXFP4 model loaded via load_mxfp4_model().

    Expects _mxfp4_*_blocks and _mxfp4_*_scales buffers already on the module
    (set by load_mxfp4_model). Injects LoRA params and replaces forward with
    per-expert QAT forward that dequants from CPU buffers on demand.

    If buffers not found, falls back to reading from model_path safetensors.
    """
    scaling = alpha / rank
    total_new_params = 0
    num_patched = 0

    # Fallback: load from safetensors if buffers not already attached
    sf_index = None

    for name, module in list(model.named_modules()):
        m = _EXPERTS_MODULE_RE.search(name)
        if not m:
            continue

        # Check if this module has MXFP4 buffers (from load_mxfp4_model)
        has_buffers = (hasattr(module, '_mxfp4_gate_up_proj_blocks') and
                       hasattr(module, '_mxfp4_down_proj_blocks'))

        if not has_buffers:
            # Fallback: try loading from safetensors
            if sf_index is None and model_path:
                sf_index = _load_mxfp4_buffers_from_safetensors(model_path)
            if not sf_index:
                continue

            layer_idx = int(m.group(1))
            from safetensors import safe_open
            for proj_type in ['gate_up_proj', 'down_proj']:
                bk = f"model.layers.{layer_idx}.mlp.experts.{proj_type}_blocks"
                sk = f"model.layers.{layer_idx}.mlp.experts.{proj_type}_scales"
                if bk not in sf_index:
                    continue
                with safe_open(sf_index[bk], framework="pt") as sf:
                    module.register_buffer(f'_mxfp4_{proj_type}_blocks', sf.get_tensor(bk).cpu().pin_memory(), persistent=False)
                with safe_open(sf_index[sk], framework="pt") as sf:
                    module.register_buffer(f'_mxfp4_{proj_type}_scales', sf.get_tensor(sk).cpu().pin_memory(), persistent=False)
            has_buffers = hasattr(module, '_mxfp4_gate_up_proj_blocks')

        if not has_buffers:
            continue

        layer_idx = int(m.group(1))
        # Get dimensions from blocks: [E, dim1, n_blocks, 16]
        gu_blocks = module._mxfp4_gate_up_proj_blocks
        dn_blocks = module._mxfp4_down_proj_blocks
        num_experts = gu_blocks.shape[0]
        # LoRA params go on GPU (they're small)
        lora_device = "cuda"

        for proj_type, blocks in [('gate_up_proj', gu_blocks), ('down_proj', dn_blocks)]:
            out_dim = blocks.shape[1]
            in_dim = blocks.shape[2] * 32  # n_blocks * block_size (16 packed bytes = 32 values)

            lora_A = nn.Parameter(torch.empty(num_experts, rank, in_dim,
                                              dtype=torch.bfloat16, device=lora_device))
            lora_B = nn.Parameter(torch.zeros(num_experts, out_dim, rank,
                                              dtype=torch.bfloat16, device=lora_device))
            nn.init.kaiming_uniform_(lora_A)

            module.register_parameter(f'qat_{proj_type}_lora_A', lora_A)
            module.register_parameter(f'qat_{proj_type}_lora_B', lora_B)
            total_new_params += num_experts * (rank * in_dim + rank * out_dim)

        module.qat_scaling = scaling
        module._skip_fake_quant = skip_fake_quant
        module._is_mxfp4_experts = True
        module._use_hybrid_forward = True

        # Replace forward with per-expert QAT forward
        module.forward = _make_mxfp4_expert_forward(module)
        num_patched += 1

    mode = "NO fake_mxfp4 (BF16 LoRA only)" if skip_fake_quant else "with fake_mxfp4"
    print(f"QAT-MXFP4 patched {num_patched} expert modules "
          f"({total_new_params:,} new params, rank={rank}, alpha={alpha}) — {mode}, hybrid (sequential dequant + grouped GEMM) forward")
    return model
