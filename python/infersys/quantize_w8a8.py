"""Offline W8A8 weight quantizer for Qwen3 / Qwen4 Safetensors checkpoints (Lab 5)."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def should_quantize_tensor(name: str, tensor: torch.Tensor) -> bool:
    """TODO(Lab5.3): Decide whether `name` should be quantized to INT8 or kept in BF16.

    Rules:
      - Only 2D `.weight` tensors inside transformer blocks should be quantized
        (e.g. `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
      - Sensitive tensors MUST remain unquantized (BF16/FP32):
          * `embed_tokens`
          * `lm_head`
          * All normalization weights (`layernorm`, `q_norm`, `k_norm`, `model.norm`)
          * Stage-2 MoE `router` / `gate.weight` (routing logits!)
      - Inner contraction dimension `K = tensor.shape[1]` must be divisible by 16 for SM80 IMMA.
    """
    raise NotImplementedError("TODO(Lab5.3): Implement should_quantize_tensor()")


def quantize_weight_per_channel_int8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TODO(Lab5.3): Per-output-channel symmetric INT8 weight quantization.

    Args:
        weight: 2D tensor of shape [N, K] (BF16/FP16/FP32).
    Returns:
        qweight      : [N, K] tensor of dtype `torch.int8` in [-127, 127].
        weight_scale : [N]    tensor of dtype `torch.float32` (`absmax_n / 127.0`).
    """
    raise NotImplementedError("TODO(Lab5.3): Implement quantize_weight_per_channel_int8()")


def export_w8a8_checkpoint(src_dir: str | Path, dst_dir: str | Path) -> dict[str, int]:
    """Convert a BF16 Safetensors directory into an InferSys W8A8 checkpoint directory."""
    src_path = Path(src_dir)
    dst_path = Path(dst_dir)
    dst_path.mkdir(parents=True, exist_ok=True)

    # Copy config & tokenizer JSON metadata files
    for meta_file in src_path.glob("*.json"):
        if meta_file.name != "model.safetensors.index.json":
            shutil.copy2(meta_file, dst_path / meta_file.name)

    single_st = src_path / "model.safetensors"
    if not single_st.exists():
        raise FileNotFoundError(f"Expected {single_st} (or convert shard-by-shard)")

    raw_dict = load_file(str(single_st))
    out_dict: dict[str, torch.Tensor] = {}
    quantized_count = 0
    kept_count = 0

    for name, tensor in raw_dict.items():
        if should_quantize_tensor(name, tensor):
            prefix = name[: -len(".weight")]
            qw, ws = quantize_weight_per_channel_int8(tensor)
            out_dict[f"{prefix}.qweight"] = qw.contiguous().cpu()
            out_dict[f"{prefix}.weight_scale"] = ws.contiguous().cpu()
            quantized_count += 1
        else:
            out_dict[name] = tensor.contiguous().cpu()
            kept_count += 1

    save_file(out_dict, str(dst_path / "model.safetensors"))
    return {"quantized_layers": quantized_count, "kept_tensors": kept_count}
