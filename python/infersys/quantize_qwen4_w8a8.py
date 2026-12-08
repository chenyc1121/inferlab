"""Shard-streaming W8A8 offline quantizer for Qwen4-35B-A3B (handles 3D packed MoE experts!)."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def should_quantize_qwen4_tensor(name: str, tensor: torch.Tensor) -> str | None:
    """TODO(Lab7.3): Classify Qwen4 tensor quantization mode.

    Returns:
      - `"2d_linear"` for 2D projection weights inside `layers.*` or `mtp.layers.*`
        (`in_proj_*`, `out_proj`, `q/k/v/o_proj`, `index_qk_proj`, `shared_expert.*`,
         `input_mix_weight_*`, `ple.key_proj`, `ple.value_proj`) when `K % 16 == 0`.
      - `"3d_experts"` for 3D packed MoE weights (`*.mlp.experts.gate_up_proj` and
        `*.mlp.experts.down_proj`) of shape `[E, N, K]` when `K % 16 == 0`.
      - `None` (keep unquantized!) for:
          * `model.visual.*` (can be skipped in text-only export)
          * `embed_tokens`, `lm_head`
          * Router & scalar gates (`*.mlp.gate.weight`, `*.shared_expert_gate.weight`,
            `*.block_inject_weight.weight` where N == 4)
          * Conv1d, norms, SSM params (`conv1d`, `norm`, `layernorm`, `A_log`, `dt_bias`)
          * PLE N-gram lookup shards (`*.ple_embedding.*`)
    """
    raise NotImplementedError("TODO(Lab7.3): Implement should_quantize_qwen4_tensor()")


def quantize_3d_experts_per_channel_int8(
    experts_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TODO(Lab7.3): Per-expert, per-output-channel symmetric INT8 quantization.

    Args:
        experts_weight: 3D tensor `[num_experts, out_features, in_features]`.
    Returns:
        qweight      : `[num_experts, out_features, in_features]` (`torch.int8` in [-127, 127])
        weight_scale : `[num_experts, out_features]` (`torch.float32`, `absmax / 127.0`)
    """
    raise NotImplementedError("TODO(Lab7.3): Implement quantize_3d_experts_per_channel_int8()")


def export_qwen4_w8a8_checkpoint(
    src_dir: str | Path,
    dst_dir: str | Path,
    symlink_ple_shards: bool = True,
    drop_vision_tower: bool = True,
) -> dict[str, int]:
    """Stream-convert multi-shard or single-shard Qwen4 checkpoint to W8A8 on disk.

    Note: Symlinks pure PLE N-gram shards (model-00001..00010) instead of copying 40 GB!
    """
    from .quantize_w8a8 import quantize_weight_per_channel_int8

    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    for jf in src.glob("*.json"):
        if jf.name != "model.safetensors.index.json":
            shutil.copy2(jf, dst / jf.name)

    idx_file = src / "model.safetensors.index.json"
    if not idx_file.exists():
        # Single-shard mini Qwen4 checkpoint (used in fast unit tests!)
        raw = load_file(str(src / "model.safetensors"))
        out: dict[str, torch.Tensor] = {}
        q2d, q3d = 0, 0
        for name, t in raw.items():
            if drop_vision_tower and name.startswith("model.visual."):
                continue
            mode = should_quantize_qwen4_tensor(name, t)
            if mode == "2d_linear":
                base = name[: -len(".weight")]
                qw, ws = quantize_weight_per_channel_int8(t)
                out[f"{base}.qweight"] = qw.contiguous().cpu()
                out[f"{base}.weight_scale"] = ws.contiguous().cpu()
                q2d += 1
            elif mode == "3d_experts":
                qw, ws = quantize_3d_experts_per_channel_int8(t)
                out[f"{name}.qweight"] = qw.contiguous().cpu()
                out[f"{name}.weight_scale"] = ws.contiguous().cpu()
                q3d += 1
            else:
                out[name] = t.contiguous().cpu()
        save_file(out, str(dst / "model.safetensors"))
        return {"quantized_2d": q2d, "quantized_3d_experts": q3d}

    # Multi-shard streaming conversion (peak RAM < 1 shard = ~4 GB!)
    index_data = json.loads(idx_file.read_text())
    weight_map: dict[str, str] = index_data["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, s in weight_map.items():
        by_shard.setdefault(s, []).append(k)

    new_weight_map: dict[str, str] = {}
    q2d, q3d = 0, 0
    for shard_name, keys in sorted(by_shard.items()):
        only_ple = all(".ple_embedding.ngram_embedding." in k for k in keys)
        if only_ple and symlink_ple_shards:
            target = dst / shard_name
            if not target.exists():
                os.symlink((src / shard_name).resolve(), target)
            for k in keys:
                new_weight_map[k] = shard_name
            continue

        raw = load_file(str(src / shard_name))
        out_shard: dict[str, torch.Tensor] = {}
        for name, t in raw.items():
            if drop_vision_tower and name.startswith("model.visual."):
                continue
            mode = should_quantize_qwen4_tensor(name, t)
            if mode == "2d_linear":
                base = name[: -len(".weight")]
                qw, ws = quantize_weight_per_channel_int8(t)
                out_shard[f"{base}.qweight"] = qw.contiguous().cpu()
                out_shard[f"{base}.weight_scale"] = ws.contiguous().cpu()
                new_weight_map[f"{base}.qweight"] = shard_name
                new_weight_map[f"{base}.weight_scale"] = shard_name
                q2d += 1
            elif mode == "3d_experts":
                qw, ws = quantize_3d_experts_per_channel_int8(t)
                out_shard[f"{name}.qweight"] = qw.contiguous().cpu()
                out_shard[f"{name}.weight_scale"] = ws.contiguous().cpu()
                new_weight_map[f"{name}.qweight"] = shard_name
                new_weight_map[f"{name}.weight_scale"] = shard_name
                q3d += 1
            else:
                out_shard[name] = t.contiguous().cpu()
                new_weight_map[name] = shard_name
        if out_shard:
            save_file(out_shard, str(dst / shard_name))

    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": new_weight_map}, indent=2)
    )
    return {"quantized_2d": q2d, "quantized_3d_experts": q3d}
