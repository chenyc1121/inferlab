"""Lab 0 Python Grader: End-to-end validation of nanobind bridge, Safetensors & cuBLASLt."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

import infersys
from infersys.torch_utils import from_torch, to_torch


def test_task01_python_tensor_view_and_slice():
    arena = infersys.CudaArenaAllocator(4 * 1024 * 1024)
    src = torch.arange(24, dtype=torch.int32).reshape(4, 6)
    t = from_torch(src, arena)

    assert t.numel() == 24
    assert t.nbytes() == 24 * 4
    assert t.is_contiguous()

    reshaped = t.view([-1, 3])
    assert reshaped.shape == [8, 3]
    assert reshaped.data_ptr == t.data_ptr
    assert torch.equal(to_torch(reshaped), src.reshape(8, 3))

    sliced = t.slice(1, 3)
    assert sliced.shape == [2, 6]
    assert torch.equal(to_torch(sliced), src[1:3])


def test_task02_python_arena_and_pinned():
    arena = infersys.CudaArenaAllocator(8192)
    t0 = arena.allocate_tensor([16], infersys.DType.BF16)
    mark = arena.mark()
    t1 = arena.allocate_tensor([64], infersys.DType.FP32)
    assert t1.data_ptr % 256 == 0
    peak = arena.peak_used
    assert peak >= 256 + 256
    arena.rewind(mark)
    assert arena.used == mark
    assert arena.peak_used == peak
    del t0, t1

    pinned = infersys.PinnedHostAllocator()
    h = pinned.allocate_tensor([32, 32], infersys.DType.BF16)
    assert h.is_cpu
    assert pinned.active_bytes == 32 * 32 * 2
    del h
    assert pinned.active_bytes == 0


def test_task03_multishard_safetensors_bit_exact(tmp_path: Path):
    """Verify multi-shard HF index loading matches safetensors.torch bit-for-bit."""
    shard1_tensors = {
        "model.embed_tokens.weight": torch.randn(64, 128, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.randn(128, dtype=torch.float32),
    }
    shard2_tensors = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(128, 128, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate_proj.weight_int8": torch.randint(
            -127, 127, (256, 128), dtype=torch.int8
        ),
    }
    save_file(shard1_tensors, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file(shard2_tensors, str(tmp_path / "model-00002-of-00002.safetensors"))

    weight_map = {}
    for k in shard1_tensors:
        weight_map[k] = "model-00001-of-00002.safetensors"
    for k in shard2_tensors:
        weight_map[k] = "model-00002-of-00002.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map})
    )

    archive = infersys.SafetensorsArchive(str(tmp_path))
    assert archive.shard_count == 2
    assert len(archive.tensor_names()) == 4

    arena = infersys.CudaArenaAllocator(16 * 1024 * 1024)
    loaded = archive.load_all_to_cuda(arena)

    all_ref = {**shard1_tensors, **shard2_tensors}
    for name, ref in all_ref.items():
        got = to_torch(loaded[name])
        assert got.shape == ref.shape
        assert got.dtype == ref.dtype
        # Exact bit equality (even for BF16!)
        assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8)), f"Mismatch on {name}"


@pytest.mark.parametrize(
    "M,K,N,trans_b",
    [
        (1, 4096, 4096, True),     # Qwen3-8B Decode Q/O projection
        (16, 4096, 12288, True),   # Qwen3-8B Batched Decode MLP gate/up
        (128, 4096, 4096, True),   # Qwen3-8B Prefill projection
        (32, 256, 512, False),     # Non-transposed GEMM
    ],
)
def test_task04_cublaslt_bf16_gemm_vs_torch(M: int, K: int, N: int, trans_b: bool):
    torch.manual_seed(42)
    a_ref = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 0.1
    b_ref = (
        torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * 0.1
        if trans_b
        else torch.randn(K, N, dtype=torch.bfloat16, device="cuda") * 0.1
    )
    c_ref = (a_ref @ b_ref.T) if trans_b else (a_ref @ b_ref)

    handle = infersys.CublasLtHandle()
    arena = infersys.CudaArenaAllocator(256 * 1024 * 1024)
    A = from_torch(a_ref, arena)
    B = from_torch(b_ref, arena)
    C = arena.allocate_tensor([M, N], infersys.DType.BF16)

    infersys.cublaslt_bf16_gemm(handle, A, B, C, trans_b=trans_b)
    infersys.cuda_synchronize()

    c_got = to_torch(C)
    max_err = (c_got.float() - c_ref.cpu().float()).abs().max().item()
    assert max_err < 2e-2, f"BF16 GEMM max error too high: {max_err:.5f}"


def _find_qwen3_8b_dir() -> Path | None:
    env_path = os.environ.get("QWEN3_8B_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)
    hf_cache = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots"
    if hf_cache.exists():
        snaps = sorted(p for p in hf_cache.iterdir() if p.is_dir())
        for s in snaps:
            if (s / "model.safetensors.index.json").exists() or (s / "model.safetensors").exists():
                return s
    return None


def test_task03_real_qwen3_8b_weights():
    """Real-world smoke test: load full Qwen3-8B (~16.4GB BF16) into a single A100 Arena."""
    model_dir = _find_qwen3_8b_dir()
    if model_dir is None:
        pytest.skip(
            "Qwen3-8B local snapshot not found. Set QWEN3_8B_PATH=/path/to/Qwen3-8B "
            "or download via huggingface-cli to run real-weight validation."
        )

    archive = infersys.SafetensorsArchive(str(model_dir))
    total_gb = archive.total_weight_bytes / (1024**3)
    assert total_gb > 14.0, f"Unexpected Qwen3-8B weight size: {total_gb:.2f} GB"

    # Allocate exact capacity + 512 MiB alignment headroom
    arena_bytes = archive.total_weight_bytes + 512 * 1024 * 1024
    arena = infersys.CudaArenaAllocator(arena_bytes)

    t0 = time.perf_counter()
    weights = archive.load_all_to_cuda(arena)
    dt = time.perf_counter() - t0
    print(
        f"\n[Lab 0 Real Weight] Loaded {len(weights)} tensors ({total_gb:.2f} GB, "
        f"{archive.shard_count} shards) in {dt:.2f}s ({total_gb / dt:.2f} GB/s)"
    )

    # Bit-exact check on layer 0 q_norm weight against safetensors.torch
    probe_name = "model.layers.0.self_attn.q_norm.weight"
    assert probe_name in weights
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    shard_tensors = load_file(str(model_dir / index["weight_map"][probe_name]))
    ref = shard_tensors[probe_name]
    got = to_torch(weights[probe_name])
    assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
