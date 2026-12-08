"""Zero-libtorch bridge utilities between infersys.Tensor and PyTorch tensors."""

from __future__ import annotations

import torch

from ._infersys import CudaArenaAllocator, DType, Tensor, cuda_synchronize

_TORCH_TO_INFERSYS = {
    torch.bfloat16: DType.BF16,
    torch.float16: DType.FP16,
    torch.float32: DType.FP32,
    torch.int8: DType.INT8,
    torch.int32: DType.INT32,
    torch.int64: DType.INT64,
}

_INFERSYS_TO_TORCH = {v: k for k, v in _TORCH_TO_INFERSYS.items()}


def from_torch(t: torch.Tensor, arena: CudaArenaAllocator) -> Tensor:
    """Copy a contiguous PyTorch tensor into an InferSys CUDA Tensor backed by `arena`."""
    t_contig = t.contiguous()
    if t_contig.dtype not in _TORCH_TO_INFERSYS:
        raise ValueError(f"Unsupported torch dtype: {t_contig.dtype}")
    dtype = _TORCH_TO_INFERSYS[t_contig.dtype]
    out = arena.allocate_tensor(list(t_contig.shape), dtype)
    nbytes = t_contig.numel() * t_contig.element_size()
    if nbytes == 0:
        return out
    if t_contig.is_cuda:
        torch.cuda.synchronize()
        out.copy_from_device_ptr(t_contig.data_ptr(), nbytes)
    else:
        raw = t_contig.reshape(-1).view(torch.uint8).numpy().tobytes()
        out.copy_from_bytes(raw)
    cuda_synchronize()
    return out


def to_torch(t: Tensor) -> torch.Tensor:
    """Copy an InferSys Tensor (CPU or CUDA) to a CPU PyTorch tensor with exact bits."""
    if t.dtype not in _INFERSYS_TO_TORCH:
        raise ValueError(f"Unsupported infersys dtype: {t.dtype}")
    torch_dtype = _INFERSYS_TO_TORCH[t.dtype]
    shape = tuple(t.shape)
    raw = t.to_bytes()
    if len(raw) == 0:
        return torch.empty(shape, dtype=torch_dtype)
    byte_tensor = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    return byte_tensor.view(torch_dtype).reshape(shape).clone()
