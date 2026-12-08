"""Lab 6 Python Grader: Gated DeltaNet & QSA alignment vs HuggingFace Qwen4MoeTextModel."""

from __future__ import annotations

import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextRMSNorm,
    torch_recurrent_gated_delta_rule,
)

import infersys
from infersys.torch_utils import from_torch, to_torch


def test_task62_qwen4_grouped_rmsnorm_plus1_vs_hf():
    torch.manual_seed(601)
    norm_hf = Qwen4MoeTextRMSNorm(hidden_size=128, group_size=32, eps=1e-6).to(
        device="cuda", dtype=torch.bfloat16
    )
    with torch.no_grad():
        norm_hf.weight.copy_(torch.randn_like(norm_hf.weight) * 0.2)
        x_ref = torch.randn(5, 128, device="cuda", dtype=torch.bfloat16)
        y_ref = norm_hf(x_ref).cpu().float()

    arena = infersys.CudaArenaAllocator(8 * 1024 * 1024)
    x = from_torch(x_ref, arena)
    w = from_torch(norm_hf.weight.detach(), arena)
    out = arena.allocate_tensor([5, 128], infersys.DType.BF16)
    infersys.qwen4_rmsnorm_plus1_bf16(x, w, out, group_size=32, eps=1e-6)
    infersys.cuda_synchronize()

    assert (to_torch(out).float() - y_ref).abs().max().item() < 2e-2


def test_task62_gated_deltanet_recurrent_matches_hf_delta_rule():
    """Verify multi-step Gated DeltaNet CUDA kernel matches HF torch_recurrent_gated_delta_rule."""
    torch.manual_seed(602)
    B, T, Hk, Dk, Hv, Dv = 2, 6, 4, 32, 8, 32
    q = torch.randn(B, T, Hk, Dk, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, T, Hk, Dk, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, T, Hv, Dv, device="cuda", dtype=torch.bfloat16)
    a_raw = torch.randn(B, T, Hv, device="cuda", dtype=torch.bfloat16)
    b_raw = torch.randn(B, T, Hv, device="cuda", dtype=torch.bfloat16)
    A_log = torch.randn(Hv, device="cuda", dtype=torch.float32) * 0.5
    dt_bias = torch.ones(Hv, device="cuda", dtype=torch.float32)

    beta = b_raw.float().sigmoid()
    g = -A_log.exp() * torch.nn.functional.softplus(a_raw.float() + dt_bias)
    ref_out, ref_state = torch_recurrent_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True
    )

    arena = infersys.CudaArenaAllocator(32 * 1024 * 1024)
    ssm_state = from_torch(torch.zeros(4, Hv, Dk, Dv, dtype=torch.float32, device="cuda"), arena)
    slots = from_torch(torch.tensor([2, 0], dtype=torch.int32, device="cuda"), arena)
    out = arena.allocate_tensor([B, T, Hv, Dv], infersys.DType.BF16)

    infersys.gated_deltanet_recurrent_bf16(
        from_torch(q, arena),
        from_torch(k, arena),
        from_torch(v, arena),
        from_torch(a_raw, arena),
        from_torch(b_raw, arena),
        from_torch(A_log, arena),
        from_torch(dt_bias, arena),
        ssm_state,
        slots,
        out,
    )
    infersys.cuda_synchronize()

    got_out = to_torch(out).float()
    assert (got_out - ref_out.cpu().float()).abs().max().item() < 3e-2

    got_state = to_torch(ssm_state)
    assert (got_state[2] - ref_state[0].cpu()).abs().max().item() < 2e-3
    assert (got_state[0] - ref_state[1].cpu()).abs().max().item() < 2e-3


def test_real_qwen4_config_parsing():
    """Verify Qwen4Config parses the downloaded Qwen/Qwen4-35B-A3B config.json accurately."""
    cfg_path = "/mnt/zhitai/cyc/infersys/weights/Qwen4-35B-A3B/config.json"
    cfg = infersys.Qwen4Config.from_json_file(cfg_path)
    assert cfg.num_hidden_layers == 40
    assert cfg.num_linear_layers() == 30
    assert cfg.num_sparse_attn_layers() == 10
    assert cfg.hc_count == 4
    assert cfg.num_experts == 256
    assert cfg.num_experts_per_tok == 8
    assert cfg.rotary_dim() == 64
    assert cfg.has_ple(1) and not cfg.has_ple(0)
