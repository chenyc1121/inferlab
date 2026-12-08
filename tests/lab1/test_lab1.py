"""Lab 1 Python Grader: Operator & full Qwen3ForCausalLM numerical alignment vs HuggingFace."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config as HFQwen3Config
from transformers import Qwen3ForCausalLM

import infersys
from infersys.torch_utils import from_torch, to_torch


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def test_task11_rope_split_half_matches_hf():
    """Verify split-half NeoX RoPE matches HuggingFace Qwen3 RoPE formula."""
    torch.manual_seed(0)
    T, Hq, Hkv, D = 5, 4, 2, 32
    theta = 1000000.0
    q_ref = torch.randn(T, Hq, D, dtype=torch.bfloat16, device="cuda")
    k_ref = torch.randn(T, Hkv, D, dtype=torch.bfloat16, device="cuda")
    pos = torch.tensor([0, 1, 2, 10, 25], dtype=torch.int32, device="cuda")

    inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2, device="cuda", dtype=torch.float32) / D))
    freqs = torch.outer(pos.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)[:, None, :]
    cos, sin = emb.cos(), emb.sin()
    q_expected = ((q_ref.float() * cos) + (_rotate_half(q_ref.float()) * sin)).to(torch.bfloat16)
    k_expected = ((k_ref.float() * cos) + (_rotate_half(k_ref.float()) * sin)).to(torch.bfloat16)

    arena = infersys.CudaArenaAllocator(8 * 1024 * 1024)
    q = from_torch(q_ref, arena)
    k = from_torch(k_ref, arena)
    p = from_torch(pos, arena)
    infersys.rope_inplace_bf16(q, k, p, theta)
    infersys.cuda_synchronize()

    assert (to_torch(q).float() - q_expected.cpu().float()).abs().max().item() < 2e-2
    assert (to_torch(k).float() - k_expected.cpu().float()).abs().max().item() < 2e-2


def test_task13_mini_qwen3_prefill_and_decode_vs_huggingface(tmp_path: Path):
    """End-to-end alignment against HuggingFace Qwen3ForCausalLM (Prefill + 4 Decode steps)."""
    torch.manual_seed(1234)
    hf_cfg = HFQwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=False,
    )
    hf_model = Qwen3ForCausalLM(hf_cfg).to(device="cuda", dtype=torch.bfloat16).eval()

    # Export mini Qwen3 checkpoint to tmp_path
    state_dict = {k: v.contiguous().cpu() for k, v in hf_model.state_dict().items()}
    save_file(state_dict, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(hf_cfg.to_json_string())

    # Load into InferSys Qwen3Model
    cfg = infersys.Qwen3Config.from_json_file(str(tmp_path))
    archive = infersys.SafetensorsArchive(str(tmp_path))
    cublas = infersys.CublasLtHandle()
    weight_arena = infersys.CudaArenaAllocator(32 * 1024 * 1024)
    scratch_arena = infersys.CudaArenaAllocator(32 * 1024 * 1024)
    kv_arena = infersys.CudaArenaAllocator(16 * 1024 * 1024)

    weights = infersys.Qwen3Weights.load_from_archive(cfg, archive, cublas, weight_arena)
    model = infersys.Qwen3Model(cfg, weights, cublas)
    kv_cache = infersys.NaiveKVCache.allocate(
        cfg.num_hidden_layers, 64, cfg.num_key_value_heads, cfg.head_dim, kv_arena
    )

    prompt = [12, 45, 78, 103, 211]
    logits_buf = kv_arena.allocate_tensor([1, cfg.vocab_size], infersys.DType.BF16)
    next_id_buf = kv_arena.allocate_tensor([1], infersys.DType.INT32)

    # 1. Prefill check
    tok_tensor = from_torch(torch.tensor(prompt, dtype=torch.int32), kv_arena)
    scratch_before = scratch_arena.used
    model.forward_naive(tok_tensor, 0, kv_cache, scratch_arena, logits_buf, last_token_only=True)
    assert scratch_arena.used == scratch_before, "scratch_arena leaked memory in forward_naive!"

    with torch.no_grad():
        hf_logits = hf_model(torch.tensor([prompt], device="cuda")).logits[0, -1].cpu().float()

    got_logits = to_torch(logits_buf)[0].float()
    cos_sim = torch.nn.functional.cosine_similarity(got_logits, hf_logits, dim=0).item()
    assert cos_sim > 0.998, f"Prefill logits cosine similarity too low: {cos_sim:.6f}"

    # 2. Autoregressive greedy decode check (4 steps)
    generated = list(prompt)
    for step in range(4):
        infersys.argmax_sample_bf16(logits_buf, next_id_buf)
        next_tok = int(to_torch(next_id_buf)[0].item())
        generated.append(next_tok)

        step_tok = from_torch(torch.tensor([next_tok], dtype=torch.int32), kv_arena)
        model.forward_naive(
            step_tok,
            len(generated) - 1,
            kv_cache,
            scratch_arena,
            logits_buf,
            last_token_only=True,
        )

    with torch.no_grad():
        hf_full_logits = hf_model(torch.tensor([generated], device="cuda")).logits[0, -1].cpu().float()
    decode_cos = torch.nn.functional.cosine_similarity(
        to_torch(logits_buf)[0].float(), hf_full_logits, dim=0
    ).item()
    assert decode_cos > 0.997, f"Multi-step decode cosine similarity too low: {decode_cos:.6f}"
