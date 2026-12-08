"""Lab 5 Python Grader: End-to-end W8A8 export, ~50% VRAM savings & Qwen3 accuracy check."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Qwen3Config as HFQwen3Config
from transformers import Qwen3ForCausalLM

import infersys
from infersys.quantize_w8a8 import export_w8a8_checkpoint
from infersys.torch_utils import from_torch, to_torch


def test_task53_end_to_end_w8a8_qwen3_vram_and_accuracy(tmp_path: Path):
    """Export mini Qwen3 to W8A8, verify ~50% linear VRAM drop & >0.995 logits cosine sim."""
    torch.manual_seed(505)
    hf_cfg = HFQwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=False,
    )
    hf_model = Qwen3ForCausalLM(hf_cfg).to(device="cuda", dtype=torch.bfloat16).eval()

    bf16_dir = tmp_path / "bf16_ckpt"
    w8a8_dir = tmp_path / "w8a8_ckpt"
    bf16_dir.mkdir()
    save_file(
        {k: v.contiguous().cpu() for k, v in hf_model.state_dict().items()},
        str(bf16_dir / "model.safetensors"),
    )
    (bf16_dir / "config.json").write_text(hf_cfg.to_json_string())

    # 1. Run offline W8A8 quantization packager (Task 5.3)
    stats = export_w8a8_checkpoint(bf16_dir, w8a8_dir)
    # 2 layers * 7 projection matrices (q, k, v, o, gate, up, down) = 14 quantized layers
    assert stats["quantized_layers"] == 14

    cublas = infersys.CublasLtHandle()
    cfg = infersys.Qwen3Config.from_json_file(str(w8a8_dir))

    # 2. Load BF16 vs W8A8 weights and verify ~50% linear weight memory reduction!
    bf16_arena = infersys.CudaArenaAllocator(32 * 1024 * 1024)
    w8a8_arena = infersys.CudaArenaAllocator(32 * 1024 * 1024)
    w_bf16 = infersys.Qwen3Weights.load_from_archive(
        cfg, infersys.SafetensorsArchive(str(bf16_dir)), cublas, bf16_arena
    )
    w_w8a8 = infersys.Qwen3Weights.load_from_archive(
        cfg, infersys.SafetensorsArchive(str(w8a8_dir)), cublas, w8a8_arena
    )

    ratio = w_w8a8.total_linear_weight_bytes() / w_bf16.total_linear_weight_bytes()
    print(
        f"\n[Lab 5 VRAM] BF16 linear bytes: {w_bf16.total_linear_weight_bytes()} -> "
        f"W8A8 linear bytes: {w_w8a8.total_linear_weight_bytes()} (ratio={ratio:.3f})"
    )
    assert 0.49 <= ratio <= 0.53, f"Expected ~0.5x linear VRAM footprint, got {ratio:.3f}"

    # 3. Run W8A8 Qwen3Model forward and compare logits against BF16 HuggingFace
    model_w8a8 = infersys.Qwen3Model(cfg, w_w8a8, cublas)
    kv_arena = infersys.CudaArenaAllocator(16 * 1024 * 1024)
    scratch = infersys.CudaArenaAllocator(16 * 1024 * 1024)
    kv_cache = infersys.NaiveKVCache.allocate(
        cfg.num_hidden_layers, 32, cfg.num_key_value_heads, cfg.head_dim, kv_arena
    )

    prompt = [3, 17, 42, 89, 120, 200]
    tok_t = from_torch(torch.tensor(prompt, dtype=torch.int32), kv_arena)
    logits_w8 = kv_arena.allocate_tensor([1, cfg.vocab_size], infersys.DType.BF16)
    model_w8a8.forward_naive(tok_t, 0, kv_cache, scratch, logits_w8, last_token_only=True)

    with torch.no_grad():
        ref_logits = hf_model(torch.tensor([prompt], device="cuda")).logits[0, -1].cpu().float()

    got_logits = to_torch(logits_w8)[0].float()
    cos_sim = torch.nn.functional.cosine_similarity(got_logits, ref_logits, dim=0).item()
    assert cos_sim > 0.995, f"W8A8 Qwen3 logits cosine similarity too low: {cos_sim:.6f}"
