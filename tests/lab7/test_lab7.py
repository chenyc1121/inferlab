"""Lab 7 Python Grader: End-to-end Qwen4MoeForCausalLM (BF16 & W8A8 MoE) parity vs HuggingFace."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

import infersys
from infersys.quantize_qwen4_w8a8 import export_qwen4_w8a8_checkpoint
from infersys.torch_utils import to_torch


def _build_mini_qwen4_hf() -> tuple[Qwen4MoeTextConfig, Qwen4MoeForCausalLM]:
    torch.manual_seed(707)
    cfg = Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,  # 3 Gated DeltaNet + 1 QSA!
        layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
        hc_count=2,
        hc_lowrank=32,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_num_value_heads=4,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_compress_ratio=4,
        indexer_budget=16,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        ple_layer_ids=[],  # PLE tested specifically in Lab 8!
        tie_word_embeddings=False,
    )
    model = Qwen4MoeForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    return cfg, model


def test_task73_qwen4_hybrid_moe_bf16_and_w8a8_vs_huggingface(tmp_path: Path):
    """Verify full 4-layer Hybrid (3xGDN + 1xQSA + MoE + HyperConn) matches HF in BF16 & W8A8."""
    hf_cfg, hf_model = _build_mini_qwen4_hf()
    bf16_dir = tmp_path / "qwen4_bf16"
    w8a8_dir = tmp_path / "qwen4_w8a8"
    bf16_dir.mkdir()

    save_file(
        {k: v.contiguous().cpu() for k, v in hf_model.state_dict().items()},
        str(bf16_dir / "model.safetensors"),
    )
    (bf16_dir / "config.json").write_text(hf_cfg.to_json_string())

    # Convert to W8A8 (including 3D packed MoE experts!)
    qstats = export_qwen4_w8a8_checkpoint(bf16_dir, w8a8_dir)
    assert qstats["quantized_3d_experts"] == 8  # 4 layers * (gate_up + down)

    cublas = infersys.CublasLtHandle()
    cfg = infersys.Qwen4Config.from_json_file(str(bf16_dir))

    w_arena_bf16 = infersys.CudaArenaAllocator(64 * 1024 * 1024)
    w_arena_w8a8 = infersys.CudaArenaAllocator(64 * 1024 * 1024)
    w_bf16 = infersys.Qwen4Weights.load_from_archive(
        cfg, infersys.SafetensorsArchive(str(bf16_dir)), cublas, w_arena_bf16
    )
    w_w8a8 = infersys.Qwen4Weights.load_from_archive(
        cfg, infersys.SafetensorsArchive(str(w8a8_dir)), cublas, w_arena_w8a8
    )
    assert w_w8a8.total_gpu_weight_bytes() < 0.65 * w_bf16.total_gpu_weight_bytes()

    prompt = [12, 34, 56, 78, 90, 111]
    with torch.no_grad():
        ref_logits = hf_model(torch.tensor([prompt], device="cuda")).logits[0, -1].cpu().float()

    for tag, weights, min_cos in [("BF16", w_bf16, 0.996), ("W8A8", w_w8a8, 0.990)]:
        state_arena = infersys.CudaArenaAllocator(64 * 1024 * 1024)
        scratch = infersys.CudaArenaAllocator(64 * 1024 * 1024)
        kv_pool = infersys.PagedKVPool(
            cfg.num_sparse_attn_layers(), 32, 4, cfg.num_key_value_heads, cfg.head_dim, state_arena
        )
        rec_pool = infersys.RecurrentStatePool(
            cfg.num_linear_layers(),
            8,
            4,
            cfg.linear_conv_dim(),
            cfg.linear_conv_kernel_dim - 1,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
            state_arena,
        )
        qsa_pool = infersys.QSAIndexerPool(
            cfg.num_sparse_attn_layers(), 8, 64, cfg.indexer_compress_ratio, cfg.indexer_head_dim, state_arena
        )
        state_mgr = infersys.HybridStateManager(kv_pool)

        kv_pool.allocate_sequence(1, len(prompt))
        rec_slot = rec_pool.allocate_sequence(1)
        qsa_pool.allocate_sequence(1)

        batch = state_mgr.build_forward_batch([infersys.SequenceStepInput(1, 0, prompt)], scratch)
        batch.recurrent_slots = state_arena.allocate_tensor([1], infersys.DType.INT32)
        batch.recurrent_slots.copy_from_bytes(int(rec_slot).to_bytes(4, "little", signed=True))

        logits = state_arena.allocate_tensor([1, cfg.vocab_size], infersys.DType.BF16)
        model = infersys.Qwen4TextModel(cfg, weights, cublas)
        model.forward_batch(batch, kv_pool, rec_pool, qsa_pool, scratch, logits, last_token_only=True)

        cos = torch.nn.functional.cosine_similarity(to_torch(logits)[0].float(), ref_logits, dim=0).item()
        assert cos > min_cos, f"Qwen4 {tag} cosine similarity too low: {cos:.6f}"
