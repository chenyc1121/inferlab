"""Lab 9 Python Grader: Lossless MTP Speculative Decoding & Gated DeltaNet State Rollback."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM,
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRMSNorm,
)

import infersys
from infersys.torch_utils import to_torch


def _export_mini_qwen4_with_mtp(dst_dir: Path) -> tuple[Qwen4MoeTextConfig, Qwen4MoeForCausalLM]:
    torch.manual_seed(909)
    cfg = Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,  # 3 Gated DeltaNet + 1 QSA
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
        ple_layer_ids=[],
        tie_word_embeddings=False,
    )
    hf_model = Qwen4MoeForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    sd = {k: v.contiguous().cpu() for k, v in hf_model.state_dict().items()}

    # Build authentic `mtp.*` weights (QSA decoder layer + pre_fc_norms + fc projections + hc_mixer)
    mtp_cfg = Qwen4MoeTextConfig(**cfg.to_dict())
    mtp_cfg.layer_types = ["indexed_attention"]
    mtp_layer = Qwen4MoeTextDecoderLayer(mtp_cfg, layer_idx=0).to(dtype=torch.bfloat16)
    mtp_mixer = Qwen4MoeTextGatedResidual(mtp_cfg, use_combine=False).to(dtype=torch.bfloat16)
    sd["mtp.pre_fc_norm_embedding.weight"] = Qwen4MoeTextRMSNorm(64).weight.to(torch.bfloat16).detach().cpu()
    sd["mtp.pre_fc_norm_hidden.weight"] = Qwen4MoeTextRMSNorm(64).weight.to(torch.bfloat16).detach().cpu()
    sd["mtp.fc_embedding.weight"] = (torch.randn(64, 64, dtype=torch.bfloat16) * 0.02).contiguous()
    sd["mtp.fc_hidden.weight"] = (torch.randn(64, 64, dtype=torch.bfloat16) * 0.02).contiguous()
    for k, v in mtp_layer.state_dict().items():
        sd[f"mtp.layers.0.{k}"] = v.contiguous().cpu()
    for k, v in mtp_mixer.state_dict().items():
        sd[f"mtp.hyper_connection_mixer.{k}"] = v.contiguous().cpu()

    dst_dir.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(dst_dir / "model.safetensors"))
    (dst_dir / "config.json").write_text(cfg.to_json_string())
    return cfg, hf_model


def test_task91_and_92_lossless_mtp_speculative_decode_with_rejection_rollback(tmp_path: Path):
    """Prove MTP speculative decode + GDN state rollback matches 1-by-1 HF greedy decode 100%."""
    _, hf_model = _export_mini_qwen4_with_mtp(tmp_path)

    cfg = infersys.Qwen4Config.from_json_file(str(tmp_path))
    archive = infersys.SafetensorsArchive(str(tmp_path))
    cublas = infersys.CublasLtHandle()
    w_arena = infersys.CudaArenaAllocator(64 * 1024 * 1024)
    state_arena = infersys.CudaArenaAllocator(64 * 1024 * 1024)
    scratch = infersys.CudaArenaAllocator(64 * 1024 * 1024)

    weights = infersys.Qwen4Weights.load_from_archive(cfg, archive, cublas, w_arena)
    mtp_weights = infersys.Qwen4MTPWeights.load_from_archive(cfg, archive, cublas, w_arena)
    target_model = infersys.Qwen4TextModel(cfg, weights, cublas)

    target_kv = infersys.PagedKVPool(
        cfg.num_sparse_attn_layers(), 32, 4, cfg.num_key_value_heads, cfg.head_dim, state_arena
    )
    target_rec = infersys.RecurrentStatePool(
        cfg.num_linear_layers(),
        4,
        8,
        cfg.linear_conv_dim(),
        cfg.linear_conv_kernel_dim - 1,
        cfg.linear_num_value_heads,
        cfg.linear_key_head_dim,
        cfg.linear_value_head_dim,
        state_arena,
    )
    target_qsa = infersys.QSAIndexerPool(
        cfg.num_sparse_attn_layers(), 4, 64, cfg.indexer_compress_ratio, cfg.indexer_head_dim, state_arena
    )
    mtp_kv = infersys.PagedKVPool(1, 32, 4, cfg.num_key_value_heads, cfg.head_dim, state_arena)
    mtp_qsa = infersys.QSAIndexerPool(1, 4, 64, cfg.indexer_compress_ratio, cfg.indexer_head_dim, state_arena)

    runner = infersys.Qwen4MTPRunner(
        target_model, mtp_weights, cublas, target_kv, target_rec, target_qsa, mtp_kv, mtp_qsa
    )

    prompt = [4, 15, 29, 63]
    # Ground-truth lossless greedy tokens from HuggingFace 1-by-1 decode:
    ref_seq = list(prompt)
    with torch.no_grad():
        for _ in range(7):
            nxt = int(hf_model(torch.tensor([ref_seq], device="cuda")).logits[0, -1].argmax().item())
            ref_seq.append(nxt)
    expected_generated = ref_seq[len(prompt) :]

    # Prefill prompt[:-1] to initialize states, then run MTP speculative steps from prompt[-1]!
    target_kv.allocate_sequence(1, len(prompt) - 1)
    rec_slot = target_rec.allocate_sequence(1)
    target_qsa.allocate_sequence(1)
    mtp_kv.allocate_sequence(1, 0)
    mtp_qsa.allocate_sequence(1)

    state_mgr = infersys.HybridStateManager(target_kv)
    p_batch = state_mgr.build_forward_batch([infersys.SequenceStepInput(1, 0, prompt[:-1])], scratch)
    p_batch.recurrent_slots = state_arena.allocate_tensor([1], infersys.DType.INT32)
    p_batch.recurrent_slots.copy_from_bytes(int(rec_slot).to_bytes(4, "little", signed=True))

    p_logits = state_arena.allocate_tensor([1, cfg.vocab_size], infersys.DType.BF16)
    p_hiddens = state_arena.allocate_tensor([len(prompt) - 1, cfg.hidden_size], infersys.DType.BF16)
    target_model.forward_batch(
        p_batch, target_kv, target_rec, target_qsa, scratch, p_logits, True, p_hiddens
    )
    last_hidden = p_hiddens.slice(len(prompt) - 2, len(prompt) - 1)

    generated: list[int] = []
    committed_tok = prompt[-1]
    cur_pos = len(prompt) - 1

    while len(generated) < len(expected_generated):
        drafts = runner.draft_tokens(1, cur_pos, committed_tok, last_hidden, 3, scratch)
        assert len(drafts) == 3
        next_hidden = state_arena.allocate_tensor([1, cfg.hidden_size], infersys.DType.BF16)
        step_res = runner.verify_and_rollback(1, cur_pos, committed_tok, drafts, scratch, next_hidden)
        assert len(step_res.emitted_tokens) == step_res.num_accepted + 1
        generated.extend(step_res.emitted_tokens[:-1])
        committed_tok = step_res.emitted_tokens[-1]
        generated.append(committed_tok)
        cur_pos += len(step_res.emitted_tokens)
        last_hidden = next_hidden

    assert generated[: len(expected_generated)] == expected_generated
