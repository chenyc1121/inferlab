"""Lab 8 Python Grader: Zero-VRAM Host mmap EngramPrefetcher parity vs HF Qwen4MoeTextNGramEmbedding."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

import infersys
from infersys.torch_utils import to_torch


def test_task81_and_82_engram_mmap_async_prefetch_matches_hf_bit_exact(tmp_path: Path):
    """Verify multi-step N-gram hashing (including EOS segment reset!) & async H2D match HF bit-for-bit."""
    torch.manual_seed(808)
    hf_cfg = Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        ple_layer_ids=[2],  # 1-indexed -> layer_idx = 1!
        ple_embed_dim=64,
        ngram_size=3,
        heads_per_ngram=4,  # 8 total heads * 8 dim = 64
        ngram_vocab_size_base=200,
        make_ngram_vocab_size_divisible_by=64,
        split_ngram_parts=4,
        eos_token_id=99,
        seed=1234,
    )
    hf_ple_emb = Qwen4MoeTextNGramEmbedding(
        hf_cfg, embedding_dim=64, layer_idx=1, ple_layer_index=0
    ).to(dtype=torch.bfloat16)
    with torch.no_grad():
        hf_ple_emb.ngram_embedding.weight.normal_(0.0, 1.0)

    # Split table into 4 shards just like real Qwen4's 128-shard layout!
    full_w = hf_ple_emb.ngram_embedding.weight.detach().contiguous()
    rows_per_shard = full_w.shape[0] // 4
    prefix = "model.layers.1.ple.ple_embedding"
    tensors = {
        "model.embed_tokens.weight": torch.zeros(128, 64, dtype=torch.bfloat16),
        f"{prefix}.layer_multipliers": hf_ple_emb.layer_multipliers.to(torch.int64),
        f"{prefix}.ngram_heads_vocab_sizes": hf_ple_emb.ngram_heads_vocab_sizes.to(torch.int64),
        f"{prefix}.ngram_heads_offsets": hf_ple_emb.ngram_heads_offsets.to(torch.int64),
    }
    for s in range(4):
        tensors[f"{prefix}.ngram_embedding.shard_{s}.weight"] = full_w[
            s * rows_per_shard : (s + 1) * rows_per_shard
        ].contiguous()

    save_file(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(hf_cfg.to_json_string())

    cfg = infersys.Qwen4Config.from_json_file(str(tmp_path))
    archive = infersys.SafetensorsArchive(str(tmp_path))
    device_arena = infersys.CudaArenaAllocator(4 * 1024 * 1024)

    prefetcher = infersys.EngramPrefetcher(
        cfg, archive, ple_layer_idx=1, max_tokens_per_step=32, device_arena=device_arena
    )
    # Table stays in Host mmap; GPU staging buffer is strictly max_tokens * ple_embed_dim * 2B!
    assert prefetcher.num_shards == 4
    assert prefetcher.gpu_staging_bytes == 32 * 64 * 2
    assert prefetcher.host_mmap_table_bytes == full_w.numel() * 2

    # Sequence includes an EOS token (99) mid-stream to verify segment boundary reset!
    seq = [10, 25, 99, 42, 7, 13]
    with torch.no_grad():
        ref_full = hf_ple_emb(torch.tensor([seq], dtype=torch.long), cache=None)[0]  # [6, 64]

    # Step A: Prefill first 4 tokens [10, 25, 99, 42]
    prefetcher.enqueue_async_prefetch([555], [seq[:4]])
    dev_a = prefetcher.wait_on_compute_stream()
    infersys.cuda_synchronize()
    got_a = to_torch(dev_a)
    assert torch.equal(got_a.view(torch.uint8), ref_full[:4].view(torch.uint8))

    # Step B: Streaming decode next 2 tokens [7], then [13] — tests stateful 2-token history!
    for idx in [4, 5]:
        prefetcher.enqueue_async_prefetch([555], [[seq[idx]]])
        dev_step = prefetcher.wait_on_compute_stream()
        infersys.cuda_synchronize()
        got_step = to_torch(dev_step)[0]
        assert torch.equal(got_step.view(torch.uint8), ref_full[idx].view(torch.uint8))
