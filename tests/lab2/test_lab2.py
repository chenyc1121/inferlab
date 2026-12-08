"""Lab 2 Python Grader: PagedAttention & multi-sequence batched Qwen3 parity vs HuggingFace."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Qwen3Config as HFQwen3Config
from transformers import Qwen3ForCausalLM

import infersys
from infersys.torch_utils import from_torch, to_torch


def test_task23_paged_attention_noncontiguous_blocks_vs_torch():
    """Verify Paged Decode Attention over scrambled physical blocks matches dense PyTorch GQA."""
    torch.manual_seed(7)
    num_blocks, block_size, Hq, Hkv, D = 16, 8, 8, 2, 64
    seq_lens = [19, 7]
    # Scrambled physical block tables for 2 sequences
    block_tables_py = [
        [11, 3, 14],   # 19 tokens across blocks 11, 3, 14
        [9, -1, -1],   # 7 tokens in block 9
    ]

    arena = infersys.CudaArenaAllocator(32 * 1024 * 1024)
    k_pool_ref = torch.zeros(num_blocks, block_size, Hkv, D, dtype=torch.bfloat16, device="cuda")
    v_pool_ref = torch.zeros(num_blocks, block_size, Hkv, D, dtype=torch.bfloat16, device="cuda")
    q_ref = torch.randn(2, Hq, D, dtype=torch.bfloat16, device="cuda")

    k_seqs, v_seqs = [], []
    all_k, all_v, all_slots = [], [], []
    for b, slen in enumerate(seq_lens):
        ks = torch.randn(slen, Hkv, D, dtype=torch.bfloat16, device="cuda")
        vs = torch.randn(slen, Hkv, D, dtype=torch.bfloat16, device="cuda")
        k_seqs.append(ks)
        v_seqs.append(vs)
        for pos in range(slen):
            blk = block_tables_py[b][pos // block_size]
            off = pos % block_size
            all_slots.append(blk * block_size + off)
        all_k.append(ks)
        all_v.append(vs)

    k_pool = from_torch(k_pool_ref, arena)
    v_pool = from_torch(v_pool_ref, arena)
    infersys.reshape_and_cache_kv_bf16(
        from_torch(torch.cat(all_k, dim=0), arena),
        from_torch(torch.cat(all_v, dim=0), arena),
        k_pool,
        v_pool,
        from_torch(torch.tensor(all_slots, dtype=torch.int32, device="cuda"), arena),
    )

    out = arena.allocate_tensor([2, Hq, D], infersys.DType.BF16)
    infersys.paged_decode_attention_bf16(
        from_torch(q_ref, arena),
        k_pool,
        v_pool,
        out,
        from_torch(torch.tensor(block_tables_py, dtype=torch.int32, device="cuda"), arena),
        from_torch(torch.tensor(seq_lens, dtype=torch.int32, device="cuda"), arena),
    )
    infersys.cuda_synchronize()
    got = to_torch(out).float()

    # Reference dense GQA per sequence
    group = Hq // Hkv
    scale = D ** -0.5
    for b, slen in enumerate(seq_lens):
        kb = k_seqs[b].float().repeat_interleave(group, dim=1)  # [S, Hq, D]
        vb = v_seqs[b].float().repeat_interleave(group, dim=1)
        qb = q_ref[b].float()  # [Hq, D]
        scores = torch.einsum("hd,shd->hs", qb, kb) * scale
        probs = torch.softmax(scores, dim=-1)
        expected = torch.einsum("hs,shd->hd", probs, vb).cpu()
        assert (got[b] - expected).abs().max().item() < 2e-2


def test_task23_batched_qwen3_ragged_prefill_and_decode_vs_hf(tmp_path: Path):
    """Verify multi-sequence variable-length forward_batch matches individual HF forwards."""
    torch.manual_seed(99)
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
    save_file(
        {k: v.contiguous().cpu() for k, v in hf_model.state_dict().items()},
        str(tmp_path / "model.safetensors"),
    )
    (tmp_path / "config.json").write_text(hf_cfg.to_json_string())

    cfg = infersys.Qwen3Config.from_json_file(str(tmp_path))
    archive = infersys.SafetensorsArchive(str(tmp_path))
    cublas = infersys.CublasLtHandle()
    w_arena = infersys.CudaArenaAllocator(32 * 1024 * 1024)
    kv_arena = infersys.CudaArenaAllocator(32 * 1024 * 1024)
    scratch = infersys.CudaArenaAllocator(32 * 1024 * 1024)

    weights = infersys.Qwen3Weights.load_from_archive(cfg, archive, cublas, w_arena)
    model = infersys.Qwen3Model(cfg, weights, cublas)

    kv_pool = infersys.PagedKVPool(cfg.num_hidden_layers, 32, 4, cfg.num_key_value_heads, cfg.head_dim, kv_arena)
    state_mgr = infersys.HybridStateManager(kv_pool)

    prompts = {10: [5, 19, 33, 41, 88, 102], 20: [7, 14, 28]}
    for sid, toks in prompts.items():
        kv_pool.allocate_sequence(sid, len(toks))

    # Step 1: Ragged multi-sequence Prefill
    prefill_inputs = [
        infersys.SequenceStepInput(10, 0, prompts[10]),
        infersys.SequenceStepInput(20, 0, prompts[20]),
    ]
    meta_mark = scratch.mark()
    batch = state_mgr.build_forward_batch(prefill_inputs, scratch)
    logits = kv_arena.allocate_tensor([2, cfg.vocab_size], infersys.DType.BF16)
    model.forward_batch(batch, kv_pool, scratch, logits)
    scratch.rewind(meta_mark)

    got_prefill = to_torch(logits).float()
    for idx, sid in enumerate([10, 20]):
        with torch.no_grad():
            ref = hf_model(torch.tensor([prompts[sid]], device="cuda")).logits[0, -1].cpu().float()
        cos = torch.nn.functional.cosine_similarity(got_prefill[idx], ref, dim=0).item()
        assert cos > 0.998, f"Batched prefill mismatch on seq {sid}: cos={cos}"

    # Step 2: Batched Decode (append 1 token to each sequence)
    next_toks = {10: 55, 20: 77}
    decode_inputs = []
    for sid, ntok in next_toks.items():
        cur_len = kv_pool.seq_len(sid)
        kv_pool.append_tokens(sid, 1)
        decode_inputs.append(infersys.SequenceStepInput(sid, cur_len, [ntok]))

    batch_dec = state_mgr.build_forward_batch(decode_inputs, scratch)
    assert batch_dec.is_decode_only
    model.forward_batch(batch_dec, kv_pool, scratch, logits)
    scratch.rewind(meta_mark)

    got_decode = to_torch(logits).float()
    for idx, sid in enumerate([10, 20]):
        full_seq = prompts[sid] + [next_toks[sid]]
        with torch.no_grad():
            ref = hf_model(torch.tensor([full_seq], device="cuda")).logits[0, -1].cpu().float()
        cos = torch.nn.functional.cosine_similarity(got_decode[idx], ref, dim=0).item()
        assert cos > 0.997, f"Batched decode mismatch on seq {sid}: cos={cos}"
