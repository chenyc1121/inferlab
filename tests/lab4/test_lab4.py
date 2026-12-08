"""Lab 4 Python Grader: Fused Kernels + Bucketed CUDA Graph padded replay parity & speedup."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Qwen3Config as HFQwen3Config
from transformers import Qwen3ForCausalLM

import infersys
from infersys.torch_utils import to_torch


def test_task42_cuda_graph_padded_replay_matches_eager_and_protects_kv(tmp_path: Path):
    """Test bs=3 replaying bucket=4 CUDA Graph matches eager forward without corrupting KV block 0."""
    torch.manual_seed(404)
    hf_cfg = HFQwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=4,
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
    model.set_use_fused_kernels(True)

    kv_pool = infersys.PagedKVPool(
        cfg.num_hidden_layers, 32, 4, cfg.num_key_value_heads, cfg.head_dim, kv_arena
    )
    state_mgr = infersys.HybridStateManager(kv_pool)

    graph_runner = infersys.CudaGraphRunner(model, kv_pool, max_batch_size=8, max_blocks_per_seq=16)
    graph_runner.capture([1, 2, 4, 8])
    assert graph_runner.select_bucket(3) == 4

    # Prefill 3 sequences (note seq 1 intentionally owns physical block 0!)
    prompts = {1: [10, 20, 30, 40], 2: [15, 25, 35], 3: [7, 14, 21, 28, 35]}
    prefill_inputs = []
    for sid, toks in prompts.items():
        kv_pool.allocate_sequence(sid, len(toks))
        prefill_inputs.append(infersys.SequenceStepInput(sid, 0, toks))

    mark = scratch.mark()
    p_batch = state_mgr.build_forward_batch(prefill_inputs, scratch)
    logits_p = kv_arena.allocate_tensor([3, cfg.vocab_size], infersys.DType.BF16)
    model.forward_batch(p_batch, kv_pool, scratch, logits_p)
    scratch.rewind(mark)

    # Decode step with bs = 3 -> pads to bucket = 4!
    dec_toks = {1: 50, 2: 60, 3: 70}
    dec_inputs = []
    for sid, ntok in dec_toks.items():
        cur_len = kv_pool.seq_len(sid)
        kv_pool.append_tokens(sid, 1)
        dec_inputs.append(infersys.SequenceStepInput(sid, cur_len, [ntok]))

    d_batch = state_mgr.build_forward_batch(dec_inputs, scratch)
    logits_graph = kv_arena.allocate_tensor([3, cfg.vocab_size], infersys.DType.BF16)
    logits_eager = kv_arena.allocate_tensor([3, cfg.vocab_size], infersys.DType.BF16)

    graph_runner.replay(d_batch, logits_graph)
    model.forward_batch(d_batch, kv_pool, scratch, logits_eager)
    infersys.cuda_synchronize()

    g_out = to_torch(logits_graph).float()
    e_out = to_torch(logits_eager).float()
    assert (g_out - e_out).abs().max().item() < 1e-2

    # Benchmark launch overhead: 100 replays vs 100 eager calls
    t0 = time.perf_counter()
    for _ in range(100):
        model.forward_batch(d_batch, kv_pool, scratch, logits_eager)
    infersys.cuda_synchronize()
    dt_eager = (time.perf_counter() - t0) * 1000.0 / 100.0

    t1 = time.perf_counter()
    for _ in range(100):
        graph_runner.replay(d_batch, logits_graph)
    infersys.cuda_synchronize()
    dt_graph = (time.perf_counter() - t1) * 1000.0 / 100.0
    print(f"\n[Lab 4 Benchmark] Eager: {dt_eager:.3f} ms/step vs CUDA Graph: {dt_graph:.3f} ms/step")
    scratch.rewind(mark)
