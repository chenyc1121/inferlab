"""Lab 3 Python Grader: Concurrent streaming LLMEngine, Chunked Prefill & Radix Prefix Cache."""

from __future__ import annotations

import asyncio
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Qwen3Config as HFQwen3Config
from transformers import Qwen3ForCausalLM

import infersys
from infersys.engine import AsyncInferEngine


def test_task33_concurrent_async_engine_with_chunked_prefill_and_prefix_cache(tmp_path: Path):
    """Verify GIL-free C++ LLMEngine produces exact HF greedy tokens under concurrent load."""
    torch.manual_seed(2026)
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

    weights = infersys.Qwen3Weights.load_from_archive(cfg, archive, cublas, w_arena)
    model = infersys.Qwen3Model(cfg, weights, cublas)
    kv_pool = infersys.PagedKVPool(
        cfg.num_hidden_layers, 64, 4, cfg.num_key_value_heads, cfg.head_dim, kv_arena
    )

    sched_cfg = infersys.SchedulerConfig()
    sched_cfg.max_num_seqs = 8
    sched_cfg.max_num_batched_tokens = 6  # Force Chunked Prefill across iterations!
    sched_cfg.enable_chunked_prefill = True
    sched_cfg.enable_prefix_caching = True

    cpp_engine = infersys.LLMEngine(model, kv_pool, sched_cfg)
    async_engine = AsyncInferEngine(cpp_engine)

    shared_sys_prompt = [11, 22, 33, 44, 55, 66, 77, 88]  # 2 full blocks of size 4!
    prompts = [
        shared_sys_prompt + [101, 102, 103],
        shared_sys_prompt + [201, 202],
        [9, 18, 27, 36, 45, 54, 63, 72, 81, 90],
    ]

    async def run_all():
        async def collect_one(p):
            out = []
            params = infersys.SamplingParams()
            params.max_new_tokens = 4
            async for tok in async_engine.stream_tokens_async(p, params):
                out.append(tok)
            return out

        return await asyncio.gather(*(collect_one(p) for p in prompts))

    try:
        results = asyncio.run(run_all())
    finally:
        async_engine.close()

    # Verify RadixPrefixCache cached blocks and every sequence matches HF greedy decode!
    assert cpp_engine.cached_prefix_blocks >= 2
    for prompt, got_new in zip(prompts, results):
        assert len(got_new) == 4
        cur = list(prompt)
        expected = []
        with torch.no_grad():
            for _ in range(4):
                nxt = int(hf_model(torch.tensor([cur], device="cuda")).logits[0, -1].argmax().item())
                expected.append(nxt)
                cur.append(nxt)
        assert got_new == expected, f"Engine output {got_new} != HF greedy {expected}"
