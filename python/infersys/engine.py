"""High-level Python async/streaming wrapper around the C++ GIL-free LLMEngine."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator, Iterator, Sequence

from ._infersys import LLMEngine, SamplingParams


class AsyncInferEngine:
    """Wraps the C++ background LLMEngine loop into Python sync & async token streams."""

    def __init__(self, cpp_engine: LLMEngine, auto_start: bool = True) -> None:
        self._engine = cpp_engine
        if auto_start:
            self._engine.start_background_loop()

    def close(self) -> None:
        self._engine.stop_background_loop()

    def stream_tokens_sync(
        self, prompt_tokens: Sequence[int], sampling: SamplingParams | None = None
    ) -> Iterator[int]:
        params = sampling if sampling is not None else SamplingParams()
        seq_id = self._engine.submit_request(list(prompt_tokens), params)
        while True:
            chunk = self._engine.wait_request_next(seq_id)
            for tok in chunk.token_ids:
                yield tok
            if chunk.finished:
                break

    async def stream_tokens_async(
        self, prompt_tokens: Sequence[int], sampling: SamplingParams | None = None
    ) -> AsyncIterator[int]:
        params = sampling if sampling is not None else SamplingParams()
        seq_id = self._engine.submit_request(list(prompt_tokens), params)
        loop = asyncio.get_running_loop()
        while True:
            # wait_request_next releases the Python GIL in C++, so running in default
            # executor gives zero-polling-latency async wakeups!
            chunk = await loop.run_in_executor(None, self._engine.wait_request_next, seq_id)
            for tok in chunk.token_ids:
                yield tok
            if chunk.finished:
                break
