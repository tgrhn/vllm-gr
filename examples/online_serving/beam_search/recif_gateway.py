# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-tenant, non-streaming OneRec HTTP batching example."""

import argparse
import asyncio
from collections import Counter, deque
from uuid import uuid4

import aiohttp
from aiohttp import web

WIDTH = 32


def split_choices(choices, size, width=WIDTH):
    """The completions route assigns flat, prompt-major choice indices."""
    if len(choices) != size * width:
        raise ValueError("Unexpected response width")
    texts: list[str | None] = [None] * len(choices)
    for item in choices:
        index = item["index"]
        if type(index) is not int or not 0 <= index < len(texts) or texts[index] is not None:
            raise ValueError("Invalid choice index")
        if not isinstance(item["text"], str):
            raise ValueError("Invalid candidate")
        texts[index] = item["text"]
    return [texts[i : i + width] for i in range(0, len(texts), width)]


class Batcher:
    def __init__(self, send, maximum=8, delay=0.001, capacity=256):
        if maximum not in (1, 2, 4, 8) or delay < 0 or capacity < maximum:
            raise ValueError("Invalid batch settings")
        self.send = send
        self.maximum = maximum
        self.delay = delay
        self.capacity = capacity
        self.pending: deque[tuple[str, asyncio.Future[list[str]], float]] = deque()
        self.ready = asyncio.Event()
        self.sizes: Counter[int] = Counter()

    async def submit(self, prompt):
        if len(self.pending) >= self.capacity:
            raise web.HTTPServiceUnavailable()
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        self.pending.append((prompt, result, loop.time()))
        self.ready.set()
        return await result

    async def run(self):
        while True:
            await self.ready.wait()
            while self.pending and self.pending[0][1].cancelled():
                self.pending.popleft()
            if not self.pending:
                self.ready.clear()
                continue
            remaining = self.pending[0][2] + self.delay - asyncio.get_running_loop().time()
            if len(self.pending) < self.maximum and remaining > 0:
                self.ready.clear()
                try:
                    await asyncio.wait_for(self.ready.wait(), remaining)
                except asyncio.TimeoutError:
                    self.ready.set()
                continue
            size = 1 << (min(self.maximum, len(self.pending)).bit_length() - 1)
            batch = [self.pending.popleft() for _ in range(size)]
            self.sizes[size] += 1
            try:
                rows = await self.send([x[0] for x in batch])
                if len(rows) != size:
                    raise ValueError("Incomplete batch")
            except asyncio.CancelledError:
                for _, result, _ in batch:
                    result.cancel()
                raise
            except Exception:
                for _, result, _ in batch:
                    if not result.done():
                        result.set_exception(web.HTTPBadGateway())
            else:
                for (_, result, _), row in zip(batch, rows, strict=True):
                    if not result.done():
                        result.set_result(row)


def create_app(url, maximum, delay):
    app = web.Application(client_max_size=65536)
    client: aiohttp.ClientSession | None = None

    async def send(prompts):
        payload = dict(
            model="onerec",
            prompt=prompts if len(prompts) > 1 else prompts[0],
            temperature=0.0,
            n=WIDTH,
            use_beam_search=True,
            ignore_eos=True,
            max_tokens=5,
            skip_special_tokens=False,
            add_special_tokens=False,
            cache_salt=uuid4().hex,
            vllm_xargs={"begin_token": "<|sid_begin|>", "end_token": "<|sid_end|>"},
        )
        assert client is not None
        async with client.post(url, json=payload) as response:
            response.raise_for_status()
            return split_choices((await response.json())["choices"], len(prompts))

    batcher = Batcher(send, maximum, delay)

    async def lifetime(app):
        nonlocal client
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as client:
            tasks = [asyncio.create_task(batcher.run()) for _ in range(2)]
            try:
                yield
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                for _, result, _ in batcher.pending:
                    result.cancel()

    async def recommend(request):
        prompt = await request.text()
        if not prompt:
            raise web.HTTPBadRequest()
        return web.json_response(await batcher.submit(prompt))

    async def stats(request):
        return web.json_response(dict(batcher.sizes))

    app.cleanup_ctx.append(lifetime)
    app.router.add_post("/recommend", recommend)
    app.router.add_get("/batches", stats)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--maximum", type=int, choices=[1, 2, 4, 8], default=8)
    parser.add_argument("--wait-ms", type=float, default=1.0)
    args = parser.parse_args()
    web.run_app(
        create_app(args.url, args.maximum, args.wait_ms / 1000), host="127.0.0.1", port=args.port
    )
