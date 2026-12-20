# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise HTTP batching without a model or network."""

import asyncio

import pytest
from aiohttp import web

from examples.online_serving.beam_search.recif_gateway import Batcher, split_choices

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_flat_response_order() -> None:
    choices = [{"index": i, "text": str(i)} for i in (3, 0, 1, 2)]
    assert split_choices(choices, 2, 2) == [["0", "1"], ["2", "3"]]


@pytest.mark.parametrize("indices", [[0], [0, 0], [1, 2], [-1, 0]])  # type: ignore[misc]
def test_invalid_indices(indices: list[int]) -> None:
    with pytest.raises(ValueError):
        split_choices([{"index": i, "text": "x"} for i in indices], 2, 1)


def test_batch_routing_and_backpressure() -> None:
    async def check() -> None:
        async def send(prompts: list[str]) -> list[str]:
            return [p.upper() for p in prompts]

        batcher = Batcher(send, maximum=4, delay=0, capacity=7)
        items = [asyncio.create_task(batcher.submit(p)) for p in "abcdefg"]
        await asyncio.sleep(0)
        with pytest.raises(web.HTTPServiceUnavailable):
            await batcher.submit("extra")
        items[1].cancel()
        runner = asyncio.create_task(batcher.run())
        try:
            outputs = await asyncio.wait_for(asyncio.gather(*items, return_exceptions=True), 2)
            assert isinstance(outputs[1], asyncio.CancelledError)
            assert outputs[:1] + outputs[2:] == list("ACDEFG")
            assert batcher.sizes == {4: 1, 2: 1, 1: 1}
        finally:
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)

    asyncio.run(check())


def test_backend_error_does_not_stop_following_batches() -> None:
    async def check() -> None:
        async def send(prompts: list[str]) -> list[str]:
            return [] if prompts == ["bad"] else prompts

        batcher = Batcher(send, maximum=2)
        runner = asyncio.create_task(batcher.run())
        try:
            with pytest.raises(web.HTTPBadGateway):
                await asyncio.wait_for(batcher.submit("bad"), 2)
            assert await asyncio.wait_for(batcher.submit("ok"), 2) == "ok"
        finally:
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)

    asyncio.run(check())
