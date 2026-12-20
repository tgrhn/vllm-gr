# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Evaluate the OneRec example gateway on the complete RecIF Ad split."""

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

import aiohttp
import numpy as np

from benchmarks.beam_search.ascend_recif_ad import SID, WIDTH, score


def prepare(data, template, model):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    rows = pq.read_table(data, columns=["messages", "metadata"])
    if len(rows) != 27677:
        raise ValueError("Expected the complete 27,677-row Ad test split")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    template = template.read_text(encoding="utf-8")
    prompts, answers = [], []
    for row in rows.to_pylist():
        messages = json.loads(row["messages"])
        if [m["role"] for m in messages] != ["system", "user"]:
            raise ValueError("Unexpected conversation")
        turns = [
            {"role": m["role"], "content": "".join(x["text"] for x in m["content"])}
            for m in messages
        ]
        prompts.append(
            tokenizer.apply_chat_template(
                turns,
                chat_template=template,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        answers.append(json.loads(row["metadata"])["answer"])
    return prompts, answers


async def measure(client, url, prompts, concurrency):
    async def counters():
        async with client.get(url + "/batches") as response:
            response.raise_for_status()
            return Counter(await response.json())

    async def request(prompt):
        start = time.perf_counter()
        async with client.post(url + "/recommend", data=prompt) as response:
            response.raise_for_status()
            choices = await response.json()
        if len(choices) != WIDTH:
            raise ValueError("Incomplete response")
        return (time.perf_counter() - start) * 1000, choices

    await asyncio.gather(*(request(p) for p in prompts[:8]))
    before = await counters()
    pending = iter(enumerate(prompts))
    results = [None] * len(prompts)
    completed = 0

    async def consumer():
        nonlocal completed
        for i, prompt in pending:
            results[i] = await request(prompt)
            completed += 1
            if completed % 1024 == 0:
                print(url, completed, flush=True)

    start = time.perf_counter()
    await asyncio.gather(*(consumer() for _ in range(concurrency)))
    seconds = time.perf_counter() - start
    batches = await counters() - before
    if sum(int(k) * v for k, v in batches.items()) != len(prompts):
        raise ValueError("Use an exclusive gateway for this measurement")
    latency, rankings = zip(*results, strict=True)
    return rankings, {
        "requests": completed,
        "seconds": seconds,
        "requests_s": completed / seconds,
        "p50_p95_ms": np.percentile(latency, [50, 95]).tolist(),
        "batches": dict(batches),
    }


def evaluate(rankings, answers):
    values = []
    for predictions, answer in zip(rankings, answers, strict=True):
        if not all(SID.fullmatch(x) for x in predictions):
            raise ValueError("Expected complete semantic IDs")
        values.append(score(predictions, answer)[-1])
    return np.array(values)


async def run(args):
    prompts, answers = prepare(args.data, args.template, args.model)
    scores, lists = {}, {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as client:
        for key in ["on", "off"] if args.on_first else ["off", "on"]:
            rankings, metrics = await measure(
                client, getattr(args, key).rstrip("/"), prompts, args.concurrency
            )
            scores[key] = evaluate(rankings, answers)
            lists[key] = rankings
            metrics["recall_hit_ndcg_32"] = scores[key].mean(axis=0).tolist()
            print(key, json.dumps(metrics), flush=True)
    pairs = list(zip(lists["off"], lists["on"], strict=True))
    diff = scores["on"] - scores["off"]
    print(
        "paired",
        json.dumps(
            {
                "delta_pp": (100 * diff.mean(axis=0)).tolist(),
                "higher": (diff > 0).sum(axis=0).tolist(),
                "lower": (diff < 0).sum(axis=0).tolist(),
                "top1_equal": sum(a[0] == b[0] for a, b in pairs),
                "ordered_equal": sum(a == b for a, b in pairs),
                "same_set": sum(set(a) == set(b) for a, b in pairs),
                "overlap": sum(len(set(a) & set(b)) for a, b in pairs) / (WIDTH * len(pairs)),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "template", "model"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--concurrency", type=int, choices=(1, 4, 8, 16, 32), required=True)
    parser.add_argument("--off", required=True, help="Gateway URL with --maximum 1")
    parser.add_argument("--on", required=True, help="Gateway URL with --maximum 8")
    parser.add_argument("--on-first", action="store_true")
    asyncio.run(run(parser.parse_args()))
