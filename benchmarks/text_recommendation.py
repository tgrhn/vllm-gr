# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Offline ranking evaluation for text prompts and fixed-length item codes."""

import argparse
import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from benchmarks.metrics import distribution_ms


def read_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError("expected a JSON object per line")
            yield row


def item_ids(values: object) -> list[str]:
    if (
        not isinstance(values, list)
        or not values
        or not all(isinstance(x, str) and x.strip() for x in values)
    ):
        raise ValueError("expected non-empty item IDs")
    return values


def load_catalog(rows: Iterable[dict[str, Any]], steps: int) -> dict[tuple[int, ...], str]:
    """Map generated codes to items without constraining generation."""
    mapping = {}
    for row in rows:
        code = row["token_ids"]
        if (
            not isinstance(code, list)
            or len(code) != steps
            or any(type(t) is not int or t < 0 for t in code)
        ):
            raise ValueError("invalid item code")
        key = tuple(code)
        item = item_ids([row["item_id"]])[0]
        if key in mapping:
            raise ValueError("duplicate item code")
        mapping[key] = item
    if not mapping:
        raise ValueError("empty catalog")
    return mapping


def rank_metrics(
    predictions: Sequence[str | None], targets: Sequence[str], k: int
) -> dict[str, float]:
    """Unknown codes and duplicate items consume a rank and receive no gain."""
    relevant = set(targets)
    if not relevant or k < 1:
        raise ValueError("positive cutoff and non-empty targets required")
    hits = 0
    dcg = 0.0
    for rank, item in enumerate(predictions[:k], 1):
        if item is not None and item in relevant:
            hits += 1
            dcg += 1 / math.log2(rank + 1)
            relevant.remove(item)
    total = len(relevant) + hits
    ideal = sum(1 / math.log2(i + 2) for i in range(min(total, k)))
    return {f"recall@{k}": hits / total, f"hit_rate@{k}": float(hits > 0), f"ndcg@{k}": dcg / ideal}


def evaluate(
    llm: Any,
    params: Any,
    rows: Iterable[dict[str, Any]],
    catalog: Mapping[tuple[int, ...], str],
    *,
    batch_size: int,
    cutoffs: Sequence[int],
    native: bool = False,
) -> dict[str, Any]:
    from vllm.inputs import tokens_input

    if batch_size < 1 or not cutoffs or any(not 1 <= k <= params.beam_width for k in cutoffs):
        raise ValueError("invalid batch size or cutoff")
    tokenizer = llm.get_tokenizer()
    run_id = uuid4().hex
    ks = sorted(set(cutoffs))
    data = iter(rows)
    totals: dict[str, float] = {}
    timings = []
    n = unknown = returned = 0
    prefix = int(getattr(params, "begin_token", None) is not None)
    suffix = int(getattr(params, "end_token", None) is not None)
    while batch := list(islice(data, batch_size)):
        prompts = [row["prompt"] for row in batch]
        if not all(isinstance(p, str) and p.strip() for p in prompts):
            raise ValueError("expected rendered text prompts")
        targets = [item_ids(row["targets"]) for row in batch]
        encoded = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        inputs = [
            tokens_input(ids, cache_salt=f"{run_id}-{n + i}") for i, ids in enumerate(encoded)
        ]
        if len(inputs) != len(batch):
            raise RuntimeError("tokenizer batch size mismatch")
        start = perf_counter()
        # Graph configurations may only allow singleton and full batches.
        if native:
            outputs = llm.beam_search(inputs, params, use_tqdm=False)
        elif len(inputs) == batch_size:
            outputs = llm.beam_search(inputs, params, output_mode="compact")
        else:
            outputs = [
                output
                for request in inputs
                for output in llm.beam_search([request], params, output_mode="compact")
            ]
        timings.append((perf_counter() - start) * 1000)
        for output, truth, prompt_ids in zip(outputs, targets, encoded, strict=True):
            ranked = []
            for candidate in output.sequences:
                if native:
                    if list(candidate.tokens[: len(prompt_ids)]) != list(prompt_ids):
                        raise RuntimeError("native beam output does not contain the original prompt")
                    ids = candidate.tokens[len(prompt_ids) :]
                else:
                    ids = candidate.token_ids
                code = tuple(ids[prefix : len(ids) - suffix])
                ranked.append(catalog.get(code) if len(ids) == params.max_tokens else None)
            returned += len(ranked)
            unknown += ranked.count(None)
            for k in ks:
                for key, value in rank_metrics(ranked, truth, k).items():
                    totals[key] = totals.get(key, 0.0) + value
            n += 1
    if not n:
        raise ValueError("empty dataset")
    return {
        "requests": n,
        "returned": returned,
        "unmapped": unknown,
        "batch_ms": distribution_ms(timings),
        "requests_per_second": 1000 * n / sum(timings),
        **{key: value / n for key, value in totals.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", choices=("gr", "native"), default="gr")
    for name in ("config", "dataset", "catalog"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--beam-width", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--begin-token")
    parser.add_argument("--end-token")
    parser.add_argument("--cutoffs", nargs="+", type=int)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.backend == "native":
        if args.begin_token is not None or args.end_token is not None:
            parser.error("native beam search does not support GR token boundaries")
        from vllm import LLM
        from vllm.sampling_params import BeamSearchParams as NativeBeamSearchParams

        from vllm_gr.config.parser import read_settings
        from vllm_gr.engine.startup import native_settings

        document = read_settings(args.config)
        if "gr" in document or "vllm_gr" in (document.get("additional-config") or {}):
            parser.error("native backend requires a native vLLM configuration without GR settings")
        settings = native_settings(document)
        settings["model"] = args.model
        llm = LLM(**settings)
        params = NativeBeamSearchParams(
            beam_width=args.beam_width, max_tokens=args.steps, temperature=0.0, ignore_eos=True
        )
        report = evaluate(
            llm,
            params,
            read_rows(args.dataset),
            load_catalog(read_rows(args.catalog), args.steps),
            batch_size=args.batch_size,
            cutoffs=args.cutoffs or [args.beam_width],
            native=True,
        )
        print(json.dumps(report))
        return

    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    catalog = load_catalog(read_rows(args.catalog), args.steps)
    params = BeamSearchParams(
        beam_width=args.beam_width,
        max_tokens=args.steps + int(args.begin_token is not None) + int(args.end_token is not None),
        begin_token=args.begin_token,
        end_token=args.end_token,
        temperature=0.0,
        ignore_eos=True,
        include_stop_str_in_output=True,
    )
    with GRLLM(model=args.model, config=args.config) as llm:
        report = evaluate(
            llm,
            params,
            read_rows(args.dataset),
            catalog,
            batch_size=args.batch_size,
            cutoffs=args.cutoffs or [args.beam_width],
        )
        print(json.dumps(report))


if __name__ == "__main__":
    main()
