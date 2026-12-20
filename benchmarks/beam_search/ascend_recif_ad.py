# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Offline OneRec Ad evaluation. Only aggregated metrics are printed."""

import argparse
import json
import math
import re
from pathlib import Path
from time import perf_counter

import numpy as np

SID = re.compile(r"<\|sid_begin\|><s_a_\d+><s_b_\d+><s_c_\d+><\|sid_end\|>")
BATCH = 8
WIDTH = 32
K_VALUES = (1, 10, 32)


def score(predictions: list[str], answer: str) -> list[list[float]]:
    targets = SID.findall(answer)
    if not targets or "".join(targets) != answer:
        raise ValueError("Invalid Ad target")
    truth = set(targets)
    if len(predictions) != WIDTH or not all(SID.fullmatch(x) for x in predictions):
        raise ValueError("Expected 32 complete semantic IDs")
    hits = [i for i, x in enumerate(predictions) if x in truth and x not in predictions[:i]]
    discount = [1 / math.log2(i + 2) for i in range(WIDTH)]
    metrics = []
    for k in K_VALUES:
        ranks = [i for i in hits if i < k]
        dcg = sum(discount[i] for i in ranks)
        ideal = sum(discount[: min(k, len(truth))])
        metrics.append([len(ranks) / len(truth), float(bool(ranks)), dcg / ideal])
    return metrics


class ReferenceWorkerExtension:
    def install_full_row_reference(self):
        use_full_row_reference(self)


def use_full_row_reference(worker):
    """Diagnostic only. Reproduce the unsharded reduction order in an eager run."""
    import torch
    from vllm.distributed import tensor_model_parallel_all_gather

    class FullRow(torch.nn.Module):
        def __init__(self, projection):
            super().__init__()
            if not (
                projection.input_is_parallel
                and projection.reduce_results
                and projection.tp_size > 1
                and projection.bias is None
                and projection.weight.dtype == torch.bfloat16
            ):
                raise ValueError("Expected a bias-free BF16 row-parallel projection")
            self.return_bias = projection.return_bias
            self.register_buffer(
                "weight",
                tensor_model_parallel_all_gather(
                    projection.weight.contiguous(), dim=-1
                ).contiguous(),
                persistent=False,
            )

        def forward(self, x):
            inputs = tensor_model_parallel_all_gather(x.contiguous(), dim=-1)
            result = torch.nn.functional.linear(inputs, self.weight)
            return (result, None) if self.return_bias else result

    with torch.inference_mode():
        for layer in worker.get_model().model.layers:
            layer.self_attn.o_proj = FullRow(layer.self_attn.o_proj)
            layer.mlp.down_proj = FullRow(layer.mlp.down_proj)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "template"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--tp", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--mode", choices=("eager", "graph"), required=True)
    parser.add_argument("--limit", type=int, help="Smoke test only")
    parser.add_argument(
        "--full-row-reference",
        action="store_true",
        help="Eager TP diagnostic only. Replicate attention output and MLP down weights.",
    )
    args = parser.parse_args()
    if args.full_row_reference and (args.mode != "eager" or args.tp == 1):
        parser.error("--full-row-reference requires eager TP > 1")

    import pyarrow.parquet as pq
    from vllm.inputs import tokens_input

    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    rows = pq.read_table(args.data, columns=["messages", "metadata"])
    n = len(rows) if args.limit is None else min(args.limit, len(rows))
    if n < 1 or len(rows) < BATCH:
        parser.error("Need at least one request and a full warmup batch")
    template = args.template.read_text(encoding="utf-8")
    graph = args.mode == "graph"
    gr = {
        "beam_graph_enabled": graph,
        "beam_batch_sizes": [1, BATCH],
        "worker_decision": True,
        "beam_width": [WIDTH] * 3,
        "candidate_width": [WIDTH] * 3,
        "max_decode_steps": 3,
        "constraint_mode": "none",
        "constraint_table": None,
        "decode_graph_batch_size": BATCH,
    }
    if not graph:
        gr["prefill_graph_enabled"] = False
    params = BeamSearchParams(
        beam_width=WIDTH,
        max_tokens=5,
        temperature=0.0,
        ignore_eos=True,
        include_stop_str_in_output=True,
        begin_token="<|sid_begin|>",
        end_token="<|sid_end|>",
        length_penalty=1.0,
    )
    with GRLLM(
        model=str(args.model.resolve()),
        tensor_parallel_size=args.tp,
        worker_extension_cls=(
            "benchmarks.beam_search.ascend_recif_ad.ReferenceWorkerExtension"
            if args.full_row_reference
            else ""
        ),
        gr=gr,
        attention_config={"backend": "CUSTOM"},
        async_scheduling=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=False,
        max_model_len=2048,
        max_num_batched_tokens=BATCH * 1025,
        max_num_seqs=WIDTH,
        max_logprobs=WIDTH,
        gpu_memory_utilization=0.20,
        enforce_eager=not graph,
    ) as llm:
        if args.full_row_reference:
            llm.collective_rpc("install_full_row_reference")
        tokenizer = llm.get_tokenizer()

        def encode(i: int) -> list[int]:
            messages = json.loads(rows["messages"][i].as_py())
            if [turn["role"] for turn in messages] != ["system", "user"]:
                raise ValueError("Expected system and user messages")
            turns = [
                {"role": turn["role"], "content": "".join(x["text"] for x in turn["content"])}
                for turn in messages
            ]
            prompt = tokenizer.apply_chat_template(
                turns,
                tokenize=False,
                chat_template=template,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return tokenizer.encode(prompt, add_special_tokens=False)

        def run(ids, salt):
            prompts = [tokens_input(x, cache_salt=f"{salt}-{j}") for j, x in enumerate(ids)]
            start = perf_counter()
            outputs = llm.beam_search(prompts, params, output_mode="compact")
            elapsed = perf_counter() - start
            if len(outputs) != BATCH:
                raise RuntimeError("Incomplete batch")
            return outputs, elapsed

        def counters():
            if not graph:
                return {}
            return llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]

        warm = [encode(i) for i in range(BATCH)]
        for j in range(3):
            run(warm, f"warm{j}")
        before = counters()
        seconds = []
        totals = np.zeros((len(K_VALUES), 3))
        for start in range(0, n, BATCH):
            ids = [encode(i) for i in range(start, min(start + BATCH, n))]
            outputs, dt = run(ids + warm[: BATCH - len(ids)], str(start))
            seconds.append(dt)
            for j, output in enumerate(outputs[: len(ids)]):
                predictions = [
                    "".join(tokenizer.convert_ids_to_tokens(list(seq.token_ids)))
                    for seq in output.sequences[:WIDTH]
                ]
                answer = json.loads(rows["metadata"][start + j].as_py())["answer"]
                totals += score(predictions, answer)
        after = counters()
        report = {
            "tp": args.tp,
            "full_row_reference": args.full_row_reference,
            "mode": args.mode,
            "requests": n,
            "requests_per_second": n / sum(seconds),
            "batch_ms_p50_p95": np.percentile(np.array(seconds) * 1000, [50, 95]).tolist(),
            "recall_hr_ndcg": dict(zip(K_VALUES, (totals / n).tolist(), strict=True)),
            "graph": {
                key: after[key] - before[key] for key in ("full_dispatches", "fallbacks") if graph
            },
        }
        print(json.dumps(report))


if __name__ == "__main__":
    main()
