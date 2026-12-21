# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project


from typing import Any


class HybridProbe:
    """Worker extension for a dedicated native vLLM-Ascend diagnostic."""

    model_runner: Any

    def persistent_probe(self, prompts, width, shared_prefix_pages=False):
        from itertools import accumulate
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.v1.kv_cache_interface import MambaSpec
        from vllm_ascend.worker.v2.attn_utils import build_attn_metadata
        from vllm_ascend.attention.attention_v1 import AscendAttentionState
        from vllm_ascend.ascend_forward_context import set_ascend_forward_context
        from vllm_gr.platforms.npu.hybrid_attention_pages import HybridAttentionPages
        from vllm_gr.platforms.npu.recurrent_state import RecurrentBeamState

        r = self.model_runner
        model = r.get_model()
        cfg = r.vllm_config
        device = r.device
        groups = r.kv_cache_config.kv_cache_groups
        full = groups[0]
        assert len(groups) > 1
        assert cfg.cache_config.mamba_cache_mode == "none"
        if not shared_prefix_pages:
            assert max(map(len, prompts)) + 2 <= min(g.kv_cache_spec.block_size for g in groups)
        assert all(isinstance(g.kv_cache_spec, MambaSpec) for g in groups[1:])
        layers = cfg.compilation_config.static_forward_context
        root_states = {
            name: tuple(r.kv_caches_by_layer[name]) for g in groups[1:] for name in g.layer_names
        }
        bank = RecurrentBeamState(root_states, len(prompts), width)
        saved = {name: layers[name].kv_cache for name in root_states}
        for name, cache in bank.caches.items():
            layers[name].kv_cache = cache
        print("BANK", len(bank.caches), next(iter(bank.caches.values()))[0].shape, flush=True)
        block_size = full.kv_cache_spec.block_size
        kernel_size = r.attn_groups[0][0].kernel_block_size
        pages = block_size // kernel_size
        full_caches = {name: r.kv_caches_by_layer[name] for name in full.layer_names}
        attention_pages = (
            HybridAttentionPages(
                full_caches, list(map(len, prompts)), width, 2, block_size, kernel_size
            )
            if shared_prefix_pages
            else None
        )

        def forward(tokens, starts, counts, slots, prefill):
            n = len(tokens)
            pos = [
                p for start, toks in zip(starts, tokens) for p in range(start, start + len(toks))
            ]
            lengths = torch.tensor(counts, dtype=torch.int32)
            computed = torch.tensor(starts, dtype=torch.int32)
            query_starts = torch.tensor([0] + list(accumulate(map(len, tokens))), dtype=torch.int32)
            positions = torch.tensor(pos, device=device, dtype=torch.long)
            slot_ids = torch.tensor(slots, device=device, dtype=torch.int32)
            table = slot_ids[:, None]
            slotmap = torch.tensor(
                [
                    i * block_size + p
                    for i, start, toks in zip(slots, starts, tokens)
                    for p in range(start, start + len(toks))
                ],
                device=device,
                dtype=torch.int64,
            )
            full_table = table
            if attention_pages is not None:
                logical_tables, physical_slots = attention_pages.metadata(starts, counts)
                full_table = torch.tensor(logical_tables, device=device, dtype=torch.int32)
                slotmap = torch.tensor(physical_slots, device=device, dtype=torch.int64)
            maps = torch.stack([slotmap] + [torch.zeros_like(slotmap) for g in groups[1:]])
            with set_current_vllm_config(cfg):
                meta = build_attn_metadata(
                    attn_groups=r.attn_groups,
                    num_reqs=n,
                    num_tokens=len(pos),
                    query_start_loc_gpu=query_starts.to(device),
                    query_start_loc_cpu=query_starts,
                    max_query_len=max(map(len, tokens)),
                    seq_lens=lengths.to(device),
                    max_seq_len=max(counts),
                    block_tables=[full_table] + [table] * (len(groups) - 1),
                    slot_mappings=maps,
                    kv_cache_config=r.kv_cache_config,
                    seq_lens_cpu_upper_bound=lengths,
                    num_computed_tokens_cpu=computed,
                    positions=positions,
                    attn_state=AscendAttentionState.PrefillNoCache
                    if prefill
                    else AscendAttentionState.DecodeOnly,
                    is_prefilling=torch.full((n,), prefill, dtype=torch.bool),
                )
                with set_ascend_forward_context(
                    meta,
                    cfg,
                    num_tokens=len(pos),
                    num_actual_tokens=len(pos),
                    model_instance=model,
                    skip_compiled=True,
                ):
                    ids = torch.tensor(
                        [t for ts in tokens for t in ts], device=device, dtype=torch.long
                    )
                    h = model(
                        input_ids=ids,
                        positions=positions.unsqueeze(0).expand(3, -1).contiguous(),
                        intermediate_tensors=None,
                        inputs_embeds=None,
                    )
                    return model.compute_logits(
                        h.index_select(0, query_starts[1:].to(device, dtype=torch.long) - 1)
                    ).float()

        def fork_full(parents, old_width):
            if attention_pages is not None:
                attention_pages.fork(parents)
                return
            source = (
                (torch.arange(len(prompts), device=device)[:, None] * old_width + parents + 1)
                .flatten()
                .tolist()
            )
            for name in full.layer_names:
                for cache in r.kv_caches_by_layer[name]:
                    snapshot = [cache[i * pages : (i + 1) * pages].clone() for i in source]
                    for i, src in enumerate(snapshot, 1):
                        cache[i * pages : (i + 1) * pages].copy_(src)

        try:
            with torch.inference_mode():
                logits = forward(
                    prompts,
                    [0] * len(prompts),
                    list(map(len, prompts)),
                    list(range(1, len(prompts) + 1)),
                    True,
                )
                scores, tokens = torch.log_softmax(logits, -1).topk(width)
                initial_tokens = tokens.cpu().tolist()
                parents = torch.zeros_like(tokens)
                fork_full(parents, 1)
                bank.fork(parents)
                lengths = [len(p) for p in prompts for _ in range(width)]
                chosen = [[x] for row in initial_tokens for x in row]
                next_logits = forward(
                    chosen,
                    lengths,
                    [x + 1 for x in lengths],
                    list(range(1, len(chosen) + 1)),
                    False,
                )
                candidates = torch.log_softmax(next_logits, -1).reshape(len(prompts), width, -1)
                vocab = candidates.shape[-1]
                _, selected = (candidates + scores.unsqueeze(-1)).flatten(1).topk(width)
                parents = selected // vocab
                next_tokens = selected % vocab
                fork_full(parents, width)
                bank.fork(parents)
                final_logits = forward(
                    [[t] for row in next_tokens.cpu().tolist() for t in row],
                    [x + 1 for x in lengths],
                    [x + 2 for x in lengths],
                    list(range(1, len(chosen) + 1)),
                    False,
                )
                print("SELECTED_PARENTS", parents.cpu().tolist(), flush=True)
                # Full recomputation of both decode stages on the same model.
                references = [
                    [p + [t] for p, row in zip(prompts, initial_tokens) for t in row],
                    [
                        p + [row[parent], token]
                        for p, row, ps, ts in zip(
                            prompts,
                            initial_tokens,
                            parents.cpu().tolist(),
                            next_tokens.cpu().tolist(),
                        )
                        for parent, token in zip(ps, ts)
                    ],
                ]
                results = []
                for stage, (reference_prompts, actual) in enumerate(
                    zip(references, (next_logits, final_logits)), 1
                ):
                    for cache in bank.caches.values():
                        for plane in cache:
                            plane.zero_()
                    if shared_prefix_pages:
                        attention_pages = HybridAttentionPages(
                            full_caches,
                            list(map(len, reference_prompts)),
                            1,
                            1,
                            block_size,
                            kernel_size,
                        )
                    ref = forward(
                        reference_prompts,
                        [0] * len(chosen),
                        list(map(len, reference_prompts)),
                        list(range(1, len(chosen) + 1)),
                        True,
                    )
                    diff = (ref - actual).abs()
                    result = {
                        "stage": stage,
                        "max": diff.max().item(),
                        "mean": diff.mean().item(),
                        "argmax": int((ref.argmax(-1) == actual.argmax(-1)).sum().item()),
                        "rows": len(chosen),
                    }
                    print("MODEL_COMPARE", result, flush=True)
                    results.append(result)
                return results
        finally:
            for name, cache in saved.items():
                layers[name].kv_cache = cache


def main():
    import argparse
    from vllm import LLM

    parser = argparse.ArgumentParser(description="Experimental native Qwen3.5 recurrent beam probe")
    parser.add_argument("--model", required=True)
    parser.add_argument("--shared-prefix-pages", action="store_true")
    parser.add_argument("--prompt-tokens", type=int)
    args = parser.parse_args()
    if args.prompt_tokens is not None and (not args.shared_prefix_pages or args.prompt_tokens < 1):
        parser.error("--prompt-tokens requires --shared-prefix-pages and a positive length")
    context_len = max(512, (args.prompt_tokens or 0) + 2)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=context_len,
        max_num_batched_tokens=max(512, 8 * ((args.prompt_tokens or 0) + 2)),
        max_num_seqs=16,
        gpu_memory_utilization=0.25,
        language_model_only=True,
        enable_prefix_caching=False,
        worker_extension_cls="benchmarks.qwen.hybrid_beam_probe.HybridProbe",
    )
    tokenizer = llm.get_tokenizer()
    prompts = [
        tokenizer.encode(p)
        for p in [
            "Recommend the next movie after Inception and Interstellar:",
            "Recommend a science fiction book after Dune:",
        ]
    ]
    if args.prompt_tokens is not None:
        prompts = [
            (p * ((args.prompt_tokens + len(p) - 1) // len(p)))[: args.prompt_tokens]
            for p in prompts
        ]
    print(llm.collective_rpc("persistent_probe", args=(prompts, 4, args.shared_prefix_pages)))


if __name__ == "__main__":
    main()
