# Text recommendation with fixed-length codes

Use this offline evaluator when a generative recommender returns one item
code per beam. It accepts rendered text, including application-specific chat
templates, and requires no OneRec vocabulary. The model must already run
on the selected vLLM-GR backend. This does not add an architecture or train
a model to recommend items.

## Prepare two JSON Lines files

Each dataset row contains a text prompt and one or more relevant item IDs.
Keep held-out targets out of the prompt. Only the prompt reaches the model.

```json
{"prompt":"Recently read: astronomy, optics. Next article:","targets":["article-7","article-9"]}
```

Each catalog row maps one fixed-length code to one item ID. Use actual
token IDs from the checkpoint. These examples are illustrative.

```json
{"token_ids":[120,405,970],"item_id":"article-7"}
{"token_ids":[120,406,981],"item_id":"article-9"}
```

The catalog is a scoring lookup. It does not constrain generation. To restrict
generation, configure a compatible constraint table separately. Do not build
that table from evaluation targets. The lookup is held in host memory.

## Run

Use an existing [engine configuration](../configuration/README.md) with
matching beam widths, step count and batch sizes. Include singleton requests
for the final partial batch. With three steps and width 32, use
`beam_width: [32, 32, 32]` and `candidate_width: [32, 32, 32]` under `gr`.

```bash
python -m benchmarks.text_recommendation \
  --model "$MODEL" --config "$CONFIG" \
  --dataset requests.jsonl --catalog items.jsonl \
  --steps 3 --beam-width 32 --batch-size 8 --cutoffs 1 10 32
```

For models with single-token boundaries, set `--begin-token` and
`--end-token` as needed. Exclude those tokens from the codes, prompt and
step count. Each ranked candidate is matched by token ID without decoding
its text. Duplicate items and unknown codes occupy their original ranks
and receive no additional credit. Missing beams earn no credit.

Recall, hit rate and binary NDCG are averaged over requests, with unique
relevant items per request. An empty target set is rejected. Check
`unmapped` and `returned` before interpreting accuracy. Timing covers the
compact beam call, including the first call and any singleton tail calls,
and excludes tokenization, startup, catalog loading and scoring. Use the
[throughput benchmark](throughput.md) for performance comparisons.

## Qwen3.5 text-only reference backend

Qwen3 is supported by the persistent GR beam path for compatible checkpoints.
Qwen3.5 interleaves full attention with Gated DeltaNet recurrent layers. Use
the native vLLM-Ascend beam-search backend for Qwen3.5 text recommendation
evaluation. Persistent GR beam branching and replay require separate support
for recurrent-state ownership and copying.

Use a native engine YAML configuration without a GR section:

```yaml
tensor_parallel_size: 1
dtype: bfloat16
language_model_only: true
enforce_eager: true
max_model_len: 512
max_num_batched_tokens: 512
max_num_seqs: 16
gpu_memory_utilization: 0.25
enable_prefix_caching: false
```

```bash
VLLM_PLUGINS=ascend VLLM_WORKER_MULTIPROC_METHOD=spawn \
python -m benchmarks.text_recommendation \
  --backend native --model "$MODEL" --config qwen35.yaml \
  --dataset requests.jsonl --catalog items.jsonl \
  --steps 3 --beam-width 4 --batch-size 2 --cutoffs 1 4
```

Native mode returns full upstream beam outputs, scores the generated token
suffix, and supports unconstrained fixed-length codes. GR-specific token
boundaries, catalog-constrained decoding and compact output are unavailable
in this mode. A base language model also needs a recommendation-specific
checkpoint or item-code mapping for meaningful recommendation accuracy.

Initial validation used Qwen3.5-0.8B on Ascend 950DT, vLLM 0.34.0, BF16,
TP1 and eager execution. Two text prompts with beam width four and three
generation steps returned all eight beams; a repeated native call reproduced
the token IDs and cumulative log probabilities exactly. The evaluator also
completed the two-row fixture (eight beams returned). The fixture verifies
execution and scoring mechanics only.

### Experimental recurrent beam state validation

The Qwen3.5-0.8B model has 18 Gated DeltaNet layers and six full-attention
layers. Each GDN layer needs independent convolution and recurrent states
for every surviving beam. The experimental state storage copies selected
parents through scratch storage before overwriting any active state slot.
This handles duplicated parents and parent reordering.

On Ascend 950DT (vLLM/vLLM-Ascend 0.34.0, BF16, TP1), native GDN operator
tests matched independent beam outputs and states exactly, including a
fixed-width NPU graph replay with changed parent indices.

A separate model probe uses the native vLLM-Ascend worker in eager mode.
It prefills two prompts once, selects four beams per prompt, then runs two
persistent decode steps, gathering recurrent state and copying full-attention
pages at each beam decision. It compares logits to full prompt recomputation
on the same model.

| Decode step | Matching argmax | Max absolute logit difference | Mean absolute logit difference |
| --- | ---: | ---: | ---: |
| 1 | 8/8 | 0.1875 | 0.02361 |
| 2 | 8/8 | 0.3750 | 0.02877 |

The second decision selected parents `[[1, 0, 0, 2], [1, 3, 3, 0]]`.
The model probe covers short sequences within a single logical cache block.

```bash
VLLM_PLUGINS=ascend VLLM_WORKER_MULTIPROC_METHOD=spawn \
VLLM_USE_V2_MODEL_RUNNER=1 python -m benchmarks.qwen.hybrid_beam_probe \
  --model "$MODEL"
```

Use Qwen3.5-0.8B in a dedicated native vLLM-Ascend environment for the probe.
The independent GR runtime still needs hybrid cache-group scheduling,
native GDN prefill/decode integration and full-attention cache ownership.
The probe does not establish end-to-end GR graph replay, throughput gains,
or recommendation accuracy.

### Experimental shared prompt pages

The multi-page attention prototype reserves complete prompt blocks once per
request. Every active beam has its own mutable suffix reservation, which
includes any partial prompt block. Parent selection gathers only mutable
blocks and preserves shared prefix storage. Logical block IDs and physical
kernel-page geometry are handled independently.

CPU regression tests cover duplicate and reordered parents, width changes,
padded physical storage, multiple logical blocks and boundary-crossing token
slot mappings. The native graph replay regression and the model probe with
shared pages require a free Ascend device and have not been run yet.

To exercise the new page ownership path in the native model probe:

```bash
VLLM_PLUGINS=ascend VLLM_WORKER_MULTIPROC_METHOD=spawn \
VLLM_USE_V2_MODEL_RUNNER=1 python -m benchmarks.qwen.hybrid_beam_probe \
  --model "$MODEL" --shared-prefix-pages --prompt-tokens 641
```

This configuration uses the experimental native worker adapter with
`mamba_cache_mode=none`. It is not enabled in the independent GR executor.
