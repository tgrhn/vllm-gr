# OneRec HTTP batching on Ascend 950DT

See the [full 27,677-request evaluation](recif_full.md) for ranking quality and latency at each concurrency.

[Beam scheduling](../design/feature/async_scheduling.md#batch-ownership)
admits one fixed batch at a time. The [completion route](../../vllm_gr/entrypoints/openai/completion_batch_patch.py)
delegates ordinary single-prompt requests independently. Raising client
concurrency queues more work without increasing the number of prompts per
session. The example gateway combines pending prompts *before* admission.
The scheduler and worker ownership rules stay unchanged.

## Results

OneRec-1.7B BF16, TP1 graph, full vocabulary, three SID steps, width 32.
Each cell uses the first 256 [RecIF Ad requests](ascend_950dt_results.md)
after eight warmups. The same loopback server handled all variants in
sequence, with a new cache salt per upstream call. One logical request is
one prompt. Times include HTTP and queueing, excluding template rendering.
The direct route returns completion objects. The gateway returns 32 strings.
The maximum-one control uses the same gateway response format without batching.

| In flight | Direct req/s | Gateway max 1 req/s | Gateway max 8 req/s | Direct P50 / P95 ms | Max 8 P50 / P95 ms | Top-32 overlap with direct |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 44.13 | 43.42 | 41.03 | 22.29 / 24.96 | 24.14 / 26.59 | 100% |
| 4 | 53.83 | 53.82 | 70.64 | 74.13 / 79.27 | 56.31 / 62.12 | 94.10% |
| 8 | 53.89 | 53.90 | 78.28 | 147.91 / 154.31 | 101.66 / 107.83 | 93.43% |
| 16 | 53.78 | 53.79 | 95.19 | 296.10 / 305.39 | 163.09 / 173.91 | 96.59% |
| 32 | 53.67 | 53.77 | 103.48 | 594.14 / 603.76 | 303.24 / 314.07 | 97.64% |

At concurrency 32 the gateway made 35 upstream calls (31 batches of
eight, one of four, one of two and two singles). No batch declines were
logged. This isolates a batching bottleneck without attributing all remaining
latency to the scheduler. There was no gain at concurrency one.
The maximum-one control reproduced every direct ranking. With batching,
Recall@32 was 7.298% at concurrency 32 versus 7.363% direct. This small
sample cannot establish quality equivalence.

## Run the example

Use the [HTTP setup](../serving/README.md) with a trusted local OneRec
model served as `onerec`. The test used max length 2048, a 16384-token
batch budget, 32 sequences, max logprobs 32, async scheduling and complete
prefill. Set these options in the server YAML.

```yaml
gr:
  beam_graph_enabled: true
  beam_batch_sizes: [1, 2, 4, 8]
  worker_decision: true
  beam_width: [32, 32, 32]
  candidate_width: [32, 32, 32]
  max_decode_steps: 3
  constraint_mode: none
  decode_graph_batch_size: 8
attention-config:
  backend: CUSTOM
```

Run the [gateway](../../examples/online_serving/beam_search/recif_gateway.py)
with aiohttp installed. Use `--maximum 1` as the control.

```bash
python examples/online_serving/beam_search/recif_gateway.py --maximum 8 --wait-ms 1
curl -fsS http://127.0.0.1:8080/recommend --data-binary @rendered-prompt.txt
curl -fsS http://127.0.0.1:8080/batches
```

The two consumers share a bounded FIFO. Each sends the largest admitted
power-of-two batch available at the deadline. An overloaded queue returns
503. An upstream error fails that batch with 502. Use only trusted,
prevalidated prompts from one tenant with identical generation settings.
This loopback example has no authentication, per-caller options, streaming
or cross-tenant isolation.
