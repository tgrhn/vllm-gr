# OneRec-1.7B on Ascend 950DT

## Tensor parallelism

The [TP branch](https://github.com/tgrhn/vllm-gr/tree/feat/gr-tp-support)
supports dense Qwen3 full-vocabulary beam search on one host. Each BF16 run
used all 27,677 OpenOneRec-RecIF Ad test requests, batch 8 and beam 32.
Times cover offline beam search. Latency is per batch and quality is scored
by semantic ID. Speedup compares graph with eager at the same TP.

| TP | Mode | Req/s | Speedup | P50 / P95 (ms) | Recall@32 | Hit@32 | NDCG@32 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Eager | 74.89 | — | 106.49 / 112.91 | 7.573% | 21.805% | 3.892% |
| 1 | Graph | 103.16 | 1.38× | 77.46 / 83.72 | 7.555% | 21.801% | 3.887% |
| 2 | Eager | 64.20 | — | 124.00 / 132.67 | 7.561% | 21.689% | 3.896% |
| 2 | Graph | 91.38 | 1.42× | 87.35 / 94.11 | 7.544% | 21.668% | 3.886% |
| 4 | Eager | 66.65 | — | 121.04 / 132.10 | 7.507% | 21.657% | 3.872% |
| 4 | Graph | 133.24 | 2.00× | 59.99 / 64.03 | 7.502% | 21.639% | 3.869% |
| 8 | Eager | 63.79 | — | 125.65 / 143.69 | 7.488% | 21.570% | 3.864% |
| 8 | Graph | 168.11 | 2.64× | 47.41 / 50.44 | 7.471% | 21.541% | 3.857% |

TP8 graph led in total throughput. TP1 graph led per device. Each graph
run recorded 6,920 full dispatches and zero fallbacks on rank zero.

- All 1,710 BF16 weight slices matched the checkpoint exactly.
- On eight matched prefill prompts, the maximum absolute logit difference
  from TP1 eager was 0.25. Rankings changed. TP8 graph and TP1 eager shared
  91.48% of their top-32 candidates on average.
- CPU configuration and input tests passed 328/328. Ascend host tests
  passed 218/218. With the NPU plugin enabled, two configuration tests
  failed on both the baseline and TP branch with the complete-prefill check.

[Full results, scope and reproduction](https://github.com/tgrhn/vllm-gr/blob/feat/gr-tp-support/docs/benchmarking/ascend_tensor_parallel.md)
· [Earlier single-device results](README.md#ascend-950dt-results)
