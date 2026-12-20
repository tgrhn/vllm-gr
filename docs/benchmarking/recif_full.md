# OneRec on Ascend 950DT: complete RecIF Ad evaluation

Each row covers all 27,677 held-out Ad requests. BF16, beam width 32, three
SID steps, no catalog, thinking disabled. See [pinned inputs](ascend_950dt_results.md)
and [aggregate results](recif_full_results.json). Scores below use semantic
IDs and macro averaging. Deltas are percentage points, computed before rounding.
The two experiments use different batch shapes and timing boundaries.

## HTTP gateway

One prompt per client request, TP1 graph, loopback. Each pair used the
same NPU, server and gateway code with maximum batch size 1 (off) or 8 (on).
Eight warmups per mode are excluded. C4 and C16 ran on first. Other pairs
ran off first. Independent jobs shared a host on disjoint devices.
A single pass per setting measures this run, not variance across deployments.

| In flight | Off req/s | On req/s | Ratio | Off P50 / P95 ms | On P50 / P95 ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 43.49 | 41.58 | 0.96× | 22.74 / 25.27 | 23.79 / 26.32 |
| 4 | 53.93 | 60.76 | 1.13× | 74.12 / 78.52 | 65.62 / 70.33 |
| 8 | 53.70 | 79.78 | 1.49× | 148.88 / 155.18 | 101.01 / 108.08 |
| 16 | 53.54 | 97.12 | 1.81× | 298.53 / 307.29 | 164.55 / 173.15 |
| 32 | 53.99 | 105.62 | 1.96× | 592.65 / 604.27 | 302.65 / 314.69 |

| In flight | Recall@32 % off → on | Δ pp | Hit@32 % off → on | Δ pp | NDCG@32 % off → on | Δ pp |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.5617 → 7.5617 | 0.0000 | 21.7943 → 21.7943 | 0.0000 | 3.8919 → 3.8919 | 0.0000 |
| 4 | 7.5617 → 7.5347 | -0.0269 | 21.7943 → 21.7473 | -0.0470 | 3.8919 → 3.8850 | -0.0069 |
| 8 | 7.5617 → 7.5407 | -0.0210 | 21.7943 → 21.7039 | -0.0903 | 3.8919 → 3.8774 | -0.0144 |
| 16 | 7.5617 → 7.5370 | -0.0247 | 21.7943 → 21.7292 | -0.0650 | 3.8919 → 3.8724 | -0.0194 |
| 32 | 7.5617 → 7.5468 | -0.0149 | 21.7943 → 21.7726 | -0.0217 | 3.8919 → 3.8868 | -0.0050 |

| In flight | Mean set overlap % | Same ordered list | Same first SID | Recall rose | Recall fell |
|---:|---:|---:|---:|---:|---:|
| 1 | 100.0000 | 27677 | 27677 | 0 | 0 |
| 4 | 96.7728 | 13819 | 26171 | 142 | 147 |
| 8 | 94.1232 | 15 | 24906 | 248 | 265 |
| 16 | 96.5625 | 11352 | 26038 | 131 | 155 |
| 32 | 98.6860 | 22997 | 27007 | 49 | 56 |

Batching reduced all three aggregate scores at C4 through C32. At C32,
throughput nearly doubled at a cost of 0.0149 percentage points of recall.
At C8, only 15 ordered lists matched exactly despite a small aggregate
recall change. Keep batching optional where ranking stability matters.

## Full-width attention output and MLP down projections

TP1 already uses full-width projections. The two TP1 rows reuse complete
runs with the same checkpoint, inputs and decoding settings. The diagnostic
runs on TP2/4/8 used eager execution and fixed batches of eight with three
padding rows excluded from scoring. The graph reference also includes the
effect of changing execution mode. Use TP1 eager to isolate TP more closely.

| Mode | Recall@32 % | Hit@32 % | NDCG@32 % | Overlap vs TP1 graph % | Overlap vs TP1 eager % |
|---|---:|---:|---:|---:|---:|
| TP1 graph | 7.5555 | 21.8015 | 3.8873 | 100.0000 | 98.4992 |
| TP1 eager | 7.5732 | 21.8051 | 3.8923 | 98.4992 | 100.0000 |
| TP2 full-row | 7.5339 | 21.7690 | 3.8774 | 97.0447 | 97.6396 |
| TP4 full-row | 7.5594 | 21.7943 | 3.8919 | 98.7946 | 99.6299 |
| TP8 full-row | 7.5594 | 21.7943 | 3.8919 | 98.7946 | 99.6299 |

| Mode | Δ recall pp vs TP1 graph | Δ hit pp | Δ NDCG pp | Same ordered lists vs TP1 graph |
|---|---:|---:|---:|---:|
| TP1 graph | 0.0000 | 0.0000 | 0.0000 | 27677 |
| TP1 eager | +0.0178 | +0.0036 | +0.0049 | 22382 |
| TP2 full-row | -0.0216 | -0.0325 | -0.0099 | 17321 |
| TP4 full-row | +0.0039 | -0.0072 | +0.0046 | 23417 |
| TP8 full-row | +0.0039 | -0.0072 | +0.0046 | 23417 |

TP4 and TP8 produced identical ordered rankings across the split. The
[full-row control](ascend_tensor_parallel.md#why-the-tp-rankings-differ)
replicates projection weights and gathers activations on every rank. It is
a diagnostic, not the default path. Standard TP8 graph reached 91.49%
overlap with TP1 graph. The earlier 99.57% number compared 256 eager requests.

## Reproduction

Use the [gateway setup](recif_http.md) with two dedicated gateways on
ports 8081 and 8088 pointing to the same server. Run the following from
the checkout root. Use fresh processes and the appropriate visible NPU
list for each offline TP value. The HTTP client validates the full split
and uses the same SID scorer as the offline benchmark.

```bash
python -m benchmarks.beam_search.recif_http_accuracy \
  --model "$ONEREC" --data "$AD_PARQUET" --template "$QWEN3_SOFT_SWITCH" \
  --off http://127.0.0.1:8081 --on http://127.0.0.1:8088 --concurrency 32

python -m benchmarks.beam_search.ascend_recif_ad \
  --model "$ONEREC" --data "$AD_PARQUET" --template "$QWEN3_SOFT_SWITCH" \
  --tp 8 --mode eager --full-row-reference
```

Repeat at concurrency 1, 4, 8, 16 and 32. Pass `--on-first` for 4 and 16.
Repeat offline at TP2/4/8. For TP1 omit the optional flag and run both
modes. Set overlap is the per-request intersection size divided by 32.
Do not infer bitwise equality from similar average scores.
