# OneRec-1.7B tensor parallelism on Ascend 950DT

Offline BF16 Beam evaluation on the [RecIF Ad test split](ascend_950dt_results.md).
Each run scored 27,677 real requests in 3,460 batches of eight, including a
final batch with three padding rows excluded from scoring. Throughput divides
real requests by summed beam search time. Percentiles are batch latencies.
Three warmups, prompt rendering, tokenization and scoring are outside timing.
Some runs shared a host on disjoint devices. These are single runs, not HTTP
serving results. The synthetic catalog speedups are a separate experiment.

| TP | Mode | Requests/s | P50 ms | P95 ms | Same-TP speedup |
|---:|---|---:|---:|---:|---:|
| 1 | Eager | 74.89 | 106.49 | 112.91 | — |
| 1 | Graph | 103.16 | 77.46 | 83.72 | 1.38x |
| 2 | Eager | 64.20 | 124.00 | 132.67 | — |
| 2 | Graph | 91.38 | 87.35 | 94.11 | 1.42x |
| 4 | Eager | 66.65 | 121.04 | 132.10 | — |
| 4 | Graph | 133.24 | 59.99 | 64.03 | 2.00x |
| 8 | Eager | 63.79 | 125.65 | 143.69 | — |
| 8 | Graph | 168.11 | 47.41 | 50.44 | 2.64x |

Rank zero recorded 6,920 full graph dispatches and zero fallbacks per graph
run. TP8 had the highest throughput. TP1 graph had the highest throughput
per NPU. TP2 graph was slower than TP1 graph.

## Semantic ID quality

Each cell gives mean recall / hit rate / NDCG in percent. Only the first
occurrence of a predicted SID earns credit. Relevance is binary.

| TP | Mode | @1 | @10 | @32 |
|---:|---|---|---|---|
| 1 | Eager | 0.590 / 1.976 / 1.976 | 3.605 / 11.121 / 2.570 | 7.573 / 21.805 / 3.892 |
| 1 | Graph | 0.586 / 1.969 / 1.969 | 3.584 / 11.099 / 2.562 | 7.555 / 21.801 / 3.887 |
| 2 | Eager | 0.590 / 1.966 / 1.966 | 3.630 / 11.143 / 2.590 | 7.561 / 21.689 / 3.896 |
| 2 | Graph | 0.575 / 1.940 / 1.940 | 3.643 / 11.204 / 2.588 | 7.544 / 21.668 / 3.886 |
| 4 | Eager | 0.585 / 1.951 / 1.951 | 3.569 / 11.016 / 2.556 | 7.507 / 21.657 / 3.872 |
| 4 | Graph | 0.584 / 1.940 / 1.940 | 3.559 / 10.995 / 2.552 | 7.502 / 21.639 / 3.869 |
| 8 | Eager | 0.586 / 1.951 / 1.951 | 3.555 / 11.034 / 2.553 | 7.488 / 21.570 / 3.864 |
| 8 | Graph | 0.585 / 1.958 / 1.958 | 3.548 / 11.027 / 2.547 | 7.471 / 21.541 / 3.857 |

## Correctness and scope

All 1,710 BF16 shard checks matched the checkpoint exactly (114 per rank
across TP1/2/4/8). These include embedding, tied LM head and 28 layers of
QKV, attention output, gate/up and down projections. vLLM handles weight
partitioning. GR sizes its KV buffers per rank and releases non-output worker
sessions before subsequent batches.

On the same eight prefill prompts, all ranks within each TP group agreed.
Compared with TP1 eager, maximum absolute logit difference was 0.25 for
TP2/4/8, with 7/8, 7/8 and 8/8 top-1 matches. This bound applies only to
prefill. Decode beams diverged. On the full split, graph top-1 SIDs matched
TP1 eager for 26,953 / 23,783 / 23,735 / 23,634 requests respectively.
Mean top-32 set overlap was 98.50% / 91.80% / 91.60% / 91.48%.
Similar aggregate quality does not imply identical recommendations.

Validated with vLLM 0.34.0 on one host, dense Qwen3 OneRec, full vocabulary,
beam 32, three code steps, forced boundaries and isolated cache salts.
Keep PP, DP and context parallelism at one. Disable expert parallelism,
User KV and stage-specific LM-head projection for TP.

## Reproduce

Use the native Ascend environment with PyArrow and the data and template
revisions linked above. Set the visible devices for the requested TP size.
The standalone runner uses the same settings as the measurement harness.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export HCCL_BUFFSIZE=200
python benchmarks/beam_search/ascend_recif_ad.py \
  --model "$ONEREC" --data "$AD_PARQUET" --template "$QWEN3_SOFT_SWITCH" \
  --tp 4 --mode graph
```

Repeat with eager and graph at each TP size. Use --limit 17 for a smoke test.

## Why the TP rankings differ

See the [full RecIF evaluation](recif_full.md) for TP1 through TP8 with both eager and graph references.

The original 91.48% overlap used TP1 **eager** versus TP8 **graph**.
With both runs in graph mode, 810,281 of 885,664 top-32 slots matched
as sets (91.49%). Only 395 requests had identical sets. Recall@32 rose
on 346 rows, fell on 405 and stayed equal on 26,926. TP8 lost 72 hit
requests overall. Mean recall dropped from 7.555% to 7.471% (−0.0847
percentage points). Eager versus eager also yielded 91.49% overlap.
Each TP reproduced its own ordered graph lists on all 1,024 replayed rows.

On eight eager prompts, the first 64 positions had identical embeddings,
QKV outputs and inputs to layer zero's attention output projection after
assembling the shards. Its output differed on 81,152/131,072 elements
(max absolute error 0.015625). On CPU, summing FP32 shard products before
rounding to BF16 reproduced all TP1 outputs in this sample. Summing the
already rounded NPU partial products in FP32 still differed from TP1 on
54,784 elements. The actual distributed BF16 reduction differed from that
last reconstruction on 72,256 elements. These counts overlap.

The first beam step agreed with stable descending sort on each rank-zero
logit tensor. Six of eight prompts exchanged one candidate at the cutoff,
each involving a tie on at least one side. Changing the tie-break alone
cannot restore the input logits.

For a controlled eager ablation, we changed only the attention output
and MLP down projections on the first 256 Ad requests.

| TP8 projection method | Mean set overlap with TP1 eager |
|---|---:|
| BF16 shards and reduction | 91.25% |
| FP32 reduction only | 91.52% |
| FP32 projection and reduction | 91.78% |
| Full-width BF16 projection after gathering inputs | 99.57% |

The last control matched 243/256 ordered lists, 253/256 first choices
and all 256 recall scores. Other numerical differences remain. This control
replicates weights and gathers activations on every rank. It does not
preserve TP memory scaling. Use the benchmark's optional
`--full-row-reference --tp 8 --mode eager --limit 256` in a fresh process
with spare HBM. Production workers keep their normal sharded projections.
