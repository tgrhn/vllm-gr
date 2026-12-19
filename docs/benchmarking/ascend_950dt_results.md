# Text recommendation on one Ascend 950DT

OneRec-1.7B processed **101.26 requests/s** on the full OpenOneRec-RecIF Ad
test split. At rank 32, mean recall was **7.56% for semantic IDs (SIDs)** and
**7.01% for product IDs (PIDs)**. These are two ways of scoring the same
predictions. The Qwen3 graph replay comparisons below use a synthetic catalog
and measure execution speed only.

## Real recommendations on the Ad test split

The offline run used 27,677 requests, 104,538 distinct targets summed across
requests and 885,664 returned candidates. Prompts averaged 733.03 tokens
before SID boundaries. We rendered the system and user turns with the
[OpenOneRec template and scoring code](https://github.com/Kuaishou-OneRec/OpenOneRec/tree/a969edcadd579a06c1966ae1db5984e02f48beff/benchmarks)
with thinking disabled. Targets were held out.

| Setting | Value |
| --- | --- |
| Model | [OneRec-1.7B BF16](https://huggingface.co/OpenOneRec/OneRec-1.7B/tree/cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b) |
| Data | [OpenOneRec-RecIF](https://huggingface.co/datasets/OpenOneRec/OpenOneRec-RecIF/tree/8f7cf2ee0b949e955a87a708d02024687be232c8), `benchmark_data/ad/ad_test.parquet` |
| Search | Batch 8, beam 32, three code steps, forced SID boundaries, full vocabulary, max length 2,048 |
| Runtime | Graph execution, compact results, isolated cache salts, three warmup batches |
| Timing | 3,460 batches, 273.332 s in beam search, 78.99 ms p50 and 85.20 ms p95 per batch |
| Replay counters | 6,920 full dispatches and zero fallbacks |

The final batch included three padding rows. Timing includes that batch,
but scores and throughput count only real requests. An earlier run returned
101.43 requests/s at 78.87 ms p50 and 85.06 ms p95. Ordered candidate hashes
matched for all 27,677 requests across the two runs. Neither run measured
HTTP serving or a real-data eager baseline.

| ID space | Rank | Mean recall | Requests with a hit | Hit rate | NDCG |
| --- | ---: | ---: | ---: | ---: | ---: |
| SID | 1 | 0.5857% | 545 | 1.97% | — |
| SID | 10 | 3.5839% | 3,072 | 11.10% | 0.02562 |
| SID | 32 | 7.5555% | 6,034 | 21.80% | 0.03887 |
| PID | 1 | 0.5036% | 467 | 1.69% | — |
| PID | 10 | 3.2958% | 2,846 | 10.28% | — |
| PID | 32 | 7.0063% | 5,639 | 20.37% | — |

Recall averages the fraction of unique targets retrieved per request. Hit
rate counts requests with any match. The reference scorer needed unique
targets converted to sets before intersection. PID scoring used the
`most_popular_after_downsampling` mapping with 1,519,078 entries. Of the
returned candidates, 3,910 had no PID mapping. The OpenOneRec reference
reports 7.07% Ad Recall@32. We could not establish the same ID convention
for that number, so we do not claim parity.

### What the profile and paired runs showed

Six warmed batches produced 8,482 kernels totaling 422.58 ms of summed
device time. Matmul accounted for 66.01%, RoPE 8.71%, fused inference
attention 3.92%, and sort 3.85%. Three kernels named for beam selection
accounted for 0.085% together. These shares exclude host work and do not
measure the critical path. Matmul is the first place to investigate.

| Experiment | Measured result | Decision |
| --- | --- | --- |
| Full vs compact output, 64 paired batches (512 requests) | Mean batch time 78.065 vs 78.145 ms, identical IDs and scores | No measured latency gain |
| Candidate width 32 vs 16 at later steps, first 2,048 requests | 101.41 vs 100.29 requests/s, 6.4766% SID Recall@32 for both, 16 rankings changed | Keep width 32 |
| Host decoding vs lookup, eight rounds over 885,664 candidates | 901.26 vs 101.74 ms, 8.86x faster lookup, 4.89 s setup, all mappings matched | Reuse across runs to amortize setup |

The host lookup timing is separate from model throughput. A check with the
[generic text evaluator](text_recommendation.md) on the first 512 Ad rows
returned 16,384 candidates, 64 unmapped, 101.60 requests/s and 6.3130%
SID Recall@32. This subset is not the full-split score.

## Controlled graph replay comparison

Each row compares eager and graph execution at fixed batch size. Latencies
are milliseconds per batch. Throughput divides real requests by total
timed seconds. Speedup divides eager p50 by graph p50.

| Model | Batch | Eager p50 | Graph p50 | Eager p95 | Graph p95 | Eager req/s | Graph req/s | p50 speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OneRec-1.7B | 1 | 56.150 | 12.207 | 56.775 | 12.339 | 17.787 | 81.823 | 4.60x |
| OneRec-1.7B | 2 | 78.303 | 13.487 | 78.818 | 13.655 | 25.523 | 148.084 | 5.81x |
| OneRec-1.7B | 4 | 63.403 | 16.807 | 63.879 | 16.880 | 63.147 | 238.073 | 3.77x |
| Qwen3-0.6B | 1 | 64.923 | 9.255 | 66.499 | 9.324 | 15.440 | 107.975 | 7.02x |
| Qwen3-0.6B | 2 | 68.901 | 10.192 | 69.743 | 10.282 | 29.001 | 195.821 | 6.76x |
| Qwen3-0.6B | 4 | 70.318 | 12.115 | 72.557 | 12.203 | 57.105 | 329.861 | 5.80x |

OneRec batch 2 was sensitive to the eager run. A repeat measured 63.235 ms
p50, 64.328 ms p95 and 31.56 requests/s, giving **4.69x** against the same
graph p50. Across the graph runs we recorded 240 full dispatches and zero
fallbacks. All 112 printed beams from the final trials matched in rank and
were valid. We did not retain every timed trial's predictions.

A separate Qwen3 smoke test returned 256 candidates for eight requests.
Without constraints all 256 missed the test catalog. With constraints all
256 mapped, but none hit the targets. This checks catalog enforcement only.

## Reproduction notes

We used one Ascend 950DT (TP1), CANN 9.3.0.P253, torch 2.10.0+cpu,
torch-npu 2.10.0.post7, Triton-Ascend 3.6.0.post2, vLLM 0.34.0
(`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`) and the vLLM-GR
[Ascend baseline](https://github.com/tgrhn/vllm-gr/commit/613f377bbb0ae909ddeca0ab010c80485038d4f2).
The [text evaluator](https://github.com/tgrhn/vllm-gr/commit/faacc80f8e6b9949e303455a4dc657cc43d031dc)
was checked separately. The full Ad run used a custom offline GRLLM driver.
The local Qwen3 checkpoint revision was not recorded.

For the controlled runs, prepare 4,096 triples as the Cartesian product of
16 choices at each step. Use OneRec token families `<s_a_i>`, `<s_b_i>`,
`<s_c_i>` for indices 0 through 15. For Qwen3 use token IDs 1000–1015,
1100–1115 and 1200–1215. Follow the [offline setup](throughput.md#ascend-batch-latency)
and run each model with its own catalog.

```bash
# OneRec. For Qwen3 replace the prompt option with --no-sid-boundaries.
for mode in eager graph; do
  for batch in 1 2 4; do
    python examples/offline_inference/beam_search/offline_beam_search.py \
      --model "$MODEL" --catalog "$CATALOG" \
      --prompt tests/resources/single_one_rec_prompt.txt \
      --constraint-backend npu --execution "$mode" --batch-size "$batch" \
      --beam-width 8 --input-len 128 --generated-steps 3 --warmup-runs 3 \
      --repeat 20 --max-model-len 1024 --gpu-memory-utilization 0.20 \
      --print-beams 8 --output-json "$mode-b$batch.json"
  done
done
```

Each call used isolated cache salts for cold prefill. Timers cover the
beam search API until output objects return. They exclude engine startup,
warmup, prompt preparation, scoring and printing.
