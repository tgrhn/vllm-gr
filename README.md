<!-- markdownlint-disable-file MD041 -->

<p align="center">
  <img src="docs/assets/vLLM-GR.png" alt="vLLM-GR" width="55%">
</p>

<h3 align="center">vLLM-GR brings generative recommendation models to vLLM.</h3>

<p align="center">
  <a href="https://slack.vllm.ai"><b>Developer Slack</b></a> |
  <a href="docs/assets/wechat.jpg"><b>WeChat</b></a>
</p>

## Ascend 950DT results

**[OneRec tensor parallelism and real-data benchmarks (TP1/2/4/8)](README-vllm-gr.md)**
— TP8 graph reached 168.11 requests/s. TP1 graph delivered the highest throughput per device.
The single-device results below are from an earlier run.

On one Ascend 950DT, **OneRec-1.7B processed 101.26 requests/s** on all
27,677 requests in the OpenOneRec-RecIF Ad test split. Recall@32 was
**7.56% by semantic ID** and **7.01% by product ID**. Both scores use the
same predictions. A second run reproduced every ranked candidate list.

[Real recommendations](#real-recommendations) |
[Graph replay](#graph-replay) |
[Profiling and optimizations](#profiling-and-optimizations) |
[Text recommendation beyond OneRec](#text-recommendation-beyond-onerec)

The implementation lives on [feat/ascend-gr-baseline](https://github.com/tgrhn/vllm-gr/tree/feat/ascend-gr-baseline).
Use that branch for the examples below. This README on `main` reports the findings.

### Real recommendations

We evaluated [OneRec-1.7B BF16](https://huggingface.co/OpenOneRec/OneRec-1.7B/tree/cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b)
on [OpenOneRec-RecIF](https://huggingface.co/datasets/OpenOneRec/OpenOneRec-RecIF/tree/8f7cf2ee0b949e955a87a708d02024687be232c8)
using `benchmark_data/ad/ad_test.parquet`. We used the OpenOneRec chat template
with thinking disabled and kept targets out of prompts. Prompts averaged
733 tokens before the semantic ID (SID) boundaries.

| Offline beam search | Result |
| --- | --- |
| Configuration | TP1, batch 8, beam 32, three code steps, forced SID boundaries, full vocabulary, max length 2,048 |
| Workload | 27,677 requests, 104,538 unique targets summed across requests, 885,664 candidates |
| Time after three warmup batches | 273.33 s across 3,460 batches, including the last partially padded batch |
| Batch latency | 78.99 ms p50, 85.20 ms p95 |
| Graph execution | 6,920 full graph dispatches, zero fallbacks |
| Repeatability | 101.43 requests/s in the earlier run, 78.87 ms p50, 85.06 ms p95, 27,677/27,677 identical ranking hashes |

These timings cover the offline beam search call. They exclude engine startup,
prompt preparation, scoring and HTTP serving. We did not measure an eager
baseline on the full Ad split.

| Identifier | Rank | Mean recall | Requests with a hit | Hit rate | NDCG |
| --- | ---: | ---: | ---: | ---: | ---: |
| SID | 1 | 0.5857% | 545 | 1.97% | — |
| SID | 10 | 3.5839% | 3,072 | 11.10% | 0.02562 |
| SID | 32 | 7.5555% | 6,034 | 21.80% | 0.03887 |
| Product ID (PID) | 1 | 0.5036% | 467 | 1.69% | — |
| PID | 10 | 3.2958% | 2,846 | 10.28% | — |
| PID | 32 | 7.0063% | 5,639 | 20.37% | — |

Recall averages the fraction of each request's unique targets retrieved.
Hit rate counts requests with at least one match. We converted targets to
sets before intersection in the reference scorer. The PID lookup used
1,519,078 entries from `most_popular_after_downsampling`. Of all candidates,
3,910 had no PID mapping. [OpenOneRec](https://github.com/Kuaishou-OneRec/OpenOneRec)
reports 7.07% Ad Recall@32. We could not verify which identifier convention
that score used, so we cannot claim parity.

### Graph replay

For a controlled speed comparison, we used a synthetic catalog of 4,096
valid codes, 128 input tokens, beam width 8 and three generation steps.
Each configuration used three warmups and 20 timed trials with isolated
cache salts. Latencies are per batch. Speedup is eager p50 divided by graph
p50. These results measure execution speed only.

| Model | Batch | Eager p50 (ms) | Graph p50 (ms) | Eager p95 (ms) | Graph p95 (ms) | Eager req/s | Graph req/s | p50 speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OneRec-1.7B | 1 | 56.150 | 12.207 | 56.775 | 12.339 | 17.787 | 81.823 | 4.60x |
| OneRec-1.7B | 2 | 78.303 | 13.487 | 78.818 | 13.655 | 25.523 | 148.084 | 5.81x |
| OneRec-1.7B | 4 | 63.403 | 16.807 | 63.879 | 16.880 | 63.147 | 238.073 | 3.77x |
| Qwen3-0.6B | 1 | 64.923 | 9.255 | 66.499 | 9.324 | 15.440 | 107.975 | 7.02x |
| Qwen3-0.6B | 2 | 68.901 | 10.192 | 69.743 | 10.282 | 29.001 | 195.821 | 6.76x |
| Qwen3-0.6B | 4 | 70.318 | 12.115 | 72.557 | 12.203 | 57.105 | 329.861 | 5.80x |

OneRec batch 2 varied across eager runs. A repeat gave 63.235 ms p50,
64.328 ms p95 and 31.56 requests/s, or **4.69x** against the same graph p50.
The graph runs recorded 240 full dispatches and zero fallbacks. All 112
beams printed from the final trials were valid and matched in rank.
Predictions from every timed iteration were not retained.

### Profiling and optimizations

Six warm Ad batches produced 8,482 kernels and 422.58 ms of summed device
time. Matmul accounted for **66.01%**, RoPE 8.71%, fused inference attention
3.92% and sort 3.85%. Three beam-selection kernels together accounted for
0.085%. These shares exclude host work and do not identify the critical path.
Matmul is the first candidate for further profiling.

| Experiment | Observation | Decision |
| --- | --- | --- |
| Full vs compact output, 64 paired batches | 78.065 vs 78.145 ms mean batch latency, identical IDs and scores | No measured latency gain |
| Later candidate width 32 vs 16, 2,048 requests | 101.41 vs 100.29 requests/s, same 6.4766% SID Recall@32, 16 rankings changed | Keep width 32 |
| CPU decoding vs catalog lookup, 885,664 candidates over eight rounds | 901.26 vs 101.74 ms, identical mappings, 4.89 s setup | Reuse the lookup across runs. The 8.86x gain applies only to host mapping |

### Text recommendation beyond OneRec

We [made OneRec boundaries optional](https://github.com/tgrhn/vllm-gr/commit/613f377bbb0ae909ddeca0ab010c80485038d4f2)
and [added a text evaluator](https://github.com/tgrhn/vllm-gr/commit/faacc80f8e6b9949e303455a4dc657cc43d031dc).
It accepts rendered prompts, held-out target IDs and a catalog that maps
fixed-length token codes to items. Each beam represents one item. Models
must already run on the backend. The scoring catalog and generation
constraints are configured separately.

- **OneRec integration.** The first 512 Ad requests returned 16,384
  candidates, 64 unmapped, 101.60 requests/s and 6.3130% SID Recall@32.
  The extended test suite passed 73/73 tests.
- **Qwen3 constraint check.** Without constraints, 0/256 candidates
  mapped to the test catalog. With constraints, 256/256 mapped but none
  hit a target across eight requests. Catalog validity alone does not
  establish recommendation quality.

We used CANN 9.3.0.P253, PyTorch 2.10.0+cpu, torch-npu 2.10.0.post7,
Triton-Ascend 3.6.0.post2 and vLLM 0.34.0 (`62d4bc3c`). The full Ad run
used a custom offline GRLLM driver. The Qwen3 checkpoint revision was not
recorded. Next steps are a paired eager run on real data and an HTTP
serving benchmark under concurrent load.

[Reproduction commands and pinned inputs](https://github.com/tgrhn/vllm-gr/blob/ff53ac02975b8bdb4b33cc097c3f6865082d383e/docs/benchmarking/ascend_950dt_results.md)
| [Text evaluator setup and input format](https://github.com/tgrhn/vllm-gr/blob/ff53ac02975b8bdb4b33cc097c3f6865082d383e/docs/benchmarking/text_recommendation.md)

## Latest News

- [2026/11] vLLM community officially released [vllm-project/vllm-gr](https://github.com/vllm-project/vllm-gr)
  in order to support generative recommendation model serving.

## About

[vLLM](https://github.com/vllm-project/vllm) was originally built to serve
large language models that generate text autoregressively. vLLM-GR extends
that foundation to recommendation, where a model uses a person's interaction
history to predict which items will interest them. vLLM-GR is an independent
extension of vLLM.

- **Recommendation inputs.** Views, clicks and other interactions describe a
  user's history. A prompt can ask the model to recommend the next item.
- **Model architectures.** The current implementation focuses on inference
  for autoregressive generative recommendation models.
- **Recommendation outputs.** Generation returns candidate item IDs, such as
  semantic IDs (SIDs), ordered by sequence likelihood. Ranking a supplied
  candidate set is planned.

![Recommendation model architecture for generating ranked item IDs, with a separate planned path for scoring supplied candidates.](docs/assets/framework-overview.svg)

### vLLM-GR is fast with

- **One submission for the entire beam search.** The frontend submits the
  request to EngineCore once. The engine drives prefill and every decode step,
  then returns the ranked candidates and their scores in one response.
- **BeamAttn and KV cache reuse.** All beams attend to the same cached prompt.
  The beam KV cache carries each selected parent's suffix into the next step.
  Across requests, vLLM's prefix cache skips prefill for matching prompt blocks.
- **Asynchronous scheduling.** While the device executes one step, the
  host can prepare and submit the next. This overlaps host preparation with
  device execution across prefill and decode.
- **On-device beam postprocessing.** Device kernels apply catalog constraints
  and select the highest-scoring valid continuations. The next decode step
  uses the selected tokens directly on the device, avoiding a host round trip
  for each beam decision.

### vLLM-GR is flexible and easy to use with

- Generate candidate SIDs with full-vocabulary or catalog-constrained Beam
  search. Set per-step candidate and beam widths and the result count.
- Reuse the same `gr` configuration for offline Python inference,
  OpenAI-compatible HTTP completions, and experimental gRPC serving.
- Roll out model weights and replace item catalogs independently. Weight updates
  pause and drain instances. Online catalog replacement requires asynchronous
  Beam execution on CUDA.
- Reuse vLLM's platform abstraction to support CUDA GPUs and Ascend NPUs with
  device-specific worker and ModelRunner optimizations, and extend support to
  other hardware backends.

### vLLM-GR supports the following models

- **Generative recommendation.** [OneRec-1.7B](https://huggingface.co/OpenOneRec/OneRec-1.7B)
  generates a ranked list of candidate SIDs for a user's history.

## Getting Started

- [Installation](docs/getting_started/installation/README.md) — Install vLLM-GR
  from source on NVIDIA GPUs or Ascend NPUs.
- [OneRec quickstart](docs/getting_started/quickstart.md) — Generate ranked
  recommendations with OneRec-1.7B offline or serve the model over HTTP.
- [Feature compatibility](docs/user_guide/feature_compatibility.md) — Check
  which beam search and serving features are supported on each platform.

## Contributing

We welcome and value any contributions and collaborations.
Please check out [Contributing to vLLM-GR](./CONTRIBUTING.md) for how to get involved.

## Join the Community

Ask questions and share feedback in `#sig-gr` on [vLLM Developer Slack](https://slack.vllm.ai),
or scan the [vLLM-GR WeChat group QR code](docs/assets/wechat.jpg) in WeChat.
If the QR code has expired, ask for a fresh one in `#sig-gr`.

## Security

See the [security policy](SECURITY.md) for reporting and deployment guidance.

## License

Apache License 2.0, as found in the [LICENSE](./LICENSE) file.
