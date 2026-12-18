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
