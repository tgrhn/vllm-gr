# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from types import SimpleNamespace

import pytest

from benchmarks.text_recommendation import evaluate, load_catalog, rank_metrics

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_duplicate_and_missing_items_keep_their_rank():
    metrics = rank_metrics([None, "a", "a", "b"], ["a", "a", "b"], 3)
    assert metrics["hit_rate@3"] == 1
    assert metrics["recall@3"] == 0.5
    assert metrics["ndcg@3"] == pytest.approx(0.3868528072)


@pytest.mark.parametrize("code", [[1], [-1, 2], [True, 2], [1, 2]])
def test_invalid_or_ambiguous_catalog(code):
    with pytest.raises(ValueError):
        load_catalog(
            [{"item_id": "item", "token_ids": [1, 2]}, {"item_id": "other", "token_ids": code}], 2
        )


@pytest.mark.parametrize("boundaries", [True, False])
def test_text_only_inputs_and_partial_batch(boundaries):
    seen = []

    class Engine:
        def get_tokenizer(self):
            def encode(texts, add_special_tokens):
                assert not add_special_tokens
                seen.extend(texts)
                return {"input_ids": [[1] for _ in texts]}

            return encode

        def beam_search(self, inputs, params, output_mode):
            assert output_mode == "compact"
            ids = (8, 1, 2, 9) if boundaries else (1, 2)
            return [SimpleNamespace(sequences=[SimpleNamespace(token_ids=ids)]) for _ in inputs]

    params = SimpleNamespace(
        beam_width=2,
        begin_token="start" if boundaries else None,
        end_token="end" if boundaries else None,
        max_tokens=4 if boundaries else 2,
    )
    rows = [{"prompt": "context", "targets": [t]} for t in ("a", "a", "b")]
    result = evaluate(Engine(), params, rows, {(1, 2): "a"}, batch_size=2, cutoffs=[1, 2])
    assert seen == ["context"] * 3
    assert result["requests"] == 3
    assert result["recall@2"] == pytest.approx(2 / 3)
    assert result["unmapped"] == 0


def test_empty_ground_truth_rejected():
    with pytest.raises(ValueError):
        rank_metrics(["item"], [], 1)

def test_native_beam_outputs_strip_prompt_and_keep_partial_batch():
    class Engine:
        def get_tokenizer(self):
            return lambda texts, add_special_tokens: {"input_ids": [[10, 11] for _ in texts]}

        def beam_search(self, inputs, params, use_tqdm):
            assert not use_tqdm
            return [
                SimpleNamespace(sequences=[SimpleNamespace(tokens=[10, 11, 1, 2])])
                for _ in inputs
            ]

    params = SimpleNamespace(beam_width=2, max_tokens=2)
    rows = [{"prompt": "context", "targets": ["a"]}] * 3
    result = evaluate(
        Engine(), params, rows, {(1, 2): "a"}, batch_size=2, cutoffs=[1, 2], native=True
    )
    assert result["requests"] == 3
    assert result["recall@2"] == 1
    assert result["unmapped"] == 0
