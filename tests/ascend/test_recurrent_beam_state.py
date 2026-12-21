# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest
import torch

from vllm_gr.platforms.npu.recurrent_state import RecurrentBeamState


@pytest.mark.cpu_test
@pytest.mark.l1
def test_recurrent_state_fork_preserves_request_ownership():
    conv = torch.arange(30, dtype=torch.float32).reshape(5, 2, 3)
    ssm = torch.arange(40, dtype=torch.float32).reshape(5, 2, 2, 2)
    roots = {"gdn": (conv, ssm)}
    state = RecurrentBeamState(roots, batch_size=2, max_width=4)
    state.seed(roots, {"gdn": torch.tensor([3, 1])})
    state.fork(torch.zeros((2, 4), dtype=torch.long))
    for source, bank in zip(roots["gdn"], state.caches["gdn"], strict=True):
        torch.testing.assert_close(bank[1:5], source[3].expand_as(bank[1:5]))
        torch.testing.assert_close(bank[5:9], source[1].expand_as(bank[5:9]))
        bank[1:9].add_(torch.arange(8).reshape(8, *([1] * (bank.ndim - 1))))
    before = tuple(bank.clone() for bank in state.caches["gdn"])
    state.fork(torch.tensor([[3, 0, 3], [2, 2, 1]]))
    for original, bank in zip(before, state.caches["gdn"], strict=True):
        torch.testing.assert_close(bank[1:7], original[[4, 1, 4, 7, 7, 6]])
        assert bank[0].count_nonzero() == 0
    assert state.state_indices.tolist() == [1, 2, 3, 4, 5, 6]
    state.seed(roots, {"gdn": torch.tensor([2, 4])})
    state.fork(torch.zeros((2, 2), dtype=torch.long))
    torch.testing.assert_close(state.caches["gdn"][0][1:5], conv[[2, 2, 4, 4]])


@pytest.mark.npu_test
@pytest.mark.l2
def test_native_gdn_branch_state_and_graph():
    import torch_npu  # noqa: F401

    ops = pytest.importorskip("fla_npu.ops.ascendc")
    causal_conv1d_update = ops.causal_conv1d_update
    recurrent_gated_delta_rule = ops.recurrent_gated_delta_rule

    device = torch.device("npu:0")
    torch.manual_seed(17)
    # Qwen3.5-0.8B TP1 shapes. Slot 0 is reserved by the native kernels.
    conv = torch.randn(5, 3, 6144, device=device, dtype=torch.bfloat16)
    ssm = torch.randn(5, 16, 128, 128, device=device, dtype=torch.float32) * 0.01
    roots = {"gdn": (conv, ssm)}
    state = RecurrentBeamState(roots, batch_size=2, max_width=3)
    state.seed(roots, {"gdn": torch.tensor([3, 1], device=device)})
    state.fork(torch.zeros((2, 3), dtype=torch.long, device=device))
    weight = torch.randn(4, 6144, device=device, dtype=torch.bfloat16) * 0.05
    x = torch.randn(6, 6144, device=device, dtype=torch.bfloat16) * 0.1
    beta = torch.full((6, 16), 0.5, device=device, dtype=torch.bfloat16)
    g = torch.full((6, 16), -0.1, device=device, dtype=torch.float32)
    starts = torch.arange(7, device=device, dtype=torch.int32)
    lengths = torch.ones(7, device=device, dtype=torch.int32)
    lengths[0] = 0

    def run(cache, data, indices, query_starts, seq_lengths, gate, betas):
        mixed = causal_conv1d_update(
            data,
            cache[0],
            weight,
            activation="silu",
            conv_state_indices=indices,
            query_start_loc=query_starts,
            max_query_len=1,
            null_block_id=0,
            out=torch.empty_like(data),
        )
        q, k, v = (part.reshape(-1, 16, 128).contiguous() for part in mixed.chunk(3, dim=-1))
        return recurrent_gated_delta_rule(
            q,
            k,
            v,
            cache[1],
            beta=betas,
            g=gate,
            scale=128**-0.5,
            actual_seq_lengths=seq_lengths,
            ssm_state_indices=indices,
        )

    def independent(cache, data):
        result = []
        for i in range(6):
            result.append(
                run(
                    cache,
                    data[i : i + 1],
                    state.state_indices[i : i + 1],
                    starts[:2],
                    lengths[:2],
                    g[i : i + 1],
                    beta[i : i + 1],
                )
            )
        return torch.cat(result)

    bank = state.caches["gdn"]
    reference = tuple(t.clone() for t in bank)
    expected = independent(reference, x)
    actual = run(bank, x, state.state_indices, starts, lengths, g, beta)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual_state, expected_state in zip(bank, reference, strict=True):
        torch.testing.assert_close(actual_state, expected_state, rtol=0, atol=0)

    reference = tuple(t.clone() for t in bank)
    parents = torch.tensor([[2, 0, 2], [1, 1, 0]], device=device)
    state.fork(parents)
    for cache, original in zip(bank, reference, strict=True):
        expected_rows = original.index_select(0, torch.tensor([3, 1, 3, 5, 5, 4], device=device))
        torch.testing.assert_close(cache[1:], expected_rows, rtol=0, atol=0)

    # Capture a fixed-width state reorder followed by native decode kernels.
    baseline = tuple(t.clone() for t in bank)
    static_parents = parents.clone()
    state.fork(static_parents)
    run(bank, x, state.state_indices, starts, lengths, g, beta)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        state.fork(static_parents)
        output = run(bank, x, state.state_indices, starts, lengths, g, beta)
    for cache, original in zip(bank, baseline, strict=True):
        cache.copy_(original)
    static_parents.copy_(torch.tensor([[1, 2, 0], [2, 0, 2]], device=device))
    state.fork(static_parents)
    expected = run(bank, x, state.state_indices, starts, lengths, g, beta).clone()
    expected_states = tuple(t.clone() for t in bank)
    for cache, original in zip(bank, baseline, strict=True):
        cache.copy_(original)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    for cache, expected_state in zip(bank, expected_states, strict=True):
        torch.testing.assert_close(cache, expected_state, rtol=0, atol=0)
