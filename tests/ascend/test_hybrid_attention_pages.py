# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest
import torch

from vllm_gr.platforms.npu.hybrid_attention_pages import HybridAttentionPages


@pytest.mark.cpu_test
@pytest.mark.l1
def test_hybrid_attention_prefix_sharing_and_parent_reorder():
    # Logical blocks contain two physical pages. Simulate padded native storage.
    storage = torch.arange(100 * 8).reshape(100, 8)
    key = storage[:, :4]
    value = key.clone()
    caches = {"attention": (key, value)}
    pages = HybridAttentionPages(caches, (10, 8), 3, 7, 8, 4)
    assert pages.tables((10, 8)) == ((1, 3), (2,))
    tables, slots = pages.metadata((0, 0), (10, 8))
    assert tables == [[1, 3], [2, 0]]
    assert slots == list(range(8, 16)) + [24, 25] + list(range(16, 24))
    prefix = key[:6].clone()
    baseline = {name: tuple(t.clone() for t in planes) for name, planes in pages.caches.items()}
    pages.fork(torch.zeros((2, 3), dtype=torch.long))
    assert pages.tables((17, 17, 17, 15, 15, 15)) == (
        (1, 3, 4),
        (1, 5, 6),
        (1, 7, 8),
        (2, 9),
        (2, 11),
        (2, 13),
    )
    for original, plane in zip(baseline["attention"], pages.caches["attention"], strict=True):
        torch.testing.assert_close(plane[3:15], original[[3, 4] * 3 + [5, 6] * 3])
        plane[3:15].add_(torch.arange(12).reshape(12, 1, 1))
    tables, slots = pages.metadata((16, 16, 16, 14, 14, 14), (17, 17, 17, 15, 15, 15))
    assert tables == [[1, 3, 4], [1, 5, 6], [1, 7, 8], [2, 9, 0], [2, 11, 0], [2, 13, 0]]
    assert slots == [32, 48, 64, 78, 94, 110]
    before = tuple(t.clone() for t in pages.caches["attention"])
    pages.fork(torch.tensor([[2, 0], [1, 1]], dtype=torch.int32))
    for original, plane in zip(before, pages.caches["attention"], strict=True):
        torch.testing.assert_close(plane[3:11], original[[7, 8, 3, 4, 11, 12, 11, 12]])
    torch.testing.assert_close(key[:6], prefix)
    with pytest.raises(ValueError, match="capacity"):
        pages.tables((18, 17, 15, 15))


@pytest.mark.cpu_test
@pytest.mark.l1
def test_hybrid_attention_rejects_inadequate_physical_storage():
    with pytest.raises(ValueError, match="Insufficient physical pages"):
        HybridAttentionPages({"attention": (torch.zeros(2, 3),)}, (10,), 4, 8, 8, 4)


@pytest.mark.npu_test
@pytest.mark.l2
def test_hybrid_attention_page_graph_replay():
    import torch_npu  # noqa: F401

    device = torch.device("npu:0")
    # Same padded leading stride as the native full-attention cache layout.
    storage = torch.arange(100 * 8, device=device, dtype=torch.float32).reshape(100, 8)
    key = storage[:, :4]
    pages = HybridAttentionPages({"attention": (key,)}, (10, 8), 3, 7, 8, 4)
    pages.fork(torch.zeros((2, 3), dtype=torch.long, device=device))
    parents = torch.tensor([[2, 0, 2], [1, 1, 0]], device=device)
    key[6:30].add_(torch.arange(24, device=device).reshape(-1, 1))
    initial = storage.clone()
    pages.fork(parents)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        pages.fork(parents)
    storage.copy_(initial)
    parents.copy_(torch.tensor([[1, 2, 0], [2, 0, 2]], device=device))
    pages.fork(parents)
    expected = storage.clone()
    storage.copy_(initial)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(storage, expected, rtol=0, atol=0)
    torch.testing.assert_close(storage[:6], initial[:6], rtol=0, atol=0)
