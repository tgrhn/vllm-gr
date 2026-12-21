# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Experimental full-attention page ownership for hybrid beam batches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch


class HybridAttentionPages:
    """Share complete prompt blocks and copy only mutable suffix blocks.

    Block zero is reserved. Each request owns its immutable prefix; all
    physical beam rows own a disjoint, fixed-size suffix reservation. The
    partial prompt block belongs to the suffix and is copied with its parent.
    Logical blocks may span several physical attention kernel pages.
    """

    def __init__(
        self,
        caches: Mapping[str, Sequence[torch.Tensor]],
        prompt_lengths: Sequence[int],
        max_width: int,
        max_decode_tokens: int,
        block_size: int,
        kernel_block_size: int,
    ) -> None:
        if (
            not caches
            or not prompt_lengths
            or min(prompt_lengths) < 1
            or min(max_width, max_decode_tokens, block_size, kernel_block_size) < 1
            or block_size % kernel_block_size
        ):
            raise ValueError("Invalid hybrid attention page geometry")
        self.prompt_lengths = tuple(prompt_lengths)
        self.batch_size = len(prompt_lengths)
        self.max_width = max_width
        self.block_size = block_size
        self.max_decode_tokens = max_decode_tokens
        self.width = 1
        self.kernel_pages = block_size // kernel_block_size
        self.prefixes = []
        next_block = 1
        for length in prompt_lengths:
            count = length // block_size
            self.prefixes.append(tuple(range(next_block, next_block + count)))
            next_block += count
        self.suffix_base = next_block
        self.suffix_blocks = max(
            (length % block_size + max_decode_tokens + block_size - 1) // block_size
            for length in prompt_lengths
        )
        max_rows = self.batch_size * max_width
        self.required_blocks = self.suffix_base + max_rows * self.suffix_blocks
        physical_pages = self.required_blocks * self.kernel_pages
        if any(plane.shape[0] < physical_pages for planes in caches.values() for plane in planes):
            raise ValueError("Insufficient physical pages for hybrid beam reservation")
        self.caches = {
            name: tuple(
                plane[:physical_pages].unflatten(0, (self.required_blocks, self.kernel_pages))
                for plane in planes
            )
            for name, planes in caches.items()
        }
        self.scratch = {
            name: tuple(
                plane.new_empty((max_rows * self.suffix_blocks, *plane.shape[1:]))
                for plane in planes
            )
            for name, planes in self.caches.items()
        }
        device = next(iter(self.caches.values()))[0].device
        self._requests = torch.arange(self.batch_size, device=device)[:, None]
        self._offsets = torch.arange(self.suffix_blocks, device=device)
        self._destinations = torch.arange(self.suffix_base, self.required_blocks, device=device)

    def tables(self, lengths: Sequence[int]) -> tuple[tuple[int, ...], ...]:
        """Construct logical block tables in current request-major row order."""
        if len(lengths) != self.batch_size * self.width:
            raise ValueError("Invalid hybrid attention row count")
        result = []
        for row, length in enumerate(lengths):
            request = row // self.width
            prompt_length = self.prompt_lengths[request]
            if not prompt_length <= length <= prompt_length + self.max_decode_tokens:
                raise ValueError("Sequence exceeds reserved hybrid attention capacity")
            count = (length + self.block_size - 1) // self.block_size
            prefix = self.prefixes[request]
            first = self.suffix_base + row * self.suffix_blocks
            result.append(prefix + tuple(range(first, first + count - len(prefix))))
        return tuple(result)

    def metadata(
        self, starts: Sequence[int], lengths: Sequence[int]
    ) -> tuple[list[list[int]], list[int]]:
        """Build padded logical tables and physical token slots for this stage."""
        tables = self.tables(lengths)
        if len(starts) != len(tables) or any(
            not 0 <= start < length for start, length in zip(starts, lengths, strict=True)
        ):
            raise ValueError("Invalid hybrid attention query range")
        width = max(map(len, tables))
        slots = [
            table[position // self.block_size] * self.block_size + position % self.block_size
            for table, start, length in zip(tables, starts, lengths, strict=True)
            for position in range(start, length)
        ]
        return [list(table) + [0] * (width - len(table)) for table in tables], slots

    @torch.inference_mode()
    def fork(self, parents: torch.Tensor) -> None:
        """Snapshot mutable parent pages before writing overlapping destinations."""
        if (
            parents.ndim != 2
            or parents.shape[0] != self.batch_size
            or not 1 <= parents.shape[1] <= self.max_width
            or parents.dtype not in (torch.int32, torch.int64)
            or parents.device != self._requests.device
        ):
            raise ValueError("Invalid hybrid attention parent geometry")
        width = parents.shape[1]
        rows = self.batch_size * width
        source_rows = (self._requests * self.width + parents.to(torch.long)).reshape(-1)
        sources = (
            self.suffix_base + source_rows[:, None] * self.suffix_blocks + self._offsets
        ).flatten()
        count = rows * self.suffix_blocks
        for name, planes in self.caches.items():
            for plane, scratch in zip(planes, self.scratch[name], strict=True):
                selected = scratch[:count]
                torch.index_select(plane, 0, sources, out=selected)
                plane.index_copy_(0, self._destinations[:count], selected)
        self.width = width
