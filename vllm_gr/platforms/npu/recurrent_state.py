# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Stage-owned recurrent state storage for hybrid beam execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch


class RecurrentBeamState:
    """Hold convolution and recurrent state in stable, request-major slots.

    Physical slot zero is reserved for native attention padding. The first
    batch_size * width remaining slots contain the current logical beams.
    Each stage gathers into scratch before overwriting any parent slot.
    """

    def __init__(
        self,
        root_states: Mapping[str, Sequence[torch.Tensor]],
        batch_size: int,
        max_width: int,
    ) -> None:
        if not root_states or batch_size < 1 or max_width < 1:
            raise ValueError("Recurrent beam storage requires nonempty geometry")
        self.batch_size = batch_size
        self.max_width = max_width
        self.width = 1
        self.caches = {
            name: tuple(
                tensor.new_zeros((batch_size * max_width + 1, *tensor.shape[1:]))
                for tensor in states
            )
            for name, states in root_states.items()
        }
        self.scratch = {
            name: tuple(torch.empty_like(tensor[1:]) for tensor in states)
            for name, states in self.caches.items()
        }
        device = next(iter(self.caches.values()))[0].device
        self._request_rows = torch.arange(batch_size, device=device, dtype=torch.long)[:, None]
        self._slots = torch.arange(1, batch_size * max_width + 1, device=device, dtype=torch.int32)

    @property
    def state_indices(self) -> torch.Tensor:
        return self._slots[: self.batch_size * self.width]

    @torch.inference_mode()
    def seed(
        self,
        root_states: Mapping[str, Sequence[torch.Tensor]],
        root_indices: Mapping[str, torch.Tensor],
    ) -> None:
        """Read each request's final native Prefill state exactly once."""
        if root_states.keys() != self.caches.keys() or root_indices.keys() != self.caches.keys():
            raise ValueError("Recurrent state layers changed")
        for name, states in root_states.items():
            indices = root_indices[name]
            if indices.shape != (self.batch_size,):
                raise ValueError("Expected one native state slot per request")
            for state, bank in zip(states, self.caches[name], strict=True):
                roots = state.index_select(0, indices.to(torch.long))
                bank[1 : self.batch_size + 1].copy_(roots)
        self.width = 1

    @torch.inference_mode()
    def fork(self, parents: torch.Tensor) -> None:
        """Apply request-local parent indices from the beam decision.

        Parent values must be in the active width, as guaranteed by the beam
        selector. Only shape and dtype are checked here to avoid NPU sync.
        Copying through scratch supports duplicates and overlapping slots.
        """
        if (
            parents.ndim != 2
            or parents.shape[0] != self.batch_size
            or not 1 <= parents.shape[1] <= self.max_width
            or parents.dtype not in (torch.int32, torch.int64)
            or parents.device != self._slots.device
        ):
            raise ValueError("Invalid recurrent beam parent geometry")
        width = parents.shape[1]
        rows = self.batch_size * width
        sources = (self._request_rows * self.width + parents.to(torch.long) + 1).reshape(-1)
        for name, states in self.caches.items():
            for bank, scratch in zip(states, self.scratch[name], strict=True):
                selected = scratch[:rows]
                torch.index_select(bank, 0, sources, out=selected)
                bank[1 : rows + 1].copy_(selected)
        self.width = width
