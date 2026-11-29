"""Forward-hook context managers for residual ablation, patching, and steering."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class HookHandle:
    handles: list = field(default_factory=list)
    call_count: int = 0

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _as_tensor(output):
    return output if torch.is_tensor(output) else output[0]


def _repack(output, tensor):
    if torch.is_tensor(output):
        return tensor
    return (tensor, *output[1:])


def _pos_index(seq_len: int, p: int) -> int:
    return p if p >= 0 else seq_len + p


class residual_zero_ablate_hook(AbstractContextManager):
    """Zero the residual stream at ``positions`` for each layer (None = all)."""

    def __init__(
        self,
        blocks: Sequence[nn.Module],
        *,
        layers: Sequence[int],
        positions: Sequence[int] | None = (-1,),
    ) -> None:
        self.blocks = blocks
        self.layers = list(layers)
        self.positions = None if positions is None else list(positions)
        self._handle: HookHandle | None = None

    def __enter__(self) -> HookHandle:
        positions = self.positions
        handle = HookHandle()

        def make_hook():
            def hook(_module, _inp, output):
                handle.call_count += 1
                tensor = _as_tensor(output)
                out = tensor.clone()
                if positions is None:
                    out.zero_()
                else:
                    for p in positions:
                        idx = _pos_index(out.shape[1], p)
                        out[:, idx, :] = 0
                return _repack(output, out)
            return hook

        for layer in self.layers:
            handle.handles.append(self.blocks[layer].register_forward_hook(make_hook()))
        self._handle = handle
        return handle

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class residual_mean_ablate_hook(AbstractContextManager):
    """Replace residual at positions with a provided mean vector (per layer)."""

    def __init__(
        self,
        blocks: Sequence[nn.Module],
        *,
        layer_means: dict[int, torch.Tensor],
        positions: Sequence[int] | None = (-1,),
    ) -> None:
        self.blocks = blocks
        self.layer_means = {int(k): v for k, v in layer_means.items()}
        self.positions = None if positions is None else list(positions)
        self._handle: HookHandle | None = None

    def __enter__(self) -> HookHandle:
        positions = self.positions
        means = self.layer_means
        handle = HookHandle()

        def make_hook(layer: int):
            def hook(_module, _inp, output):
                handle.call_count += 1
                tensor = _as_tensor(output)
                out = tensor.clone()
                mean = means[layer].to(device=out.device, dtype=out.dtype)
                if positions is None:
                    out[:] = mean
                else:
                    for p in positions:
                        idx = _pos_index(out.shape[1], p)
                        out[:, idx, :] = mean
                return _repack(output, out)
            return hook

        for layer in means:
            handle.handles.append(
                self.blocks[layer].register_forward_hook(make_hook(layer))
            )
        self._handle = handle
        return handle

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class residual_ablate_hook(AbstractContextManager):
    """Project ``directions`` out of the residual (directional ablation)."""

    def __init__(
        self,
        blocks: Sequence[nn.Module],
        *,
        layers: Sequence[int],
        directions: Sequence[torch.Tensor],
        positions: Sequence[int] | None = (-1,),
    ) -> None:
        self.blocks = blocks
        self.layers = list(layers)
        dirs = []
        for d in directions:
            n = d.float().norm().clamp_min(1e-12)
            dirs.append((d.float() / n).detach())
        self.directions = dirs
        self.positions = None if positions is None else list(positions)
        self._handle: HookHandle | None = None

    def __enter__(self) -> HookHandle:
        directions = self.directions
        positions = self.positions
        handle = HookHandle()

        def make_hook():
            def hook(_module, _inp, output):
                handle.call_count += 1
                tensor = _as_tensor(output)
                out = tensor.clone() if positions is not None else tensor
                if positions is None:
                    h = out
                    for d in directions:
                        d_ = d.to(device=h.device, dtype=h.dtype)
                        proj = (h * d_).sum(dim=-1, keepdim=True) * d_
                        h = h - proj
                    out = h
                else:
                    for p in positions:
                        idx = _pos_index(out.shape[1], p)
                        h = out[:, idx, :]
                        for d in directions:
                            d_ = d.to(device=h.device, dtype=h.dtype)
                            proj = (h * d_).sum(dim=-1, keepdim=True) * d_
                            h = h - proj
                        out[:, idx, :] = h
                return _repack(output, out)
            return hook

        for layer in self.layers:
            handle.handles.append(self.blocks[layer].register_forward_hook(make_hook()))
        self._handle = handle
        return handle

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class residual_patch_hook(AbstractContextManager):
    """Overwrite residual at positions with a cached clean activation."""

    def __init__(
        self,
        blocks: Sequence[nn.Module],
        *,
        layer: int,
        clean_activation: torch.Tensor,
        positions: Sequence[int] | None = (-1,),
    ) -> None:
        self.blocks = blocks
        self.layer = int(layer)
        self.clean = clean_activation
        self.positions = None if positions is None else list(positions)
        self._handle: HookHandle | None = None

    def __enter__(self) -> HookHandle:
        clean = self.clean
        positions = self.positions
        handle = HookHandle()

        def hook(_module, _inp, output):
            handle.call_count += 1
            tensor = _as_tensor(output)
            out = tensor.clone()
            src = clean.to(device=out.device, dtype=out.dtype)
            if src.ndim == 1:
                src = src.unsqueeze(0)
            if positions is None:
                # Broadcast last-token clean act across all positions
                out[:] = src.unsqueeze(1) if out.ndim == 3 else src
            else:
                for p in positions:
                    idx = _pos_index(out.shape[1], p)
                    out[:, idx, :] = src
            return _repack(output, out)

        handle.handles.append(self.blocks[self.layer].register_forward_hook(hook))
        self._handle = handle
        return handle

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class residual_steer_hook(AbstractContextManager):
    """Add ``scale * direction`` into the residual.

    ``positions=None`` steers **every** token in the current forward (all prompt
    tokens on prefill; the single new token on each KV-cache decode step).
    """

    def __init__(
        self,
        blocks: Sequence[nn.Module],
        *,
        layer: int,
        direction: torch.Tensor,
        scale: float = 1.0,
        positions: Sequence[int] | None = None,
    ) -> None:
        self.blocks = blocks
        self.layer = int(layer)
        self.direction = direction
        self.scale = float(scale)
        self.positions = None if positions is None else list(positions)
        self._handle: HookHandle | None = None

    def __enter__(self) -> HookHandle:
        direction = self.direction
        scale = self.scale
        positions = self.positions
        handle = HookHandle()

        def hook(_module, _inp, output):
            handle.call_count += 1
            tensor = _as_tensor(output)
            add = (scale * direction).to(device=tensor.device, dtype=tensor.dtype)
            if positions is None:
                out = tensor + add
            else:
                out = tensor.clone()
                for p in positions:
                    idx = _pos_index(out.shape[1], p)
                    out[:, idx, :] = out[:, idx, :] + add
            return _repack(output, out)

        handle.handles.append(self.blocks[self.layer].register_forward_hook(hook))
        self._handle = handle
        return handle

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
