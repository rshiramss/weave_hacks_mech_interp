"""Model loading and residual-block helpers for causal interventions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.probes.extract_h import MODEL_ID, MAX_LENGTH


def get_blocks(model: nn.Module) -> Sequence[nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError(f"Cannot locate residual blocks on {type(model)}")


def load_model(
    model_id: str = MODEL_ID,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> tuple[Any, Any]:
    """Load causal LM + tokenizer. bf16, no quantization, CUDA."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=device,
        output_hidden_states=True,
    ).eval()
    return model, tokenizer


def tokenize_raw(
    tokenizer,
    texts: list[str] | str,
    *,
    max_length: int = MAX_LENGTH,
    device: str | torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Raw-text tokenization matching the probe extraction contract."""
    if isinstance(texts, str):
        texts = [texts]
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    if device is not None:
        inputs = {k: v.to(device) for k, v in inputs.items()}
    return inputs


@torch.no_grad()
def capture_residual(
    model,
    tokenizer,
    texts: list[str],
    *,
    layers: Sequence[int],
    max_length: int = MAX_LENGTH,
) -> dict[int, torch.Tensor]:
    """Capture last-token residual at each layer. Returns {layer: [N, D] float32 CPU}."""
    blocks = get_blocks(model)
    device = next(model.parameters()).device
    captured: dict[int, list[torch.Tensor]] = {int(L): [] for L in layers}
    handles = []

    def make_hook(layer_idx: int):
        def hook(_module, _inp, output):
            tensor = output if torch.is_tensor(output) else output[0]
            captured[layer_idx].append(tensor[:, -1, :].detach().float().cpu())
        return hook

    for L in layers:
        handles.append(blocks[L].register_forward_hook(make_hook(int(L))))

    try:
        for start in range(0, len(texts), 8):
            batch = texts[start:start + 8]
            inputs = tokenize_raw(tokenizer, batch, max_length=max_length, device=device)
            model(**inputs, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return {L: torch.cat(vs, dim=0) for L, vs in captured.items()}


def matched_random_vector(
    vector: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Random vector with the same L2 norm as ``vector``."""
    rnd = torch.randn(
        vector.shape, dtype=torch.float32, device="cpu", generator=generator
    )
    rnd = rnd / rnd.norm().clamp_min(1e-12)
    return (rnd * vector.detach().float().norm().cpu()).to(
        dtype=vector.dtype, device=vector.device
    )
