"""Activation patching: clean residual -> corrupted run, recovery vs layer."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from src.interp.hooks import residual_patch_hook
from src.interp.metrics import bootstrap_ci, normalize_recovery
from src.interp.model_utils import get_blocks
from src.interp.prompts import build_binary_choice_prompt, logit_diff, prompt_last_index


@torch.no_grad()
def _last_token_residual(model, tokenizer, prompt: str, layer: int) -> torch.Tensor:
    blocks = get_blocks(model)
    device = next(model.parameters()).device
    captured: dict[str, torch.Tensor] = {}

    def hook(_m, _i, output):
        tensor = output if torch.is_tensor(output) else output[0]
        captured["h"] = tensor[0, -1, :].detach()

    handle = blocks[layer].register_forward_hook(hook)
    try:
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=512
        ).to(device)
        model(**inputs, use_cache=False)
    finally:
        handle.remove()
    return captured["h"]


@torch.no_grad()
def run_activation_patching(
    model,
    tokenizer,
    pairs: list[dict],
    *,
    layers: list[int],
    max_pairs: int | None = None,
) -> dict[str, Any]:
    """Patch clean last-token residual into corrupted prompt; measure recovery.

    For each pair, both clean and corrupt prompts list the same two tools.
    Metric: normalized logit difference recovery
      (LD_patched - LD_corrupt) / (LD_clean - LD_corrupt)
    where LD = logp(clean_tool) - logp(corrupt_tool) on that prompt.
    """
    blocks = get_blocks(model)
    rows = pairs[:max_pairs] if max_pairs else list(pairs)

    per_layer_recovery: dict[int, list[float]] = {L: [] for L in layers}
    pair_records = []

    for pair in tqdm(rows, desc="patching/pairs"):
        clean_meta = pair["clean_tool_meta"]
        corrupt_meta = pair["corrupt_tool_meta"]
        clean_prompt = build_binary_choice_prompt(
            pair["clean_query"], clean_meta, corrupt_meta
        )
        corrupt_prompt = build_binary_choice_prompt(
            pair["corrupt_query"], clean_meta, corrupt_meta
        )
        clean_tool = pair["clean_tool"]
        corrupt_tool = pair["corrupt_tool"]

        ld_clean = logit_diff(model, tokenizer, clean_prompt, clean_tool, corrupt_tool)
        ld_corrupt = logit_diff(
            model, tokenizer, corrupt_prompt, clean_tool, corrupt_tool
        )

        # Cache clean residuals at all layers in one forward
        device = next(model.parameters()).device
        captured: dict[int, torch.Tensor] = {}
        handles = []
        for L in layers:
            def make_hook(layer_idx: int):
                def hook(_m, _i, output):
                    tensor = output if torch.is_tensor(output) else output[0]
                    captured[layer_idx] = tensor[0, -1, :].detach()
                return hook
            handles.append(blocks[L].register_forward_hook(make_hook(L)))
        try:
            inputs = tokenizer(
                clean_prompt, return_tensors="pt", truncation=True, max_length=512
            ).to(device)
            model(**inputs, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        # Patch the last CORRUPT-prompt token (not seq[-1] after tool continuation).
        patch_pos = prompt_last_index(tokenizer, corrupt_prompt)
        layer_rec = {}
        for L in layers:
            with residual_patch_hook(
                blocks,
                layer=L,
                clean_activation=captured[L],
                positions=(patch_pos,),
            ):
                ld_patched = logit_diff(
                    model, tokenizer, corrupt_prompt, clean_tool, corrupt_tool
                )
            rec = normalize_recovery(ld_patched, ld_clean, ld_corrupt)
            layer_rec[str(L)] = {
                "ld_patched": ld_patched,
                "recovery": rec,
            }
            if rec == rec:  # not NaN
                per_layer_recovery[L].append(rec)

        pair_records.append(
            {
                "pair_id": pair.get("pair_id"),
                "clean_tool": clean_tool,
                "corrupt_tool": corrupt_tool,
                "ld_clean": ld_clean,
                "ld_corrupt": ld_corrupt,
                "layers": layer_rec,
            }
        )

    summary = {}
    for L in layers:
        vals = per_layer_recovery[L]
        summary[str(L)] = {
            "recovery": bootstrap_ci(vals) if vals else {
                "mean": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "n": 0,
            },
            "n_valid": len(vals),
        }

    return {
        "n_pairs": len(rows),
        "layers": summary,
        "pairs": pair_records,
    }
