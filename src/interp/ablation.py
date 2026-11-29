"""Zero / mean / directional ablation of residual stream vs tool choice."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from src.interp.hooks import (
    residual_ablate_hook,
    residual_mean_ablate_hook,
    residual_zero_ablate_hook,
)
from src.interp.metrics import bootstrap_ci
from src.interp.model_utils import capture_residual, get_blocks, matched_random_vector
from src.interp.prompts import (
    build_tool_choice_prompt,
    choose_tool_by_logprob,
    prompt_last_index,
    registry_tool_entry,
)


def candidates_for_row(registry: dict, row: dict, k: int = 5) -> list[dict]:
    """Gold tool + distractors. Prefer row['candidate_tools'] when present (hard set)."""
    if row.get("candidate_tools"):
        ids = list(row["candidate_tools"])[:k]
        if row["tool_id"] not in ids:
            ids = [row["tool_id"]] + [t for t in ids if t != row["tool_id"]]
            ids = ids[:k]
        return [registry_tool_entry(registry, tid) for tid in ids]

    agent = row["agent_id"]
    gold = row["tool_id"]
    same = sorted(
        [t for t in registry["tools"] if t["agent_id"] == agent],
        key=lambda t: t["tool_id"],
    )
    picked = [registry_tool_entry(registry, gold)]
    for t in same:
        if t["tool_id"] == gold:
            continue
        picked.append(registry_tool_entry(registry, t["tool_id"]))
        if len(picked) >= k:
            break
    return picked


@torch.no_grad()
def run_ablation(
    model,
    tokenizer,
    registry: dict,
    holdout: list[dict],
    *,
    layers: list[int],
    seed: int = 1337,
    max_examples: int | None = None,
) -> dict[str, Any]:
    """Ablate residual at each layer; measure accuracy change and flip rate.

    Conditions per layer: zero, mean, between-class direction, random-direction control.
    """
    blocks = get_blocks(model)
    rows = holdout[:max_examples] if max_examples else list(holdout)

    prompts = []
    golds = []
    valid_sets = []
    for row in rows:
        cands = candidates_for_row(registry, row)
        prompts.append(build_tool_choice_prompt(row["query_text"], cands))
        golds.append(row["tool_id"])
        valid_sets.append({c["tool_id"] for c in cands})

    baseline_preds = []
    for p, valid in tqdm(list(zip(prompts, valid_sets)), desc="ablation/baseline"):
        pred, _ = choose_tool_by_logprob(model, tokenizer, p, sorted(valid))
        baseline_preds.append(pred)
    baseline_acc = float(np.mean([int(p == g) for p, g in zip(baseline_preds, golds)]))

    layer_acts = capture_residual(model, tokenizer, prompts, layers=layers)
    layer_means = {L: acts.mean(dim=0) for L, acts in layer_acts.items()}

    directions: dict[Any, torch.Tensor] = {}
    rng = torch.Generator().manual_seed(seed)
    for L, acts in layer_acts.items():
        by_tool: dict[str, list[torch.Tensor]] = {}
        for i, row in enumerate(rows):
            by_tool.setdefault(row["tool_id"], []).append(acts[i])
        means = torch.stack([torch.stack(v).mean(0) for v in by_tool.values()])
        centered = means - means.mean(0)
        try:
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            direction = vh[0]
        except Exception:
            direction = centered[0]
        directions[L] = direction
        directions[("rand", L)] = matched_random_vector(direction, generator=rng)

    def eval_condition(ctx_factory_for_prompt) -> dict[str, Any]:
        preds = []
        for p, valid in zip(prompts, valid_sets):
            with ctx_factory_for_prompt(p):
                pred, _ = choose_tool_by_logprob(model, tokenizer, p, sorted(valid))
            preds.append(pred)
        correct = [float(pr == g) for pr, g in zip(preds, golds)]
        flips = [float(pr != bp) for pr, bp in zip(preds, baseline_preds)]
        flip_from_correct = [
            float(bp == g and pr != g)
            for pr, bp, g in zip(preds, baseline_preds, golds)
        ]
        acc = float(np.mean(correct))
        return {
            "accuracy": acc,
            "accuracy_ci": bootstrap_ci(correct),
            "flip_rate": float(np.mean(flips)),
            "flip_rate_ci": bootstrap_ci(flips),
            "flip_from_correct": float(np.mean(flip_from_correct)),
            "delta_acc": acc - baseline_acc,
        }

    results: dict[str, Any] = {
        "baseline_accuracy": baseline_acc,
        "baseline_accuracy_ci": bootstrap_ci(
            [float(p == g) for p, g in zip(baseline_preds, golds)]
        ),
        "n": len(rows),
        "layers": {},
    }

    for L in tqdm(layers, desc="ablation/layers"):
        results["layers"][str(L)] = {
            "zero": eval_condition(
                lambda prompt, L=L: residual_zero_ablate_hook(
                    blocks,
                    layers=[L],
                    positions=(prompt_last_index(tokenizer, prompt),),
                )
            ),
            "mean": eval_condition(
                lambda prompt, L=L: residual_mean_ablate_hook(
                    blocks,
                    layer_means={L: layer_means[L]},
                    positions=(prompt_last_index(tokenizer, prompt),),
                )
            ),
            "direction": eval_condition(
                lambda prompt, L=L: residual_ablate_hook(
                    blocks,
                    layers=[L],
                    directions=[directions[L]],
                    positions=(prompt_last_index(tokenizer, prompt),),
                )
            ),
            "random_control": eval_condition(
                lambda prompt, L=L: residual_ablate_hook(
                    blocks,
                    layers=[L],
                    directions=[directions[("rand", L)]],
                    positions=(prompt_last_index(tokenizer, prompt),),
                )
            ),
        }

    return results
