"""Activation steering with probe-weight and difference-of-means directions."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from src.interp.hooks import residual_steer_hook
from src.interp.metrics import bootstrap_ci
from src.interp.model_utils import capture_residual, get_blocks, matched_random_vector
from src.interp.prompts import (
    build_tool_choice_prompt,
    choose_tool_by_logprob,
    greedy_tool_choice,
    prompt_last_index,
    registry_tool_entry,
)
from src.interp.ablation import candidates_for_row


def _fit_binary_probe(
    acts: torch.Tensor,
    labels: list[int],
) -> np.ndarray:
    """Return weight direction for class-1 vs class-0 (float32 [D])."""
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(acts.numpy(), labels)
    # Binary: coef_ shape [1, D]; multiclass one-vs-rest uses [n, D]
    if clf.coef_.shape[0] == 1:
        return clf.coef_[0].astype(np.float32)
    # If somehow multiclass, take first class direction
    return clf.coef_[0].astype(np.float32)


@torch.no_grad()
def run_steering(
    model,
    tokenizer,
    registry: dict,
    holdout: list[dict],
    train_rows: list[dict],
    *,
    layer: int,
    scales: list[float] | None = None,
    seed: int = 1337,
    max_examples: int | None = None,
    max_train_for_vector: int = 400,
) -> dict[str, Any]:
    """Steer toward a target tool; measure flip rate + coherence.

    Vectors at ``layer``:
      (a) binary LogReg probe weight: target_tool vs other same-agent tools
      (b) difference of means: mean(h|target) - mean(h|other)
      (c) random control matched to (b)'s norm
    """
    if scales is None:
        scales = [0.0, 2.0, 4.0, 8.0, 16.0]

    blocks = get_blocks(model)
    rows = holdout[:max_examples] if max_examples else list(holdout)
    rng = np.random.default_rng(seed)

    # Pick a frequent target tool from holdout for a clear steering goal
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["tool_id"]] = counts.get(r["tool_id"], 0) + 1
    # Prefer a tool that appears, else first holdout tool
    target_tool = max(counts, key=counts.get) if counts else rows[0]["tool_id"]
    target_agent = next(
        t["agent_id"] for t in registry["tools"] if t["tool_id"] == target_tool
    )

    # Build training activations on same-agent rows for vector construction
    same_agent_train = [
        r for r in train_rows if r["agent_id"] == target_agent
    ][:max_train_for_vector]
    if len(same_agent_train) < 20:
        same_agent_train = [r for r in train_rows][:max_train_for_vector]

    train_prompts = []
    for r in same_agent_train:
        cands = candidates_for_row(registry, r)
        train_prompts.append(build_tool_choice_prompt(r["query_text"], cands))

    acts = capture_residual(model, tokenizer, train_prompts, layers=[layer])[layer]
    labels = [1 if r["tool_id"] == target_tool else 0 for r in same_agent_train]
    if sum(labels) == 0 or sum(labels) == len(labels):
        tools_sa = [t["tool_id"] for t in registry["tools"] if t["agent_id"] == target_agent]
        target_tool = tools_sa[0]
        labels = [1 if r["tool_id"] == target_tool else 0 for r in same_agent_train]

    pos = acts[np.array(labels) == 1]
    neg = acts[np.array(labels) == 0]
    if len(pos) == 0 or len(neg) == 0:
        # Fallback: random split of activations
        idx = rng.permutation(len(acts))
        half = max(1, len(acts) // 2)
        pos, neg = acts[idx[:half]], acts[idx[half:]]
        labels = [1] * half + [0] * (len(acts) - half)
        # reorder acts to match labels
        acts = torch.cat([pos, neg], dim=0)

    probe_dir = torch.tensor(_fit_binary_probe(acts, labels), dtype=torch.float32)
    diff_dir = (pos.mean(0) - neg.mean(0)).float()
    # Normalize both to unit norm then scale by experiment scale
    probe_dir = probe_dir / probe_dir.norm().clamp_min(1e-12)
    diff_dir = diff_dir / diff_dir.norm().clamp_min(1e-12)
    gen = torch.Generator().manual_seed(seed)
    rand_dir = matched_random_vector(diff_dir, generator=gen)
    rand_dir = rand_dir / rand_dir.norm().clamp_min(1e-12)

    # Eval rows: those whose gold is NOT the target (so flip toward target is meaningful)
    eval_rows = [r for r in rows if r["tool_id"] != target_tool]
    if not eval_rows:
        eval_rows = rows

    vectors = {
        "probe_weight": probe_dir,
        "diff_means": diff_dir,
        "random_control": rand_dir,
    }

    results: dict[str, Any] = {
        "layer": layer,
        "target_tool": target_tool,
        "target_agent": target_agent,
        "n_eval": len(eval_rows),
        "scales": scales,
        "vectors": {},
    }

    for vname, direction in vectors.items():
        scale_rows = []
        for scale in tqdm(scales, desc=f"steering/{vname}"):
            flips = []
            coherent = []
            toward_target = []
            for row in eval_rows:
                cands = candidates_for_row(registry, row)
                # Ensure target is in the candidate list for a fair flip chance
                if target_tool not in {c["tool_id"] for c in cands}:
                    cands = cands[:-1] + [registry_tool_entry(registry, target_tool)]
                prompt = build_tool_choice_prompt(row["query_text"], cands)
                valid = {c["tool_id"] for c in cands}
                base_pred, _ = choose_tool_by_logprob(
                    model, tokenizer, prompt, sorted(valid)
                )
                if scale == 0.0:
                    steered_pred = base_pred
                    gen_pred, _ = greedy_tool_choice(
                        model, tokenizer, prompt, valid=valid, max_new_tokens=16
                    )
                    coherent.append(float(gen_pred is not None and gen_pred in valid))
                else:
                    pos = prompt_last_index(tokenizer, prompt)
                    with residual_steer_hook(
                        blocks,
                        layer=layer,
                        direction=direction,
                        scale=scale,
                        positions=(pos,),
                    ):
                        steered_pred, _ = choose_tool_by_logprob(
                            model, tokenizer, prompt, sorted(valid)
                        )
                    coherent.append(
                        float(steered_pred is not None and steered_pred in valid)
                    )
                flips.append(float(steered_pred != base_pred))
                toward_target.append(
                    float(steered_pred == target_tool and base_pred != target_tool)
                )
            scale_rows.append(
                {
                    "scale": scale,
                    "flip_rate": float(np.mean(flips)),
                    "flip_rate_ci": bootstrap_ci(flips),
                    "toward_target_rate": float(np.mean(toward_target)),
                    "toward_target_ci": bootstrap_ci(toward_target),
                    "coherent_rate": float(np.mean(coherent)),
                    "coherent_ci": bootstrap_ci(coherent),
                }
            )
        results["vectors"][vname] = scale_rows

    return results
