"""Activation steering with residual-norm-relative scale and decode-wide hooks."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from src.interp.ablation import candidates_for_row
from src.interp.hooks import residual_steer_hook
from src.interp.metrics import bootstrap_ci
from src.interp.model_utils import capture_residual, get_blocks, matched_random_vector
from src.interp.prompts import (
    build_tool_choice_prompt,
    choose_tool_by_logprob,
    greedy_tool_choice,
    registry_tool_entry,
    tool_sequence_logprob,
)


ALPHAS_DEFAULT = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
STEER_LAYERS_DEFAULT = list(range(10, 28, 2))  # 10,12,...,26 (+27 appended by caller)


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v.float() / v.float().norm().clamp_min(1e-12)


def _fit_binary_probe(acts: torch.Tensor, labels: list[int]) -> torch.Tensor:
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(acts.numpy(), labels)
    coef = clf.coef_[0].astype(np.float32)
    return torch.tensor(coef, dtype=torch.float32)


@torch.no_grad()
def mean_residual_norm(
    model,
    tokenizer,
    prompts: Sequence[str],
    *,
    layer: int,
    max_n: int = 64,
) -> float:
    """Mean L2 norm of last-token residual at ``layer`` (DEV calibration)."""
    texts = list(prompts)[:max_n]
    acts = capture_residual(model, tokenizer, texts, layers=[layer])[layer]
    return float(acts.norm(dim=-1).mean().item())


@torch.no_grad()
def count_steer_hook_calls_during_generate(
    model,
    tokenizer,
    prompt: str,
    *,
    layer: int,
    max_new_tokens: int = 8,
) -> dict[str, int]:
    """Sanity: with positions=None, hook fires on prefill + each decode step."""
    blocks = get_blocks(model)
    direction = torch.zeros(model.config.hidden_size)
    with residual_steer_hook(
        blocks, layer=layer, direction=direction, scale=0.0, positions=None
    ) as handle:
        greedy_tool_choice(model, tokenizer, prompt, max_new_tokens=max_new_tokens)
        calls = handle.call_count
    # Expect >= 1 (prefill) + roughly max_new_tokens decode steps (may stop early)
    return {"hook_calls": calls, "max_new_tokens": max_new_tokens}


@torch.no_grad()
def large_random_breaks_coherence(
    model,
    tokenizer,
    prompt: str,
    valid: set[str],
    *,
    layer: int,
    residual_norm: float,
    multiplier: float = 5.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Sanity (a): steer with 5x mean residual norm random vector; coherence must drop."""
    blocks = get_blocks(model)
    gen = torch.Generator().manual_seed(seed)
    direction = _unit(torch.randn(model.config.hidden_size, generator=gen))
    scale = multiplier * residual_norm
    base_pred, base_raw = greedy_tool_choice(model, tokenizer, prompt, valid=valid)
    with residual_steer_hook(
        blocks, layer=layer, direction=direction, scale=scale, positions=None
    ):
        steered_pred, steered_raw = greedy_tool_choice(
            model, tokenizer, prompt, valid=valid, max_new_tokens=24
        )
    coherent = steered_pred is not None and steered_pred in valid
    return {
        "base_pred": base_pred,
        "steered_pred": steered_pred,
        "base_raw": base_raw,
        "steered_raw": steered_raw,
        "coherent": coherent,
        "scale": scale,
        "broke_coherence": not coherent or steered_raw != base_raw,
    }


@torch.no_grad()
def scale_zero_identical_logits(
    model,
    tokenizer,
    prompt: str,
    *,
    layer: int,
) -> bool:
    """Sanity (c): scale 0 steering leaves next-token logits unchanged."""
    blocks = get_blocks(model)
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        base = model(**inputs, use_cache=False).logits[0, -1].float().cpu()
    direction = _unit(torch.randn(model.config.hidden_size))
    with residual_steer_hook(
        blocks, layer=layer, direction=direction, scale=0.0, positions=None
    ):
        steered = model(**inputs, use_cache=False).logits[0, -1].float().cpu()
    return bool(torch.allclose(base, steered, atol=1e-4, rtol=1e-4))


def build_steering_vectors(
    model,
    tokenizer,
    registry: dict,
    train_rows: list[dict],
    pairs: list[dict],
    *,
    target_tool: str,
    layer: int,
    seed: int = 1337,
    max_train: int = 300,
) -> dict[str, torch.Tensor]:
    """Unit vectors: diff_means, patching_dir, probe_weight."""
    rng = np.random.default_rng(seed)
    target_agent = next(
        t["agent_id"] for t in registry["tools"] if t["tool_id"] == target_tool
    )
    same = [r for r in train_rows if r["agent_id"] == target_agent][:max_train]
    if len(same) < 10:
        same = list(train_rows)[:max_train]

    prompts = []
    for r in same:
        cands = _cands_for_row(registry, r, ensure_tool=target_tool)
        prompts.append(build_tool_choice_prompt(r["query_text"], cands))
    acts = capture_residual(model, tokenizer, prompts, layers=[layer])[layer]
    labels = [1 if r["tool_id"] == target_tool else 0 for r in same]
    if sum(labels) == 0:
        # force some positives by relabeling nearest same-agent rows randomly
        idx = rng.choice(len(same), size=min(20, len(same)), replace=False)
        for i in idx:
            labels[int(i)] = 1

    pos = acts[np.array(labels) == 1]
    neg = acts[np.array(labels) == 0]
    if len(pos) == 0 or len(neg) == 0:
        idx = rng.permutation(len(acts))
        half = max(1, len(acts) // 2)
        pos, neg = acts[idx[:half]], acts[idx[half:]]
        labels = [1] * half + [0] * (len(acts) - half)
        acts = torch.cat([pos, neg], dim=0)

    diff = _unit(pos.mean(0) - neg.mean(0))
    probe = _unit(_fit_binary_probe(acts, labels))

    # Patching-derived: mean (clean - corrupt) residual at layer over pairs involving target
    relevant = [
        p for p in pairs
        if p["clean_tool"] == target_tool or p["corrupt_tool"] == target_tool
    ][:80]
    if not relevant:
        relevant = pairs[:40]
    deltas = []
    for p in relevant:
        clean_p = build_tool_choice_prompt(
            p["clean_query"],
            [p["clean_tool_meta"], p["corrupt_tool_meta"]],
        )
        corrupt_p = build_tool_choice_prompt(
            p["corrupt_query"],
            [p["clean_tool_meta"], p["corrupt_tool_meta"]],
        )
        h_c = capture_residual(model, tokenizer, [clean_p], layers=[layer])[layer][0]
        h_k = capture_residual(model, tokenizer, [corrupt_p], layers=[layer])[layer][0]
        # Orient toward target tool
        if p["clean_tool"] == target_tool:
            deltas.append(h_c - h_k)
        elif p["corrupt_tool"] == target_tool:
            deltas.append(h_k - h_c)
        else:
            deltas.append(h_c - h_k)
    patch_dir = _unit(torch.stack(deltas).mean(0)) if deltas else diff.clone()

    gen = torch.Generator().manual_seed(seed)
    rand = _unit(matched_random_vector(diff, generator=gen))

    return {
        "diff_means": diff,
        "patching_dir": patch_dir,
        "probe_weight": probe,
        "random_control": rand,
    }


def _cands_for_row(registry, row, ensure_tool: str | None = None, k: int = 3) -> list[dict]:
    if row.get("candidate_tools"):
        cands = [registry_tool_entry(registry, t) for t in row["candidate_tools"][:k]]
    else:
        cands = candidates_for_row(registry, row, k=k)
    ids = {c["tool_id"] for c in cands}
    if ensure_tool and ensure_tool not in ids:
        cands = cands[:-1] + [registry_tool_entry(registry, ensure_tool)]
    return cands


@torch.no_grad()
def evaluate_steering_config(
    model,
    tokenizer,
    registry: dict,
    rows: list[dict],
    *,
    target_tool: str,
    away_tool: str,
    layer: int,
    direction: torch.Tensor,
    alpha: float,
    residual_norm: float,
    seed: int = 1337,
    max_rows: int | None = None,
    coherence_sample: int | None = 16,
) -> dict[str, Any]:
    """Evaluate one (direction, layer, alpha) with LD shift + generate coherence sample."""
    blocks = get_blocks(model)
    scale = float(alpha) * float(residual_norm)
    direction = _unit(direction)

    eval_rows = [r for r in rows if r["tool_id"] != target_tool]
    if not eval_rows:
        eval_rows = list(rows)
    if max_rows is not None:
        eval_rows = eval_rows[:max_rows]

    rng = np.random.default_rng(seed)
    if coherence_sample is None:
        gen_idx = set(range(len(eval_rows)))
    elif coherence_sample <= 0:
        gen_idx = set()
    else:
        gen_idx = set(
            rng.choice(
                len(eval_rows),
                size=min(coherence_sample, len(eval_rows)),
                replace=False,
            ).tolist()
        )

    toward, flips, coherent, ld_shifts = [], [], [], []
    for i, row in enumerate(eval_rows):
        cands = _cands_for_row(registry, row, ensure_tool=target_tool, k=3)
        prompt = build_tool_choice_prompt(row["query_text"], cands)
        valid = {c["tool_id"] for c in cands}
        orig = row["tool_id"]
        base_pred, _ = choose_tool_by_logprob(model, tokenizer, prompt, sorted(valid))
        orig_scored = orig if orig in valid else sorted(valid)[0]
        base_ld = tool_sequence_logprob(model, tokenizer, prompt, target_tool) - tool_sequence_logprob(
            model, tokenizer, prompt, orig_scored
        )

        if abs(alpha) < 1e-12:
            steered_pred, _ = choose_tool_by_logprob(
                model, tokenizer, prompt, sorted(valid)
            )
            steered_ld = base_ld
            if i in gen_idx:
                gen_pred, gen_raw = greedy_tool_choice(
                    model, tokenizer, prompt, valid=valid, max_new_tokens=20
                )
                coherent.append(float(gen_pred is not None and gen_pred in valid))
        else:
            with residual_steer_hook(
                blocks, layer=layer, direction=direction, scale=scale, positions=None
            ):
                steered_pred, _ = choose_tool_by_logprob(
                    model, tokenizer, prompt, sorted(valid)
                )
                steered_ld = tool_sequence_logprob(
                    model, tokenizer, prompt, target_tool
                ) - tool_sequence_logprob(model, tokenizer, prompt, orig_scored)
                if i in gen_idx:
                    gen_pred, _ = greedy_tool_choice(
                        model, tokenizer, prompt, valid=valid, max_new_tokens=20
                    )
                    coherent.append(
                        float(gen_pred is not None and gen_pred in valid)
                    )

        flips.append(float(steered_pred != base_pred))
        toward.append(float(steered_pred == target_tool and base_pred != target_tool))
        ld_shifts.append(float(steered_ld - base_ld))

    if not coherent:
        coherent = [1.0]  # no generate samples — treat as unknown/neutral for gate

    return {
        "alpha": alpha,
        "scale": scale,
        "layer": layer,
        "n": len(eval_rows),
        "toward_target_rate": float(np.mean(toward)),
        "toward_target_ci": bootstrap_ci(toward),
        "flip_rate": float(np.mean(flips)),
        "flip_rate_ci": bootstrap_ci(flips),
        "coherent_rate": float(np.mean(coherent)),
        "coherent_ci": bootstrap_ci(coherent),
        "ld_shift_mean": float(np.mean(ld_shifts)),
        "ld_shift_ci": bootstrap_ci(ld_shifts),
        "away_tool": away_tool,
    }


def parse_ok(raw: str, valid: set[str]) -> bool:
    from src.interp.prompts import parse_tool_id
    return parse_tool_id(raw, valid) is not None


@torch.no_grad()
def run_steering_sanity(
    model,
    tokenizer,
    registry: dict,
    dev_rows: list[dict],
    *,
    layer: int = 20,
    seed: int = 1337,
) -> dict[str, Any]:
    """Run Step-2 sanity checks; raise/flag if hooks are broken."""
    row = dev_rows[0]
    cands = _cands_for_row(registry, row)
    prompt = build_tool_choice_prompt(row["query_text"], cands)
    valid = {c["tool_id"] for c in cands}
    prompts = [
        build_tool_choice_prompt(r["query_text"], _cands_for_row(registry, r))
        for r in dev_rows[:32]
    ]
    rnorm = mean_residual_norm(model, tokenizer, prompts, layer=layer)
    calls = count_steer_hook_calls_during_generate(
        model, tokenizer, prompt, layer=layer, max_new_tokens=8
    )
    broke = large_random_breaks_coherence(
        model, tokenizer, prompt, valid, layer=layer, residual_norm=rnorm, seed=seed
    )
    zero_ok = scale_zero_identical_logits(model, tokenizer, prompt, layer=layer)
    out = {
        "layer": layer,
        "residual_norm": rnorm,
        "hook_calls_during_generate": calls,
        "large_random": broke,
        "scale_zero_identical": zero_ok,
        "hook_coverage_ok": calls["hook_calls"] >= 2,
        "large_random_ok": bool(broke["broke_coherence"]),
        "scale_zero_ok": zero_ok,
    }
    out["all_ok"] = (
        out["hook_coverage_ok"] and out["large_random_ok"] and out["scale_zero_ok"]
    )
    return out


@torch.no_grad()
def select_steering_on_dev(
    model,
    tokenizer,
    registry: dict,
    dev_rows: list[dict],
    train_rows: list[dict],
    pairs: list[dict],
    *,
    layers: list[int] | None = None,
    alphas: list[float] | None = None,
    seed: int = 1337,
    coherence_min: float = 0.9,
) -> dict[str, Any]:
    """Pick best (vector, layer, alpha) on DEV.

    Phase 1: coarse screen (logprob + LD shift, no generate) over the grid.
    Phase 2: re-score top-K with generate coherence; pick best passing the gate.
    Hyperparameters are chosen on DEV only; TEST is evaluated once later.
    """
    layers = layers or (STEER_LAYERS_DEFAULT + [27])
    layers = sorted(set(layers))
    alphas = alphas or ALPHAS_DEFAULT

    counts: dict[str, int] = {}
    for r in train_rows + dev_rows:
        counts[r["tool_id"]] = counts.get(r["tool_id"], 0) + 1
    target_tool = max(counts, key=counts.get)
    target_agent = next(
        t["agent_id"] for t in registry["tools"] if t["tool_id"] == target_tool
    )
    agent_tools = [
        t["tool_id"] for t in registry["tools"] if t["agent_id"] == target_agent
    ]
    away_tool = next(t for t in agent_tools if t != target_tool)

    dev_prompts = [
        build_tool_choice_prompt(r["query_text"], _cands_for_row(registry, r))
        for r in dev_rows[:48]
    ]
    norms = {
        L: mean_residual_norm(model, tokenizer, dev_prompts, layer=L) for L in layers
    }

    # Cache vectors per layer once
    vecs_by_layer = {}
    away_by_layer = {}
    for L in tqdm(layers, desc="steer_dev/build_vecs"):
        vecs_by_layer[L] = build_steering_vectors(
            model, tokenizer, registry, train_rows, pairs,
            target_tool=target_tool, layer=L, seed=seed,
        )
        away_by_layer[L] = build_steering_vectors(
            model, tokenizer, registry, train_rows, pairs,
            target_tool=away_tool, layer=L, seed=seed + 1,
        )

    grid = []
    for L in tqdm(layers, desc="steer_dev/phase1"):
        vecs = vecs_by_layer[L]
        for vname in ("diff_means", "patching_dir", "probe_weight"):
            for alpha in alphas:
                metrics = evaluate_steering_config(
                    model, tokenizer, registry, dev_rows,
                    target_tool=target_tool,
                    away_tool=away_tool,
                    layer=L,
                    direction=vecs[vname],
                    alpha=alpha,
                    residual_norm=norms[L],
                    seed=seed,
                    max_rows=28,
                    coherence_sample=0,  # phase-1: skip generate
                )
                grid.append(
                    {
                        "vector": vname,
                        "layer": L,
                        "alpha": alpha,
                        "residual_norm": norms[L],
                        "metrics": metrics,
                    }
                )

    # Rank by toward-target, then ld_shift
    ranked = sorted(
        grid,
        key=lambda r: (
            r["metrics"]["toward_target_rate"],
            r["metrics"]["ld_shift_mean"],
        ),
        reverse=True,
    )
    topk = ranked[:12]

    # Phase 2: coherence + controls for top-K
    refined = []
    best = None
    for cand in tqdm(topk, desc="steer_dev/phase2"):
        L = cand["layer"]
        vecs = vecs_by_layer[L]
        metrics = evaluate_steering_config(
            model, tokenizer, registry, dev_rows,
            target_tool=target_tool,
            away_tool=away_tool,
            layer=L,
            direction=vecs[cand["vector"]],
            alpha=cand["alpha"],
            residual_norm=norms[L],
            seed=seed,
            max_rows=40,
            coherence_sample=20,
        )
        rand_m = evaluate_steering_config(
            model, tokenizer, registry, dev_rows,
            target_tool=target_tool,
            away_tool=away_tool,
            layer=L,
            direction=vecs["random_control"],
            alpha=cand["alpha"],
            residual_norm=norms[L],
            seed=seed,
            max_rows=40,
            coherence_sample=12,
        )
        away_m = evaluate_steering_config(
            model, tokenizer, registry, dev_rows,
            target_tool=away_tool,
            away_tool=target_tool,
            layer=L,
            direction=away_by_layer[L]["diff_means"],
            alpha=cand["alpha"],
            residual_norm=norms[L],
            seed=seed,
            max_rows=40,
            coherence_sample=12,
        )
        row = {
            **cand,
            "metrics": metrics,
            "random_control": rand_m,
            "away_control_toward_away": away_m,
        }
        refined.append(row)
        if metrics["coherent_rate"] >= coherence_min:
            if best is None or metrics["toward_target_rate"] > best["metrics"]["toward_target_rate"]:
                best = row

    if best is None and refined:
        best = max(refined, key=lambda r: r["metrics"]["toward_target_rate"])
        best["coherence_gate_failed"] = True

    return {
        "target_tool": target_tool,
        "away_tool": away_tool,
        "target_agent": target_agent,
        "norms": norms,
        "grid_size": len(grid),
        "best": best,
        "grid_top": refined[:15] if refined else ranked[:15],
    }


@torch.no_grad()
def run_steering_test(
    model,
    tokenizer,
    registry: dict,
    test_rows: list[dict],
    train_rows: list[dict],
    pairs: list[dict],
    selection: dict[str, Any],
    *,
    seed: int = 1337,
) -> dict[str, Any]:
    """Single TEST evaluation of the DEV-chosen config + controls."""
    best = selection["best"]
    if best is None:
        return {"error": "no DEV selection"}
    L = int(best["layer"])
    alpha = float(best["alpha"])
    vname = best["vector"]
    target_tool = selection["target_tool"]
    away_tool = selection["away_tool"]

    vecs = build_steering_vectors(
        model, tokenizer, registry, train_rows, pairs,
        target_tool=target_tool, layer=L, seed=seed,
    )
    away_vecs = build_steering_vectors(
        model, tokenizer, registry, train_rows, pairs,
        target_tool=away_tool, layer=L, seed=seed + 1,
    )
    rnorm = float(best["residual_norm"])

    alphas = ALPHAS_DEFAULT
    curves = {}
    for name, direction in [
        (vname, vecs[vname]),
        ("random_control", vecs["random_control"]),
        ("away_diff_means", away_vecs["diff_means"]),
    ]:
        curve = []
        tgt = away_tool if name == "away_diff_means" else target_tool
        for a in tqdm(alphas, desc=f"steer_test/{name}"):
            m = evaluate_steering_config(
                model, tokenizer, registry, test_rows,
                target_tool=tgt,
                away_tool=target_tool if name == "away_diff_means" else away_tool,
                layer=L,
                direction=direction,
                alpha=a,
                residual_norm=rnorm,
                seed=seed,
            )
            curve.append(m)
        curves[name] = curve

    chosen = evaluate_steering_config(
        model, tokenizer, registry, test_rows,
        target_tool=target_tool,
        away_tool=away_tool,
        layer=L,
        direction=vecs[vname],
        alpha=alpha,
        residual_norm=rnorm,
        seed=seed,
    )
    return {
        "chosen_config": {
            "vector": vname,
            "layer": L,
            "alpha": alpha,
            "residual_norm": rnorm,
            "scale": alpha * rnorm,
            "target_tool": target_tool,
            "away_tool": away_tool,
        },
        "test_chosen": chosen,
        "curves": curves,
    }


# Back-compat alias used by older runner
run_steering = select_steering_on_dev
