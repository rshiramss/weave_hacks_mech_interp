#!/usr/bin/env python3
"""Render RESULTS_INTERP.md from results/interp JSON artifacts (no invented numbers)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _fmt(x, digits=4):
    if x is None:
        return "n/a"
    try:
        if x != x:  # NaN
            return "nan"
        return f"{float(x):.{digits}f}"
    except Exception:
        return str(x)


def _ci(d):
    if not d:
        return ""
    return f" (95% CI [{_fmt(d.get('ci_low'))}, {_fmt(d.get('ci_high'))}])"


def verdict_ablation(abl, layer: str) -> str:
    if not abl:
        return "not supported — ablation results missing."
    L = abl["layers"].get(layer) or next(iter(abl["layers"].values()))
    zero_flip = L["zero"]["flip_rate"]
    rand_flip = L["random_control"]["flip_rate"]
    zero_d = L["zero"]["delta_acc"]
    rand_d = L["random_control"]["delta_acc"]
    if zero_flip > rand_flip + 0.05 and abs(zero_d) > abs(rand_d) + 0.02:
        return (
            f"supported — at layer {layer}, zero-ablation flip_rate={_fmt(zero_flip)} "
            f"exceeds random-control {_fmt(rand_flip)}, with larger accuracy drop "
            f"({_fmt(zero_d)} vs {_fmt(rand_d)})."
        )
    if zero_flip > rand_flip:
        return (
            f"partially supported — zero-ablation flips more than random "
            f"({_fmt(zero_flip)} vs {_fmt(rand_flip)}) but the gap is modest "
            f"(Δacc zero={_fmt(zero_d)}, random={_fmt(rand_d)})."
        )
    return (
        f"not supported — zero-ablation flip_rate={_fmt(zero_flip)} does not exceed "
        f"random-control {_fmt(rand_flip)} (Δacc zero={_fmt(zero_d)}, "
        f"random={_fmt(rand_d)})."
    )


def verdict_patching(patch) -> str:
    if not patch:
        return "not supported — patching results missing."
    best_l, best = None, -1e9
    for k, v in patch["layers"].items():
        m = v["recovery"]["mean"]
        if m == m and m > best:
            best, best_l = m, k
    early = patch["layers"].get("0", {}).get("recovery", {}).get("mean")
    if best is None or best != best:
        return "not supported — all recovery values were NaN (degenerate logit diffs)."
    if best >= 0.5 and (early is None or early != early or best > early + 0.1):
        return (
            f"supported — peak normalized recovery {_fmt(best)} at layer {best_l} "
            f"(n_pairs={patch['n_pairs']}), exceeding early-layer recovery "
            f"{_fmt(early)}."
        )
    if best >= 0.2:
        return (
            f"partially supported — peak recovery {_fmt(best)} at layer {best_l} "
            f"is above noise but below a strong causal handoff (≥0.5)."
        )
    return (
        f"not supported — peak recovery {_fmt(best)} at layer {best_l} is weak "
        f"(n_pairs={patch['n_pairs']})."
    )


def verdict_steering(steer) -> str:
    if not steer:
        return "not supported — steering results missing."
    def rate(name, scale=8.0):
        rows = steer["vectors"][name]
        for r in rows:
            if float(r["scale"]) == float(scale):
                return r
        return rows[-1]

    probe = rate("probe_weight")
    diff = rate("diff_means")
    rnd = rate("random_control")
    best = max(probe["toward_target_rate"], diff["toward_target_rate"])
    ctrl = rnd["toward_target_rate"]
    coherent = min(probe["coherent_rate"], diff["coherent_rate"])
    if best > ctrl + 0.1 and coherent >= 0.8:
        return (
            f"supported — at scale 8, toward-target rates "
            f"probe={_fmt(probe['toward_target_rate'])}, "
            f"diff-means={_fmt(diff['toward_target_rate'])} exceed random "
            f"{_fmt(ctrl)}; coherence remained {_fmt(coherent)}+."
        )
    if best > ctrl:
        return (
            f"partially supported — steered toward-target "
            f"(best={_fmt(best)}) beats random ({_fmt(ctrl)}) but the margin "
            f"or coherence ({_fmt(coherent)}) is limited."
        )
    return (
        f"not supported — steered toward-target (best={_fmt(best)}) does not beat "
        f"random control ({_fmt(ctrl)})."
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/interp")
    parser.add_argument("--out", default="RESULTS_INTERP.md")
    args = parser.parse_args()
    rd = Path(args.results_dir)

    meta = _load(rd / "run_meta.json") or {}
    baseline = _load(rd / "baseline_tool_choice.json") or {}
    probe = _load(rd / "probe_layer_sweep.json") or {}
    abl = _load(rd / "ablation.json") or {}
    patch = _load(rd / "patching.json") or {}
    steer = _load(rd / "steering.json") or {}
    data_meta = _load(Path("data/interp_data_meta.json")) or {}
    headline = _load(rd / "headline_summary.json") or []

    steer_layer = str(meta.get("steer_layer", meta.get("best_probe_layer", "24")))

    lines = []
    lines.append("# Mechanistic Interpretability Verification Results")
    lines.append("")
    lines.append("## What was run")
    lines.append("")
    lines.append(f"- Model: `{meta.get('model', 'unknown')}` "
                 f"(dtype={meta.get('dtype')}, quantization={meta.get('quantization')})")
    lines.append(f"- Seed: `{meta.get('seed')}`")
    lines.append(f"- Layers: `{meta.get('layers')}`")
    lines.append(f"- Holdout size: `{meta.get('n_holdout')}`; "
                 f"patch pairs: `{meta.get('n_pairs')}`")
    lines.append(f"- Wall time: `{_fmt(meta.get('elapsed_sec'), 1)}` seconds")
    lines.append("")
    lines.append("### Data")
    lines.append("")
    if data_meta:
        lines.append(
            f"- Built by `scripts/build_interp_data.py` (seed={data_meta.get('seed')}): "
            f"{data_meta.get('n_synth')} synthetic queries, "
            f"{data_meta.get('n_train')} train, "
            f"{data_meta.get('n_holdout')} holdout, "
            f"{data_meta.get('n_pairs')} clean/corrupt pairs."
        )
        lines.append(f"- Note: {data_meta.get('note')}")
    else:
        lines.append("- Used existing `data/eval_holdout.jsonl` / train files.")
    lines.append("")
    lines.append("## Headline numbers")
    lines.append("")
    lines.append("| Experiment | Metric | Value | 95% CI | Control | Notes |")
    lines.append("|---|---|---|---|---|---|")
    for row in headline:
        ci = ""
        if row.get("ci_low") != "" and row.get("ci_low") is not None:
            ci = f"[{_fmt(row.get('ci_low'))}, {_fmt(row.get('ci_high'))}]"
        lines.append(
            f"| {row.get('experiment')} | {row.get('metric')} | "
            f"{_fmt(row.get('value'))} | {ci} | {_fmt(row.get('control_value')) if row.get('control_value') != '' else ''} | "
            f"{row.get('notes', '')} |"
        )
    lines.append("")

    lines.append("## 0. Baseline sanity")
    lines.append("")
    if baseline:
        lines.append(
            f"- Generative tool-choice accuracy (no intervention): "
            f"**{_fmt(baseline.get('accuracy'))}**{_ci(baseline.get('accuracy_ci'))} "
            f"(n={baseline.get('n')})."
        )
    if probe:
        lines.append("- Probe layer sweep (tool recall@5 / agent recall@2):")
        lines.append("")
        lines.append("| Layer | tool@1 | tool@5 | agent@1 | agent@2 |")
        lines.append("|---|---|---|---|---|")
        for L in sorted(probe["layers"], key=int):
            v = probe["layers"][L]
            lines.append(
                f"| {L} | {_fmt(v['tool_top1'])} | {_fmt(v['tool_recall_at_5'])} | "
                f"{_fmt(v['agent_top1'])} | {_fmt(v['agent_recall_at_2'])} |"
            )
        lines.append("")
        lines.append("![probe by layer](results/interp/probe_accuracy_by_layer.png)")
    lines.append("")

    lines.append("## 1. Ablations")
    lines.append("")
    if abl:
        lines.append(
            f"- Baseline accuracy inside ablation eval: "
            f"{_fmt(abl.get('baseline_accuracy'))} (n={abl.get('n')})."
        )
        lines.append("")
        lines.append("| Layer | zero Δacc | mean Δacc | direction Δacc | random Δacc | "
                     "zero flip | random flip |")
        lines.append("|---|---|---|---|---|---|---|")
        for L in sorted(abl["layers"], key=int):
            v = abl["layers"][L]
            lines.append(
                f"| {L} | {_fmt(v['zero']['delta_acc'])} | {_fmt(v['mean']['delta_acc'])} | "
                f"{_fmt(v['direction']['delta_acc'])} | {_fmt(v['random_control']['delta_acc'])} | "
                f"{_fmt(v['zero']['flip_rate'])} | {_fmt(v['random_control']['flip_rate'])} |"
            )
        lines.append("")
        lines.append("![ablation](results/interp/ablation_delta_acc_by_layer.png)")
    lines.append("")
    lines.append(f"**Verdict (ablations):** {verdict_ablation(abl, steer_layer)}")
    lines.append("")

    lines.append("## 2. Activation patching")
    lines.append("")
    if patch:
        lines.append(f"- Pairs evaluated: {patch.get('n_pairs')}")
        lines.append("")
        lines.append("| Layer | recovery mean | 95% CI | n_valid |")
        lines.append("|---|---|---|---|")
        for L in sorted(patch["layers"], key=int):
            r = patch["layers"][L]["recovery"]
            lines.append(
                f"| {L} | {_fmt(r['mean'])} | "
                f"[{_fmt(r.get('ci_low'))}, {_fmt(r.get('ci_high'))}] | "
                f"{patch['layers'][L].get('n_valid')} |"
            )
        lines.append("")
        lines.append("![patching](results/interp/patching_recovery_by_layer.png)")
    lines.append("")
    lines.append(f"**Verdict (patching):** {verdict_patching(patch)}")
    lines.append("")

    lines.append("## 3. Activation steering")
    lines.append("")
    if steer:
        lines.append(
            f"- Layer `{steer.get('layer')}`, target tool "
            f"`{steer.get('target_tool')}`, n_eval={steer.get('n_eval')}."
        )
        lines.append("")
        lines.append("| Vector | scale | toward_target | flip_rate | coherent |")
        lines.append("|---|---|---|---|---|")
        for vname, rows in steer.get("vectors", {}).items():
            for r in rows:
                lines.append(
                    f"| {vname} | {r['scale']} | {_fmt(r['toward_target_rate'])} | "
                    f"{_fmt(r['flip_rate'])} | {_fmt(r['coherent_rate'])} |"
                )
        lines.append("")
        lines.append("![steering](results/interp/steering_flip_vs_scale.png)")
    lines.append("")
    lines.append(f"**Verdict (steering):** {verdict_steering(steer)}")
    lines.append("")

    lines.append("## Controls")
    lines.append("")
    lines.append("- Ablation: random direction matched to the between-class direction norm.")
    lines.append("- Steering: random unit direction with the same scale sweep.")
    lines.append("- Patching: recovery normalized so 0 = corrupted baseline, 1 = clean LD.")
    lines.append("- Data: holdout query_text disjoint from train (seed 1337).")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- Upstream labeled corpora (`registry_clean.jsonl`, original holdout) were "
        "absent on `main`; queries were synthesized from registry descriptions. "
        "This preserves label structure but is less naturalistic than the original NL set."
    )
    lines.append(
        "- Tool choice is measured via a forced shortlist prompt (same-agent candidates), "
        "not free-form catalog selection over all 200 tools."
    )
    lines.append(
        "- Interventions act on the last prompt token residual only."
    )
    lines.append(
        "- Qwen2.5-7B-Instruct was not present in the local HF cache at start; weights "
        "were downloaded into `~/.cache/huggingface` for this run."
    )
    lines.append("")

    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
