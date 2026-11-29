#!/usr/bin/env python3
"""Append a v2 section to RESULTS_INTERP.md from results/interp_v2 (keep v1 intact)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _fmt(x, d=4):
    try:
        if x is None or (isinstance(x, float) and x != x):
            return "n/a"
        return f"{float(x):.{d}f}"
    except Exception:
        return str(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/interp_v2")
    ap.add_argument("--out", default="RESULTS_INTERP.md")
    args = ap.parse_args()
    rd = Path(args.results_dir)
    out = Path(args.out)

    meta = _load(rd / "run_meta.json") or {}
    data_meta = _load(Path("data/interp_data_meta_v2.json")) or {}
    baseline = _load(rd / "baseline_tool_choice.json") or {}
    probe = _load(rd / "probe_layer_sweep.json") or {}
    abl = _load(rd / "ablation.json") or {}
    patch = _load(rd / "patching.json") or {}
    sanity = _load(rd / "steering_sanity.json") or {}
    sel = _load(rd / "steering_dev_selection.json") or {}
    test_st = _load(rd / "steering_test.json") or {}
    headline = _load(rd / "headline_summary.json") or []

    lines = []
    lines.append("\n\n---\n")
    lines.append("# v2 — Harder data + fixed steering methodology\n")
    lines.append("## What changed and why\n")
    lines.append(
        "- **Data leak (v1):** synthetic queries paraphrased tool descriptions → "
        "baseline tool-choice accuracy 1.00. v2 uses situational scenarios with "
        "2–3 plausible same-agent tools and catalog lines without descriptions.\n"
    )
    lines.append(
        "- **Hook coverage (v1):** steering only touched the last prompt token and "
        "mostly scored via teacher-forced logprobs, so decode steps were unsteered "
        "and large interventions still looked 'coherent'. v2 steers `positions=None` "
        "(all prefill tokens + every KV-cache decode token) and checks coherence via "
        "`generate`.\n"
    )
    lines.append(
        "- **Scale (v1):** absolute multiplier on a unit vector (0–16). v2 uses "
        "`scale = alpha × mean_L2(residual at layer)` with "
        "`alpha ∈ {0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0}`, calibrated on DEV.\n"
    )
    lines.append(
        "- **Selection:** vector type / layer / alpha chosen on DEV only "
        "(coherence ≥ 0.9 gate); TEST evaluated once with that frozen config.\n"
    )
    if data_meta:
        lines.append(
            f"- Data: train={data_meta.get('n_train')}, dev={data_meta.get('n_dev')}, "
            f"test={data_meta.get('n_test')}, pairs_test={data_meta.get('n_pairs_test')}; "
            f"family_disjoint={data_meta.get('family_disjoint')}.\n"
        )
    lines.append(
        f"- Model run: `{meta.get('model')}`, seed={meta.get('seed')}, "
        f"elapsed={_fmt(meta.get('elapsed_sec'), 1)}s, "
        f"sanity_ok={meta.get('sanity_ok')}.\n"
    )

    lines.append("\n## Steering sanity (Step 2)\n")
    if sanity:
        lines.append(
            f"- Hook calls during generate (max_new_tokens=8): "
            f"**{sanity.get('hook_calls_during_generate')}** "
            f"(coverage_ok={sanity.get('hook_coverage_ok')})\n"
        )
        lr = sanity.get("large_random") or {}
        lines.append(
            f"- Large random (5× residual norm): broke_coherence="
            f"**{lr.get('broke_coherence')}** "
            f"(coherent={lr.get('coherent')}, scale={_fmt(lr.get('scale'), 2)})\n"
        )
        lines.append(
            f"- Scale 0 identical logits: **{sanity.get('scale_zero_identical')}**\n"
        )

    lines.append("\n## DEV selection\n")
    best = (sel or {}).get("best") or {}
    cfg = (test_st or {}).get("chosen_config") or meta.get("chosen_steering") or {}
    lines.append(
        f"- Target tool: `{sel.get('target_tool')}`; away tool: `{sel.get('away_tool')}`\n"
    )
    lines.append(
        f"- Chosen: vector=`{cfg.get('vector')}`, layer=`{cfg.get('layer')}`, "
        f"alpha=`{cfg.get('alpha')}`, residual_norm=`{_fmt(cfg.get('residual_norm'), 2)}`, "
        f"scale=`{_fmt(cfg.get('scale'), 2)}`\n"
    )
    if best.get("coherence_gate_failed"):
        lines.append("- Note: coherence gate failed on DEV; fell back to best toward-target.\n")
    if best.get("metrics"):
        m = best["metrics"]
        lines.append(
            f"- DEV metrics at chosen config: toward={_fmt(m.get('toward_target_rate'))}, "
            f"coherent={_fmt(m.get('coherent_rate'))}, "
            f"ld_shift={_fmt(m.get('ld_shift_mean'))}\n"
        )

    lines.append("\n## TEST headline numbers\n")
    lines.append("| Experiment | Metric | Value | 95% CI | Control | Notes |\n")
    lines.append("|---|---|---|---|---|---|\n")
    for row in headline:
        ci = ""
        if row.get("ci_low") not in ("", None):
            ci = f"[{_fmt(row.get('ci_low'))}, {_fmt(row.get('ci_high'))}]"
        lines.append(
            f"| {row.get('experiment')} | {row.get('metric')} | {_fmt(row.get('value'))} | "
            f"{ci} | {_fmt(row.get('control_value')) if row.get('control_value') not in ('', None) else ''} | "
            f"{row.get('notes', '')} |\n"
        )

    lines.append("\n## TEST details\n")
    lines.append(
        f"- Baseline accuracy: **{_fmt(baseline.get('accuracy'))}** "
        f"(n={baseline.get('n')})\n"
    )
    if probe:
        lines.append("- Probe tool recall@5 by layer:\n\n")
        lines.append("| Layer | tool@1 | tool@5 | agent@2 |\n|---|---|---|---|\n")
        for L in sorted(probe["layers"], key=int):
            v = probe["layers"][L]
            lines.append(
                f"| {L} | {_fmt(v['tool_top1'])} | {_fmt(v['tool_recall_at_5'])} | "
                f"{_fmt(v['agent_recall_at_2'])} |\n"
            )
        lines.append("\n![probe v2](results/interp_v2/probe_accuracy_by_layer.png)\n")

    if abl:
        lines.append("\n### Ablation (TEST)\n\n")
        lines.append(
            f"Baseline accuracy in ablation eval: {_fmt(abl.get('baseline_accuracy'))}\n\n"
        )
        lines.append(
            "| Layer | zero Δacc | mean Δacc | random Δacc | zero flip | random flip |\n"
            "|---|---|---|---|---|---|\n"
        )
        for L in sorted(abl["layers"], key=int):
            v = abl["layers"][L]
            lines.append(
                f"| {L} | {_fmt(v['zero']['delta_acc'])} | {_fmt(v['mean']['delta_acc'])} | "
                f"{_fmt(v['random_control']['delta_acc'])} | "
                f"{_fmt(v['zero']['flip_rate'])} | {_fmt(v['random_control']['flip_rate'])} |\n"
            )
        lines.append("\n![ablation v2](results/interp_v2/ablation_delta_acc_by_layer.png)\n")

    if patch:
        lines.append("\n### Patching (TEST)\n\n")
        lines.append(f"Pairs: {patch.get('n_pairs')}\n\n")
        lines.append("| Layer | recovery | 95% CI |\n|---|---|---|\n")
        for L in sorted(patch["layers"], key=int):
            r = patch["layers"][L]["recovery"]
            lines.append(
                f"| {L} | {_fmt(r['mean'])} | [{_fmt(r.get('ci_low'))}, {_fmt(r.get('ci_high'))}] |\n"
            )
        lines.append("\n![patching v2](results/interp_v2/patching_recovery_by_layer.png)\n")

    if test_st:
        lines.append("\n### Steering (TEST)\n\n")
        ch = test_st.get("test_chosen") or {}
        lines.append(
            f"- Chosen toward-target: **{_fmt(ch.get('toward_target_rate'))}**, "
            f"flip={_fmt(ch.get('flip_rate'))}, coherent={_fmt(ch.get('coherent_rate'))}, "
            f"ld_shift={_fmt(ch.get('ld_shift_mean'))}\n"
        )
        lines.append("\nAlpha curves (including random + away controls):\n\n")
        lines.append("| Vector | alpha | toward | ld_shift | coherent |\n|---|---|---|---|---|\n")
        for vname, rows in (test_st.get("curves") or {}).items():
            for r in rows:
                lines.append(
                    f"| {vname} | {r['alpha']} | {_fmt(r['toward_target_rate'])} | "
                    f"{_fmt(r['ld_shift_mean'])} | {_fmt(r['coherent_rate'])} |\n"
                )
        lines.append(
            "\n![steering v2](results/interp_v2/steering_v2_flip_and_ldshift.png)\n"
        )

    # Verdicts
    def verd_abl():
        if not abl:
            return "not supported — missing"
        L = abl["layers"].get("24") or next(iter(abl["layers"].values()))
        if L["zero"]["flip_rate"] > L["random_control"]["flip_rate"] + 0.05:
            return "supported"
        if L["zero"]["flip_rate"] > L["random_control"]["flip_rate"]:
            return "partially supported"
        return "not supported"

    def verd_patch():
        if not patch:
            return "not supported — missing"
        best = max(
            (patch["layers"][L]["recovery"]["mean"] for L in patch["layers"]),
            default=float("nan"),
        )
        if best == best and best >= 0.5:
            return "supported"
        if best == best and best >= 0.2:
            return "partially supported"
        return "not supported"

    def verd_steer():
        ch = (test_st or {}).get("test_chosen") or {}
        toward = ch.get("toward_target_rate") or 0.0
        # random at same alpha
        ctrl = 0.0
        cfg = (test_st or {}).get("chosen_config") or {}
        for r in ((test_st or {}).get("curves") or {}).get("random_control", []):
            if abs(r["alpha"] - float(cfg.get("alpha", -999))) < 1e-9:
                ctrl = r["toward_target_rate"]
        coh = ch.get("coherent_rate") or 0.0
        if toward > ctrl + 0.05 and coh >= 0.9:
            return "supported"
        if toward > ctrl and coh >= 0.8:
            return "partially supported"
        return "not supported"

    lines.append("\n## v2 verdicts\n")
    lines.append(f"- **Ablations:** {verd_abl()}\n")
    lines.append(f"- **Activation patching:** {verd_patch()}\n")
    lines.append(f"- **Activation steering:** {verd_steer()}\n")
    lines.append(
        "\n(v1 section above is retained for comparison; do not treat v1 steering "
        "as decisive given the hook/scale issues documented here.)\n"
    )

    text = out.read_text() if out.exists() else ""
    # Remove any previous v2 append
    marker = "\n\n---\n\n# v2 —"
    if marker.strip() in text or "# v2 — Harder data" in text:
        idx = text.find("# v2 — Harder data")
        if idx != -1:
            # find preceding --- if any
            cut = text.rfind("\n---\n", 0, idx)
            text = text[: cut if cut != -1 else idx].rstrip() + "\n"
    out.write_text(text + "".join(lines))
    print(f"updated {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
