"""Save interp result figures under results/interp/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_probe_by_layer(probe_results: dict[str, Any], out: Path) -> None:
    layers = sorted(int(k) for k in probe_results["layers"])
    tool_r5 = [probe_results["layers"][str(L)]["tool_recall_at_5"] for L in layers]
    agent_r2 = [probe_results["layers"][str(L)]["agent_recall_at_2"] for L in layers]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(layers, tool_r5, marker="o", label="tool recall@5")
    ax.plot(layers, agent_r2, marker="s", label="agent recall@2")
    ax.set_xlabel("layer")
    ax.set_ylabel("accuracy")
    ax.set_title("Linear probe accuracy by layer (holdout)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save(fig, out)


def plot_patching_recovery(patch_results: dict[str, Any], out: Path) -> None:
    layers = sorted(int(k) for k in patch_results["layers"])
    means = [patch_results["layers"][str(L)]["recovery"]["mean"] for L in layers]
    lo = [patch_results["layers"][str(L)]["recovery"]["ci_low"] for L in layers]
    hi = [patch_results["layers"][str(L)]["recovery"]["ci_high"] for L in layers]
    yerr = [[m - l for m, l in zip(means, lo)], [h - m for m, h in zip(means, hi)]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(layers, means, yerr=yerr, marker="o", capsize=3)
    ax.axhline(0.0, color="gray", ls="--", lw=1)
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("layer")
    ax.set_ylabel("normalized logit-diff recovery")
    ax.set_title("Activation patching recovery by layer")
    ax.grid(True, alpha=0.3)
    _save(fig, out)


def plot_ablation(ablation_results: dict[str, Any], out: Path) -> None:
    layers = sorted(int(k) for k in ablation_results["layers"])
    conditions = ["zero", "mean", "direction", "random_control"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cond in conditions:
        deltas = [
            ablation_results["layers"][str(L)][cond]["delta_acc"] for L in layers
        ]
        ax.plot(layers, deltas, marker="o", label=cond)
    ax.axhline(0.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("layer")
    ax.set_ylabel("Δ tool-choice accuracy vs baseline")
    ax.set_title("Ablation effect on tool-choice accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save(fig, out)


def plot_steering(steering_results: dict[str, Any], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for vname, rows in steering_results["vectors"].items():
        scales = [r["scale"] for r in rows]
        rates = [r["toward_target_rate"] for r in rows]
        ax.plot(scales, rates, marker="o", label=vname)
    ax.set_xlabel("steering scale")
    ax.set_ylabel("flip rate toward target tool")
    ax.set_title(
        f"Steering flip rate vs scale (layer {steering_results['layer']}, "
        f"target={steering_results['target_tool']})"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save(fig, out)


def write_all_plots(results_dir: Path) -> None:
    results_dir = Path(results_dir)

    def load(name: str) -> dict | None:
        p = results_dir / name
        return json.loads(p.read_text()) if p.exists() else None

    probe = load("probe_layer_sweep.json")
    if probe:
        plot_probe_by_layer(probe, results_dir / "probe_accuracy_by_layer.png")
    patch = load("patching.json")
    if patch:
        plot_patching_recovery(patch, results_dir / "patching_recovery_by_layer.png")
    abl = load("ablation.json")
    if abl:
        plot_ablation(abl, results_dir / "ablation_delta_acc_by_layer.png")
    steer = load("steering.json")
    if steer:
        plot_steering(steer, results_dir / "steering_flip_vs_scale.png")
