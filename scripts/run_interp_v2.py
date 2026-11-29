#!/usr/bin/env python3
"""v2 interp verification: harder data + fixed steering methodology."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.interp.ablation import run_ablation  # noqa: E402
from src.interp.data import load_jsonl, load_registry  # noqa: E402
from src.interp.metrics import bootstrap_ci  # noqa: E402
from src.interp.model_utils import load_model  # noqa: E402
from src.interp.patching import run_activation_patching  # noqa: E402
from src.interp.plotting import (  # noqa: E402
    plot_ablation,
    plot_patching_recovery,
    plot_probe_by_layer,
)
from src.interp.probe_sweep import run_probe_layer_sweep  # noqa: E402
from src.interp.prompts import build_tool_choice_prompt, choose_tool_by_logprob  # noqa: E402
from src.interp.ablation import candidates_for_row  # noqa: E402
from src.interp.steering import (  # noqa: E402
    ALPHAS_DEFAULT,
    run_steering_sanity,
    run_steering_test,
    select_steering_on_dev,
)
from src.probes.extract_h import MODEL_ID  # noqa: E402
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def baseline_tool_choice(model, tokenizer, registry, rows) -> dict:
    preds, golds = [], []
    for row in rows:
        cands = candidates_for_row(registry, row, k=3)
        prompt = build_tool_choice_prompt(row["query_text"], cands)
        valid = {c["tool_id"] for c in cands}
        pred, _ = choose_tool_by_logprob(model, tokenizer, prompt, sorted(valid))
        preds.append(pred)
        golds.append(row["tool_id"])
    correct = [float(p == g) for p, g in zip(preds, golds)]
    return {
        "accuracy": float(sum(correct) / max(1, len(correct))),
        "accuracy_ci": bootstrap_ci(correct),
        "n": len(rows),
        "preds": preds,
        "golds": golds,
    }


def plot_steering_v2(test_steer: dict, out_dir: Path) -> None:
    curves = test_steer.get("curves", {})
    if not curves:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, rows in curves.items():
        alphas = [r["alpha"] for r in rows]
        axes[0].plot(alphas, [r["toward_target_rate"] for r in rows], marker="o", label=name)
        axes[1].plot(alphas, [r["ld_shift_mean"] for r in rows], marker="o", label=name)
    axes[0].set_xlabel("alpha (× mean residual norm)")
    axes[0].set_ylabel("toward-target flip rate")
    axes[0].set_title("Steering flip rate vs alpha (TEST)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel("alpha (× mean residual norm)")
    axes[1].set_ylabel("Δ logit diff (target − original)")
    axes[1].set_title("Logit-diff shift vs alpha (TEST)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "steering_v2_flip_and_ldshift.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out-dir", default="results/interp_v2")
    parser.add_argument("--layers", default="0,4,8,12,16,20,24,27")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-sanity-fail", action="store_true",
                        help="continue even if steering sanity fails (still report)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in args.layers.split(",") if x.strip()]

    registry = load_registry(ROOT / "data" / "registry.json")
    train = load_jsonl(ROOT / "data" / "eval_train_v2.jsonl")
    dev = load_jsonl(ROOT / "data" / "eval_dev_v2.jsonl")
    test = load_jsonl(ROOT / "data" / "eval_test_v2.jsonl")
    pairs_test = load_jsonl(ROOT / "data" / "patch_pairs_test_v2.jsonl")
    pairs_dev = load_jsonl(ROOT / "data" / "patch_pairs_dev_v2.jsonl")

    if args.quick:
        test = test[:40]
        dev = dev[:24]
        train = train[:80]
        pairs_test = pairs_test[:24]
        pairs_dev = pairs_dev[:16]
        layers = [12, 20, 24, 27]

    t0 = time.time()
    print(f"[v2] loading {args.model}")
    model, tokenizer = load_model(args.model, dtype=torch.bfloat16, device="cuda")
    n_blocks = len(model.model.layers)
    layers = [L for L in layers if L < n_blocks]
    print(f"[v2] layers={layers} test={len(test)} dev={len(dev)} pairs={len(pairs_test)}")

    # --- Steering sanity BEFORE sweeps ---
    print("[v2] steering sanity checks")
    sanity = run_steering_sanity(
        model, tokenizer, registry, dev, layer=min(20, n_blocks - 1), seed=args.seed
    )
    _dump(out / "steering_sanity.json", sanity)
    print(json.dumps({k: sanity[k] for k in sanity if k != "large_random"}, indent=2))
    if not sanity["all_ok"] and not args.skip_sanity_fail:
        print("[v2] SANITY FAILED — aborting before sweeps", file=sys.stderr)
        return 2

    print("[v2] baseline + probe sweep on TEST")
    baseline = baseline_tool_choice(model, tokenizer, registry, test)
    _dump(out / "baseline_tool_choice.json", baseline)
    print(f"[v2] baseline accuracy={baseline['accuracy']:.3f}")

    probe = run_probe_layer_sweep(
        model, tokenizer, train, test, layers=layers,
        max_train=200 if args.quick else 600, seed=args.seed,
    )
    _dump(out / "probe_layer_sweep.json", probe)
    plot_probe_by_layer(probe, out / "probe_accuracy_by_layer.png")

    print("[v2] ablation on TEST")
    ablation = run_ablation(
        model, tokenizer, registry, test,
        layers=layers, seed=args.seed,
        max_examples=len(test),
    )
    _dump(out / "ablation.json", ablation)
    plot_ablation(ablation, out / "ablation_delta_acc_by_layer.png")

    print("[v2] patching on TEST pairs")
    patching = run_activation_patching(
        model, tokenizer, pairs_test, layers=layers, max_pairs=len(pairs_test)
    )
    # compact pairs for disk
    compact = {
        "n_pairs": patching["n_pairs"],
        "layers": patching["layers"],
        "pairs": [
            {
                "pair_id": p["pair_id"],
                "ld_clean": p["ld_clean"],
                "ld_corrupt": p["ld_corrupt"],
                "recovery_by_layer": {
                    k: v["recovery"] for k, v in p["layers"].items()
                },
            }
            for p in patching["pairs"]
        ],
    }
    _dump(out / "patching.json", compact)
    plot_patching_recovery(patching, out / "patching_recovery_by_layer.png")

    print("[v2] steering DEV selection")
    steer_layers = [L for L in list(range(10, 28, 2)) + [27] if L < n_blocks]
    if args.quick:
        steer_layers = [L for L in [16, 20, 24, 26] if L < n_blocks]
        alphas = [0.0, 0.25, 0.5, 1.0, 2.0]
    else:
        alphas = ALPHAS_DEFAULT

    selection = select_steering_on_dev(
        model, tokenizer, registry, dev, train, pairs_dev,
        layers=steer_layers, alphas=alphas, seed=args.seed, coherence_min=0.9,
    )
    # drop huge vector lists from top grid for JSON size
    sel_out = {
        "target_tool": selection["target_tool"],
        "away_tool": selection["away_tool"],
        "target_agent": selection["target_agent"],
        "norms": selection["norms"],
        "grid_size": selection["grid_size"],
        "best": {
            k: v for k, v in (selection["best"] or {}).items()
            if k != "vectors_at_layer"
        },
        "grid_top": selection["grid_top"],
    }
    _dump(out / "steering_dev_selection.json", sel_out)

    print("[v2] steering TEST (chosen config once + alpha curves)")
    test_steer = run_steering_test(
        model, tokenizer, registry, test, train, pairs_dev, selection, seed=args.seed
    )
    _dump(out / "steering_test.json", test_steer)
    plot_steering_v2(test_steer, out)

    # Headline
    best_patch_l, best_rec = None, -1e9
    for L, v in patching["layers"].items():
        m = v["recovery"]["mean"]
        if m == m and m > best_rec:
            best_rec, best_patch_l = m, L
    abl_ref = ablation["layers"].get("24") or ablation["layers"][str(layers[-1])]
    chosen = test_steer.get("test_chosen", {})
    cfg = test_steer.get("chosen_config", {})
    rand_at = None
    for r in test_steer.get("curves", {}).get("random_control", []):
        if abs(r["alpha"] - cfg.get("alpha", -1)) < 1e-9:
            rand_at = r
            break

    summary = [
        {
            "experiment": "baseline",
            "metric": "tool_choice_accuracy",
            "value": baseline["accuracy"],
            "ci_low": baseline["accuracy_ci"]["ci_low"],
            "ci_high": baseline["accuracy_ci"]["ci_high"],
            "control_value": "",
            "notes": f"n={baseline['n']} hard TEST",
        },
        {
            "experiment": "ablation",
            "metric": "zero_delta_acc@L24_or_ref",
            "value": abl_ref["zero"]["delta_acc"],
            "control_value": abl_ref["random_control"]["delta_acc"],
            "notes": f"zero flip={abl_ref['zero']['flip_rate']}; random flip={abl_ref['random_control']['flip_rate']}",
        },
        {
            "experiment": "patching",
            "metric": "best_layer_recovery",
            "value": best_rec,
            "ci_low": patching["layers"][str(best_patch_l)]["recovery"]["ci_low"],
            "ci_high": patching["layers"][str(best_patch_l)]["recovery"]["ci_high"],
            "notes": f"layer={best_patch_l}; n_pairs={patching['n_pairs']}",
        },
        {
            "experiment": "steering",
            "metric": "toward_target_TEST",
            "value": chosen.get("toward_target_rate"),
            "ci_low": (chosen.get("toward_target_ci") or {}).get("ci_low"),
            "ci_high": (chosen.get("toward_target_ci") or {}).get("ci_high"),
            "control_value": (rand_at or {}).get("toward_target_rate"),
            "notes": (
                f"cfg={cfg.get('vector')} L{cfg.get('layer')} alpha={cfg.get('alpha')}; "
                f"coherent={chosen.get('coherent_rate')}; "
                f"ld_shift={chosen.get('ld_shift_mean')}"
            ),
        },
    ]
    _dump(out / "headline_summary.json", summary)
    with (out / "headline_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "experiment", "metric", "value", "ci_low", "ci_high",
                "control_value", "notes",
            ],
        )
        w.writeheader()
        for row in summary:
            w.writerow(row)

    meta = {
        "model": args.model,
        "dtype": "bfloat16",
        "seed": args.seed,
        "layers": layers,
        "n_test": len(test),
        "n_dev": len(dev),
        "n_pairs_test": len(pairs_test),
        "elapsed_sec": time.time() - t0,
        "sanity_ok": sanity["all_ok"],
        "chosen_steering": cfg,
    }
    _dump(out / "run_meta.json", meta)
    print(f"[v2] done in {meta['elapsed_sec']:.1f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
