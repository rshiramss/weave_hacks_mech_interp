#!/usr/bin/env python3
"""End-to-end mechanistic interpretability verification on Qwen2.5-7B-Instruct.

Runs: baseline + probe layer sweep, ablation, activation patching, steering.
Writes JSON/CSV + figures under results/interp/.

    python scripts/run_interp_experiments.py
    python scripts/run_interp_experiments.py --model Qwen/Qwen2.5-0.5B-Instruct --quick
"""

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

from src.interp.ablation import candidates_for_row, run_ablation  # noqa: E402
from src.interp.data import load_jsonl, load_registry  # noqa: E402
from src.interp.metrics import bootstrap_ci  # noqa: E402
from src.interp.model_utils import load_model  # noqa: E402
from src.interp.patching import run_activation_patching  # noqa: E402
from src.interp.plotting import write_all_plots  # noqa: E402
from src.interp.probe_sweep import run_probe_layer_sweep  # noqa: E402
from src.interp.prompts import build_tool_choice_prompt, choose_tool_by_logprob  # noqa: E402
from src.interp.steering import run_steering  # noqa: E402
from src.probes.extract_h import MODEL_ID  # noqa: E402


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def baseline_tool_choice(model, tokenizer, registry, holdout) -> dict:
    preds, golds = [], []
    for row in holdout:
        cands = candidates_for_row(registry, row)
        prompt = build_tool_choice_prompt(row["query_text"], cands)
        valid = {c["tool_id"] for c in cands}
        pred, _ = choose_tool_by_logprob(model, tokenizer, prompt, sorted(valid))
        preds.append(pred)
        golds.append(row["tool_id"])
    correct = [float(p == g) for p, g in zip(preds, golds)]
    return {
        "accuracy": float(sum(correct) / max(1, len(correct))),
        "accuracy_ci": bootstrap_ci(correct),
        "n": len(holdout),
        "preds": preds,
        "golds": golds,
    }


def pick_best_layer(probe_results: dict) -> int:
    best_l, best_v = 0, -1.0
    for k, v in probe_results["layers"].items():
        score = v["tool_recall_at_5"]
        if score >= best_v:
            best_v = score
            best_l = int(k)
    return best_l


def write_summary_csv(out_dir: Path, summary: dict) -> None:
    path = out_dir / "headline_summary.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "metric", "value", "ci_low", "ci_high", "control_value", "notes"])
        for row in summary:
            w.writerow([
                row.get("experiment"),
                row.get("metric"),
                row.get("value"),
                row.get("ci_low", ""),
                row.get("ci_high", ""),
                row.get("control_value", ""),
                row.get("notes", ""),
            ])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--layers", default="0,4,8,12,16,20,24,27")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out-dir", default="results/interp")
    parser.add_argument("--quick", action="store_true",
                        help="Fewer examples for smoke runs")
    parser.add_argument("--skip-download-check", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in args.layers.split(",") if x.strip()]

    registry = load_registry(ROOT / "data" / "registry.json")
    holdout = load_jsonl(ROOT / "data" / "eval_holdout.jsonl")
    train = load_jsonl(ROOT / "data" / "registry_train.jsonl")
    pairs = load_jsonl(ROOT / "data" / "patch_pairs.jsonl")

    n_hold = 20 if args.quick else len(holdout)
    n_pairs = 24 if args.quick else len(pairs)
    n_abl = 16 if args.quick else len(holdout)
    n_steer = 16 if args.quick else len(holdout)
    max_train = 200 if args.quick else 800

    # Cap layers for tiny models that have fewer blocks
    t0 = time.time()
    print(f"[interp] loading {args.model} (bf16, cuda)...")
    model, tokenizer = load_model(args.model, dtype=torch.bfloat16, device="cuda")
    n_blocks = len(model.model.layers)
    layers = [L for L in layers if L < n_blocks]
    if not layers:
        layers = list(range(0, n_blocks, max(1, n_blocks // 7)))
    print(f"[interp] layers={layers}  n_blocks={n_blocks}")

    meta = {
        "model": args.model,
        "dtype": "bfloat16",
        "quantization": None,
        "seed": args.seed,
        "layers": layers,
        "n_holdout": len(holdout),
        "n_pairs": len(pairs),
        "device": str(next(model.parameters()).device),
        "cuda": torch.cuda.is_available(),
        "started_unix": t0,
    }
    _dump(out_dir / "run_meta.json", meta)

    print("[interp] 0. baseline tool-choice + probe layer sweep")
    baseline = baseline_tool_choice(model, tokenizer, registry, holdout[:n_hold])
    _dump(out_dir / "baseline_tool_choice.json", baseline)
    probe = run_probe_layer_sweep(
        model, tokenizer, train, holdout[:n_hold],
        layers=layers, max_train=max_train, seed=args.seed,
    )
    _dump(out_dir / "probe_layer_sweep.json", probe)
    best_layer = pick_best_layer(probe)
    print(f"[interp] best probe layer={best_layer}")

    print("[interp] 1. ablation")
    ablation = run_ablation(
        model, tokenizer, registry, holdout,
        layers=layers, seed=args.seed, max_examples=n_abl,
    )
    _dump(out_dir / "ablation.json", ablation)

    print("[interp] 2. activation patching")
    patching = run_activation_patching(
        model, tokenizer, pairs, layers=layers, max_pairs=n_pairs,
    )
    _dump(out_dir / "patching.json", patching)

    print("[interp] 3. steering")
    # Steer at best probe layer and layer 24 if present
    steer_layer = best_layer if best_layer in layers else layers[-1]
    if 24 in layers:
        steer_layer = 24
    steering = run_steering(
        model, tokenizer, registry, holdout, train,
        layer=steer_layer, seed=args.seed, max_examples=n_steer,
        max_train_for_vector=200 if args.quick else 400,
    )
    _dump(out_dir / "steering.json", steering)

    write_all_plots(out_dir)

    # Headline summary rows
    summary = [
        {
            "experiment": "baseline",
            "metric": "tool_choice_accuracy",
            "value": baseline["accuracy"],
            "ci_low": baseline["accuracy_ci"]["ci_low"],
            "ci_high": baseline["accuracy_ci"]["ci_high"],
            "notes": f"n={baseline['n']}",
        },
        {
            "experiment": "probe_sweep",
            "metric": f"tool_recall@5_layer_{best_layer}",
            "value": probe["layers"][str(best_layer)]["tool_recall_at_5"],
            "notes": "best layer by tool recall@5",
        },
    ]
    # Ablation: peak |delta| for zero vs random at best_layer
    abl_L = ablation["layers"].get(str(steer_layer)) or ablation["layers"][str(layers[-1])]
    summary.append({
        "experiment": "ablation",
        "metric": "zero_delta_acc",
        "value": abl_L["zero"]["delta_acc"],
        "ci_low": abl_L["zero"]["accuracy_ci"]["ci_low"],
        "ci_high": abl_L["zero"]["accuracy_ci"]["ci_high"],
        "control_value": abl_L["random_control"]["delta_acc"],
        "notes": f"layer={steer_layer}; control=random direction",
    })
    summary.append({
        "experiment": "ablation",
        "metric": "zero_flip_rate",
        "value": abl_L["zero"]["flip_rate"],
        "control_value": abl_L["random_control"]["flip_rate"],
        "notes": f"layer={steer_layer}",
    })

    # Patching: best recovery layer
    best_rec_l, best_rec = layers[0], -1e9
    for L in layers:
        m = patching["layers"][str(L)]["recovery"]["mean"]
        if m == m and m > best_rec:
            best_rec, best_rec_l = m, L
    rec = patching["layers"][str(best_rec_l)]["recovery"]
    summary.append({
        "experiment": "patching",
        "metric": "best_layer_recovery",
        "value": rec["mean"],
        "ci_low": rec["ci_low"],
        "ci_high": rec["ci_high"],
        "notes": f"layer={best_rec_l}; n_pairs={patching['n_pairs']}",
    })

    # Steering at scale 8
    for vname in ("probe_weight", "diff_means", "random_control"):
        rows = {r["scale"]: r for r in steering["vectors"][vname]}
        r8 = rows.get(8.0) or rows.get(8) or list(rows.values())[-1]
        summary.append({
            "experiment": "steering",
            "metric": f"{vname}_toward_target@scale8",
            "value": r8["toward_target_rate"],
            "ci_low": r8["toward_target_ci"]["ci_low"],
            "ci_high": r8["toward_target_ci"]["ci_high"],
            "control_value": "",
            "notes": f"layer={steer_layer}; coherent={r8['coherent_rate']}",
        })

    _dump(out_dir / "headline_summary.json", summary)
    write_summary_csv(out_dir, summary)

    meta["finished_unix"] = time.time()
    meta["elapsed_sec"] = meta["finished_unix"] - t0
    meta["best_probe_layer"] = best_layer
    meta["steer_layer"] = steer_layer
    _dump(out_dir / "run_meta.json", meta)
    print(f"[interp] done in {meta['elapsed_sec']:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
