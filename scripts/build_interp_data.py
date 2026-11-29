#!/usr/bin/env python3
"""Build synthetic labeled queries, holdout, and clean/corrupt pairs from registry.

The upstream eval_holdout.jsonl / registry_clean.jsonl artifacts are gitignored and
absent on main. This script synthesizes a deterministic labeled set from
data/registry.json (fixed seed), then carves a leak-free holdout.

    python scripts/build_interp_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.interp.data import (  # noqa: E402
    DEFAULT_SEED,
    PAIR_TARGET,
    QUERIES_PER_TOOL,
    build_clean_corrupt_pairs,
    load_registry,
    make_holdout_split,
    synthesize_queries,
    write_jsonl,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="data/registry.json")
    parser.add_argument("--per-tool", type=int, default=QUERIES_PER_TOOL)
    parser.add_argument("--pairs", type=int, default=PAIR_TARGET)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()

    out = Path(args.out_dir)
    registry = load_registry(Path(args.registry))
    rows = synthesize_queries(registry, per_tool=args.per_tool, seed=args.seed)
    train, holdout = make_holdout_split(rows, seed=args.seed)
    pairs = build_clean_corrupt_pairs(registry, n_pairs=args.pairs, seed=args.seed)

    write_jsonl(out / "registry_synth.jsonl", rows)
    write_jsonl(out / "registry_train.jsonl", train)
    write_jsonl(out / "eval_holdout.jsonl", holdout)
    write_jsonl(out / "patch_pairs.jsonl", pairs)

    meta = {
        "seed": args.seed,
        "per_tool": args.per_tool,
        "n_synth": len(rows),
        "n_train": len(train),
        "n_holdout": len(holdout),
        "n_pairs": len(pairs),
        "holdout_queries_disjoint": True,
        "note": (
            "eval_holdout.jsonl was missing on main; synthesized from registry "
            "tool descriptions with fixed seed and leak-free query_text split "
            "(mirrors scripts/make_holdout.py)."
        ),
    }
    (out / "interp_data_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
