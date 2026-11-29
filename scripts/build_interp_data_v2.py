#!/usr/bin/env python3
"""Build harder DEV/TEST splits without tool-description paraphrase leak."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.interp.data import load_registry  # noqa: E402
from src.interp.data_v2 import (  # noqa: E402
    DEFAULT_SEED,
    build_hard_pairs,
    split_dev_test,
    synthesize_hard_queries,
    write_jsonl,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="data/registry.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--per-scenario", type=int, default=12)
    parser.add_argument("--n-test", type=int, default=160)
    parser.add_argument("--n-dev", type=int, default=120)
    parser.add_argument("--n-pairs-test", type=int, default=160)
    parser.add_argument("--n-pairs-dev", type=int, default=80)
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()

    out = Path(args.out_dir)
    registry = load_registry(Path(args.registry))
    rows = synthesize_hard_queries(
        registry, per_scenario=args.per_scenario, seed=args.seed
    )
    train, dev, test = split_dev_test(
        rows, seed=args.seed, n_test=args.n_test, n_dev=args.n_dev
    )
    test_fams = {r["family"] for r in test}
    dev_fams = {r["family"] for r in dev}
    pairs_test = build_hard_pairs(
        registry, n_pairs=args.n_pairs_test, seed=args.seed, allowed_families=test_fams
    )
    pairs_dev = build_hard_pairs(
        registry,
        n_pairs=args.n_pairs_dev,
        seed=args.seed + 1,
        allowed_families=dev_fams,
    )

    write_jsonl(out / "eval_train_v2.jsonl", train)
    write_jsonl(out / "eval_dev_v2.jsonl", dev)
    write_jsonl(out / "eval_test_v2.jsonl", test)
    write_jsonl(out / "patch_pairs_test_v2.jsonl", pairs_test)
    write_jsonl(out / "patch_pairs_dev_v2.jsonl", pairs_dev)

    meta = {
        "seed": args.seed,
        "n_synth": len(rows),
        "n_train": len(train),
        "n_dev": len(dev),
        "n_test": len(test),
        "n_pairs_test": len(pairs_test),
        "n_pairs_dev": len(pairs_dev),
        "dev_families": sorted(dev_fams),
        "test_families": sorted(test_fams),
        "family_disjoint": test_fams.isdisjoint(dev_fams),
        "note": (
            "v2 hard scenarios: natural requests without paraphrasing tool "
            "descriptions; DEV/TEST split by scenario family (no template overlap)."
        ),
    }
    (out / "interp_data_meta_v2.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    if len(test) < 150 or len(pairs_test) < 150:
        print("WARNING: TEST size below target 150", file=sys.stderr)
        return 1
    if not meta["family_disjoint"]:
        print("ERROR: DEV/TEST family overlap", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
