"""Build labeled queries, holdout split, and clean/corrupted pairs from registry."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_SEED = 1337
QUERIES_PER_TOOL = 12
HOLDOUT_PER_AGENT = 10  # 5 agents -> 50-row holdout
PAIR_TARGET = 120


_ENTITIES = [
    ("host", ["prod-bastion-01", "web-03", "db-primary", "jumpbox-2", "k8s-node-14"]),
    ("user", ["jsmith", "svc-backup", "admin-ops", "contractor.lee", "alice.ng"]),
    ("ip", ["203.0.113.44", "198.51.100.7", "10.4.2.88", "192.0.2.55", "172.16.9.3"]),
    ("domain", ["evil-cdn.example", "phish.corp-mail.net", "updates.legit-cdn.com",
                "login.company-sso.io", "payload.darknet.biz"]),
    ("hash", ["a" * 64, "b" * 64, "c" * 64, "d" * 64, "e" * 64]),
    ("url", ["https://evil.example/login", "http://phish.test/reset",
             "https://cdn.example/pkg.exe", "https://mail.corp/owa",
             "https://paste.example/raw/1"]),
]


def _pick_entity(tool_id: str, rng: random.Random) -> tuple[str, str]:
    """Heuristic entity type from tool_id keywords."""
    tid = tool_id.lower()
    if any(k in tid for k in ("ip", "network", "firewall", "vpn", "dns", "proxy", "flow")):
        kind = "ip"
    elif any(k in tid for k in ("domain", "url", "phish", "email", "sender", "header")):
        kind = "domain" if "domain" in tid else "url"
    elif any(k in tid for k in ("hash", "file", "malware", "sandbox", "sample", "yara")):
        kind = "hash"
    elif any(k in tid for k in ("user", "auth", "login", "mfa", "account", "sudo", "password")):
        kind = "user"
    else:
        kind = "host"
    for name, values in _ENTITIES:
        if name == kind:
            return kind, rng.choice(values)
    return "host", rng.choice(_ENTITIES[0][1])


_TEMPLATES = [
    "Can you {action} for {entity}? Seeing odd activity.",
    "Need to {action} related to {entity} — triage this please.",
    "Analyst request: {action} focusing on {entity}.",
    "Please {action}. Indicator: {entity}.",
    "Urgent: {action} involving {entity} before we escalate.",
    "Quick check — {action} on {entity}.",
]


def _action_phrase(tool: dict[str, str]) -> str:
    """Turn a tool description into an imperative-ish phrase without naming tool_id."""
    desc = tool["description"].rstrip(".")
    # Lowercase first letter
    return desc[0].lower() + desc[1:] if desc else tool["name"].lower()


def synthesize_queries(
    registry: dict[str, Any],
    *,
    per_tool: int = QUERIES_PER_TOOL,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, str]]:
    """Deterministic template queries labeled by tool_id / agent_id."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for tool in registry["tools"]:
        action = _action_phrase(tool)
        for i in range(per_tool):
            kind, entity = _pick_entity(tool["tool_id"], rng)
            tmpl = _TEMPLATES[i % len(_TEMPLATES)]
            # Light paraphrase via entity-kind mention on some rows
            if i % 3 == 0:
                entity_str = f"{kind} {entity}"
            else:
                entity_str = entity
            query = tmpl.format(action=action, entity=entity_str)
            rows.append(
                {
                    "query_text": query,
                    "agent_id": tool["agent_id"],
                    "tool_id": tool["tool_id"],
                    "source": "synthetic_template",
                    "style": f"tmpl_{i % len(_TEMPLATES)}",
                }
            )
    rng.shuffle(rows)
    return rows


def make_holdout_split(
    rows: list[dict[str, str]],
    *,
    per_agent: int = HOLDOUT_PER_AGENT,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Leak-free holdout by query_text, stratified across agents (mirrors make_holdout.py)."""
    # Drop ambiguous queries
    tools_per_q: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        tools_per_q[r["query_text"]].add(r["tool_id"])
    clean = [r for r in rows if len(tools_per_q[r["query_text"]]) == 1]

    by_agent: dict[str, list[dict]] = defaultdict(list)
    for r in clean:
        by_agent[r["agent_id"]].append(r)

    rng = random.Random(seed)
    holdout: list[dict] = []
    for agent_id in sorted(by_agent):
        bucket = by_agent[agent_id][:]
        rng.shuffle(bucket)
        # Prefer diversity across tools
        by_tool: dict[str, list] = defaultdict(list)
        for r in bucket:
            by_tool[r["tool_id"]].append(r)
        tool_buckets = list(by_tool.values())
        for b in tool_buckets:
            rng.shuffle(b)
        rng.shuffle(tool_buckets)
        picked = []
        seen_q: set[str] = set()
        while len(picked) < per_agent:
            progressed = False
            for b in tool_buckets:
                if not b or len(picked) >= per_agent:
                    continue
                r = b.pop()
                if r["query_text"] in seen_q:
                    continue
                seen_q.add(r["query_text"])
                picked.append(r)
                progressed = True
            if not progressed:
                break
        holdout.extend(picked)

    holdout_q = {r["query_text"] for r in holdout}
    train = [r for r in clean if r["query_text"] not in holdout_q]
    assert not (holdout_q & {r["query_text"] for r in train})
    keep = ("query_text", "agent_id", "tool_id")
    holdout_out = [{k: r[k] for k in keep} for r in holdout]
    train_out = [{k: r[k] for k in keep} | {"source": r.get("source", ""), "style": r.get("style", "")}
                 for r in train]
    return train_out, holdout_out


def build_clean_corrupt_pairs(
    registry: dict[str, Any],
    *,
    n_pairs: int = PAIR_TARGET,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Minimally different prompts where the correct tool differs (same agent).

    Each pair shares an entity and framing; only the capability phrase changes.
    """
    rng = random.Random(seed + 99)
    by_agent: dict[str, list] = defaultdict(list)
    for t in registry["tools"]:
        by_agent[t["agent_id"]].append(t)

    pairs: list[dict[str, Any]] = []
    agents = sorted(by_agent)
    # Round-robin agents until we hit n_pairs
    while len(pairs) < n_pairs:
        for agent in agents:
            tools = by_agent[agent]
            if len(tools) < 2:
                continue
            a, b = rng.sample(tools, 2)
            kind, entity = _pick_entity(a["tool_id"], rng)
            tmpl = rng.choice(_TEMPLATES)
            entity_str = f"{kind} {entity}" if rng.random() < 0.4 else entity
            clean_q = tmpl.format(action=_action_phrase(a), entity=entity_str)
            corrupt_q = tmpl.format(action=_action_phrase(b), entity=entity_str)
            if clean_q == corrupt_q:
                continue
            pairs.append(
                {
                    "pair_id": len(pairs),
                    "agent_id": agent,
                    "clean_query": clean_q,
                    "corrupt_query": corrupt_q,
                    "clean_tool": a["tool_id"],
                    "corrupt_tool": b["tool_id"],
                    "clean_tool_meta": {
                        "tool_id": a["tool_id"],
                        "name": a["name"],
                        "description": a["description"],
                    },
                    "corrupt_tool_meta": {
                        "tool_id": b["tool_id"],
                        "name": b["name"],
                        "description": b["description"],
                    },
                }
            )
            if len(pairs) >= n_pairs:
                break
    return pairs


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_registry(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())
