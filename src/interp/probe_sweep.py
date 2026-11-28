"""Reproduce linear-probe accuracy by layer (tool + agent) on holdout."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from src.interp.model_utils import capture_residual
from src.probes.extract_h import compute_h


def _recall_at_k(proba: np.ndarray, classes: np.ndarray, gold: list[str], k: int) -> float:
    topk = np.argsort(-proba, axis=1)[:, :k]
    hits = sum(gold[i] in classes[topk[i]] for i in range(len(gold)))
    return hits / max(1, len(gold))


@torch.no_grad()
def run_probe_layer_sweep(
    model,
    tokenizer,
    train_rows: list[dict],
    holdout_rows: list[dict],
    *,
    layers: list[int],
    max_train: int = 800,
    seed: int = 1337,
) -> dict[str, Any]:
    """Train LogReg probes per layer on train split; evaluate on holdout.

    Uses the same last-token residual capture as production probes.
    """
    rng = np.random.default_rng(seed)
    if len(train_rows) > max_train:
        idx = rng.choice(len(train_rows), size=max_train, replace=False)
        train_rows = [train_rows[i] for i in idx]

    train_texts = [r["query_text"] for r in train_rows]
    hold_texts = [r["query_text"] for r in holdout_rows]
    train_tools = [r["tool_id"] for r in train_rows]
    hold_tools = [r["tool_id"] for r in holdout_rows]
    train_agents = [r["agent_id"] for r in train_rows]
    hold_agents = [r["agent_id"] for r in holdout_rows]

    # Also report baseline generative accuracy separately in runner; here probes only.
    results = {"layers": {}, "n_train": len(train_rows), "n_holdout": len(holdout_rows)}

    train_acts = capture_residual(model, tokenizer, train_texts, layers=layers)
    hold_acts = capture_residual(model, tokenizer, hold_texts, layers=layers)

    for L in tqdm(layers, desc="probe_sweep"):
        x_tr = train_acts[L].numpy()
        x_te = hold_acts[L].numpy()
        agent_clf = LogisticRegression(max_iter=2000, C=1.0)
        tool_clf = LogisticRegression(max_iter=2000, C=0.1)
        agent_clf.fit(x_tr, train_agents)
        tool_clf.fit(x_tr, train_tools)
        agent_proba = agent_clf.predict_proba(x_te)
        tool_proba = tool_clf.predict_proba(x_te)
        results["layers"][str(L)] = {
            "agent_top1": _recall_at_k(agent_proba, agent_clf.classes_, hold_agents, 1),
            "agent_recall_at_2": _recall_at_k(
                agent_proba, agent_clf.classes_, hold_agents, 2
            ),
            "tool_top1": _recall_at_k(tool_proba, tool_clf.classes_, hold_tools, 1),
            "tool_recall_at_5": _recall_at_k(
                tool_proba, tool_clf.classes_, hold_tools, 5
            ),
        }

    return results


def extract_h_local(model, tokenizer, texts: list[str], layer: int) -> np.ndarray:
    """Parity helper wrapping compute_h for a single layer override."""
    # compute_h uses a fixed LAYER default; temporarily monkey via argument
    return compute_h(model, tokenizer, texts, layer=layer)
