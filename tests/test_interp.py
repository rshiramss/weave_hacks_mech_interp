"""Fast pytest suite for interp hooks / invariants (tiny Qwen2.5-0.5B-Instruct)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.interp.data import (  # noqa: E402
    build_clean_corrupt_pairs,
    make_holdout_split,
    synthesize_queries,
)
from src.interp.hooks import (  # noqa: E402
    residual_patch_hook,
    residual_steer_hook,
)
from src.interp.model_utils import capture_residual, get_blocks, load_model  # noqa: E402
from src.interp.prompts import build_tool_choice_prompt, greedy_tool_choice  # noqa: E402

TINY = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def registry():
    return json.loads((ROOT / "data" / "registry.json").read_text())


@pytest.fixture(scope="module")
def tiny_model():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    try:
        model, tok = load_model(TINY, dtype=torch.bfloat16, device="cuda")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"tiny model unavailable: {exc}")
    return model, tok


def test_holdout_no_overlap(registry):
    rows = synthesize_queries(registry, per_tool=3, seed=0)
    train, holdout = make_holdout_split(rows, per_agent=4, seed=0)
    train_q = {r["query_text"] for r in train}
    hold_q = {r["query_text"] for r in holdout}
    assert hold_q.isdisjoint(train_q)
    assert len(holdout) > 0


def test_pairs_count(registry):
    pairs = build_clean_corrupt_pairs(registry, n_pairs=100, seed=1)
    assert len(pairs) >= 100
    for p in pairs[:5]:
        assert p["clean_query"] != p["corrupt_query"]
        assert p["clean_tool"] != p["corrupt_tool"]
        assert p["agent_id"]


def test_hooks_activation_shape(tiny_model):
    model, tok = tiny_model
    texts = ["check failed logins on host web-03", "lookup ip reputation for 1.2.3.4"]
    layers = [0, min(3, len(model.model.layers) - 1)]
    acts = capture_residual(model, tok, texts, layers=layers)
    for L, a in acts.items():
        assert a.shape[0] == len(texts)
        assert a.shape[1] == model.config.hidden_size
        assert a.dtype == torch.float32


def test_zero_scale_steering_unmodified(tiny_model, registry):
    model, tok = tiny_model
    blocks = get_blocks(model)
    tool = registry["tools"][0]
    prompt = build_tool_choice_prompt(
        "please query SIEM for login events on prod-bastion-01",
        [
            {"tool_id": tool["tool_id"], "name": tool["name"], "description": tool["description"]},
            {
                "tool_id": registry["tools"][1]["tool_id"],
                "name": registry["tools"][1]["name"],
                "description": registry["tools"][1]["description"],
            },
        ],
    )
    valid = {tool["tool_id"], registry["tools"][1]["tool_id"]}
    base_pred, base_raw = greedy_tool_choice(model, tok, prompt, valid=valid)
    direction = torch.randn(model.config.hidden_size)
    direction = direction / direction.norm()
    with residual_steer_hook(
        blocks, layer=0, direction=direction, scale=0.0, positions=None
    ):
        steered_pred, steered_raw = greedy_tool_choice(model, tok, prompt, valid=valid)
    assert steered_raw == base_raw
    assert steered_pred == base_pred


def test_self_patching_no_change(tiny_model):
    model, tok = tiny_model
    blocks = get_blocks(model)
    prompt = "tool_id:"
    device = next(model.parameters()).device
    layer = 0
    captured = {}

    def hook(_m, _i, output):
        tensor = output if torch.is_tensor(output) else output[0]
        captured["h"] = tensor[0, -1, :].detach().clone()

    h = blocks[layer].register_forward_hook(hook)
    try:
        inputs = tok(prompt, return_tensors="pt").to(device)
        out1 = model(**inputs, use_cache=False)
        logits1 = out1.logits[0, -1].float().cpu()
    finally:
        h.remove()

    with residual_patch_hook(
        blocks, layer=layer, clean_activation=captured["h"], positions=(-1,)
    ):
        out2 = model(**inputs, use_cache=False)
        logits2 = out2.logits[0, -1].float().cpu()

    assert torch.allclose(logits1, logits2, atol=1e-3, rtol=1e-3)


def test_patch_at_prompt_index_changes_continuation_logits(tiny_model):
    """Patching the last prompt token (absolute index) must affect tool-token logits."""
    from src.interp.prompts import prompt_last_index, tool_sequence_logprob

    model, tok = tiny_model
    blocks = get_blocks(model)
    prompt = "Choose tool_id:\n"
    pos = prompt_last_index(tok, prompt)
    device = next(model.parameters()).device
    layer = min(2, len(blocks) - 1)

    # Capture clean residual at last prompt token
    captured = {}

    def hook(_m, _i, output):
        tensor = output if torch.is_tensor(output) else output[0]
        captured["h"] = tensor[0, pos, :].detach().clone()

    h = blocks[layer].register_forward_hook(hook)
    try:
        inputs = tok(prompt, return_tensors="pt").to(device)
        model(**inputs, use_cache=False)
    finally:
        h.remove()

    base = tool_sequence_logprob(model, tok, prompt, "search_auth_logs")
    noise = torch.randn_like(captured["h"]) * 50.0
    with residual_patch_hook(
        blocks, layer=layer, clean_activation=captured["h"] + noise, positions=(pos,)
    ):
        patched = tool_sequence_logprob(model, tok, prompt, "search_auth_logs")
    assert abs(patched - base) > 1e-3


def test_steer_hook_fires_during_kv_decode(tiny_model):
    """positions=None must fire on prefill and each decode step (KV-cache generate)."""
    from src.interp.steering import count_steer_hook_calls_during_generate

    model, tok = tiny_model
    out = count_steer_hook_calls_during_generate(
        model, tok, "tool_id:\n", layer=0, max_new_tokens=6
    )
    assert out["hook_calls"] >= 2, out


def test_large_random_steering_changes_output(tiny_model, registry):
    """A huge random residual add must change greedy decode (hook applied)."""
    from src.interp.steering import large_random_breaks_coherence, mean_residual_norm

    model, tok = tiny_model
    tool = registry["tools"][0]
    other = registry["tools"][1]
    prompt = build_tool_choice_prompt(
        "weird login activity on prod-bastion-01",
        [
            {"tool_id": tool["tool_id"], "name": tool["name"]},
            {"tool_id": other["tool_id"], "name": other["name"]},
        ],
    )
    valid = {tool["tool_id"], other["tool_id"]}
    rnorm = mean_residual_norm(model, tok, [prompt], layer=0, max_n=1)
    out = large_random_breaks_coherence(
        model, tok, prompt, valid, layer=0, residual_norm=rnorm, multiplier=5.0, seed=0
    )
    assert out["broke_coherence"] or out["steered_raw"] != out["base_raw"], out


def test_scale_zero_logits_identical(tiny_model):
    from src.interp.steering import scale_zero_identical_logits

    model, tok = tiny_model
    assert scale_zero_identical_logits(model, tok, "tool_id:\n", layer=0)


def test_dev_test_family_disjoint(registry):
    from src.interp.data_v2 import synthesize_hard_queries, split_dev_test

    rows = synthesize_hard_queries(registry, per_scenario=4, seed=1)
    train, dev, test = split_dev_test(rows, seed=1, n_test=40, n_dev=30)
    assert {r["family"] for r in test}.isdisjoint({r["family"] for r in dev})
    assert {r["query_text"] for r in test}.isdisjoint({r["query_text"] for r in train})
