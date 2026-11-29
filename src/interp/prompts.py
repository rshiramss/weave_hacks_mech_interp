"""Tool-choice prompts and token-level scoring helpers."""

from __future__ import annotations

import re
from typing import Any

import torch

TOOL_CHOICE_SYSTEM = (
    "You are a SOC triage router. Given an analyst request and a shortlist of "
    "tools, reply with ONLY the tool_id of the single best tool. No explanation."
)


def build_tool_choice_prompt(
    query_text: str,
    candidates: list[dict[str, str]],
    *,
    include_descriptions: bool = False,
) -> str:
    """Build a raw (no chat template) forced-choice prompt ending at tool answer.

    By default lists ``tool_id`` + short name only (no descriptions) so the catalog
    itself does not restate the gold capability. Set ``include_descriptions=True``
    for the v1 leaky format.
    """
    lines = [
        TOOL_CHOICE_SYSTEM,
        "",
        f"Request: {query_text}",
        "",
        "Tools:",
    ]
    for c in candidates:
        if include_descriptions and c.get("description"):
            lines.append(f"- {c['tool_id']}: {c['name']} — {c['description']}")
        else:
            lines.append(f"- {c['tool_id']}: {c.get('name', c['tool_id'])}")
    lines.append("")
    lines.append("tool_id:")
    return "\n".join(lines)


def build_binary_choice_prompt(
    query_text: str,
    tool_a: dict[str, str],
    tool_b: dict[str, str],
) -> str:
    return build_tool_choice_prompt(query_text, [tool_a, tool_b])


_TOOL_ID_RE = re.compile(r"[a-z][a-z0-9_]{2,64}")


def parse_tool_id(text: str, valid: set[str] | None = None) -> str | None:
    """Extract a tool_id from model output; optionally constrain to ``valid``."""
    text = text.strip().strip("`\"'")
    # Prefer exact line / first token-ish match
    first = text.split()[0] if text.split() else ""
    first = first.strip(",.;:")
    if valid and first in valid:
        return first
    if not valid and _TOOL_ID_RE.fullmatch(first):
        return first
    if valid:
        for tid in sorted(valid, key=len, reverse=True):
            if tid in text:
                return tid
    m = _TOOL_ID_RE.search(text)
    return m.group(0) if m else None


@torch.no_grad()
def tool_sequence_logprob(
    model,
    tokenizer,
    prompt: str,
    tool_id: str,
) -> float:
    """Mean log-prob of teacher-forced ``tool_id`` tokens after ``prompt``."""
    device = next(model.parameters()).device
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    # Leading space helps BPE continuity for many tokenizers
    cont = " " + tool_id
    cont_ids = tokenizer(cont, return_tensors="pt", add_special_tokens=False)
    input_ids = torch.cat([prompt_ids["input_ids"], cont_ids["input_ids"]], dim=1).to(device)
    attn = torch.ones_like(input_ids)
    out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
    logits = out.logits[0]  # [seq, vocab]
    prompt_len = prompt_ids["input_ids"].shape[1]
    target = cont_ids["input_ids"][0].to(device)
    # Predict token t from position t-1
    log_probs = []
    for i, tok in enumerate(target):
        pos = prompt_len + i - 1
        if pos < 0:
            continue
        lp = torch.log_softmax(logits[pos].float(), dim=-1)[tok]
        log_probs.append(lp)
    if not log_probs:
        return float("-inf")
    return float(torch.stack(log_probs).mean().item())


def prompt_last_index(tokenizer, prompt: str) -> int:
    """Absolute index of the last prompt token (for hooks during teacher forcing)."""
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"]
    return int(ids.shape[1] - 1)


@torch.no_grad()
def logit_diff(
    model,
    tokenizer,
    prompt: str,
    clean_tool: str,
    corrupt_tool: str,
) -> float:
    """logp(clean_tool) - logp(corrupt_tool) under teacher forcing."""
    return tool_sequence_logprob(model, tokenizer, prompt, clean_tool) - tool_sequence_logprob(
        model, tokenizer, prompt, corrupt_tool
    )


@torch.no_grad()
def greedy_tool_choice(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 24,
    valid: set[str] | None = None,
) -> tuple[str | None, str]:
    """Greedy-generate a short continuation and parse a tool_id."""
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad,
    )
    gen = out[0, inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(gen, skip_special_tokens=True)
    return parse_tool_id(text, valid), text


@torch.no_grad()
def choose_tool_by_logprob(
    model,
    tokenizer,
    prompt: str,
    candidates: list[str],
) -> tuple[str | None, dict[str, float]]:
    """Pick the candidate with highest mean teacher-forced log-prob (fast, deterministic)."""
    scores = {
        tid: tool_sequence_logprob(model, tokenizer, prompt, tid) for tid in candidates
    }
    if not scores:
        return None, {}
    best = max(scores, key=scores.get)
    return best, scores


def registry_tool_entry(registry: dict[str, Any], tool_id: str) -> dict[str, str]:
    for t in registry["tools"]:
        if t["tool_id"] == tool_id:
            return {
                "tool_id": t["tool_id"],
                "name": t["name"],
                "description": t["description"],
                "agent_id": t["agent_id"],
            }
    raise KeyError(tool_id)
