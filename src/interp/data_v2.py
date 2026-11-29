"""Harder DEV/TEST data: natural scenarios without paraphrasing tool descriptions."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_SEED = 1337

# Scenario banks keyed by agent. Each scenario has a preferred gold tool but is
# intentionally ambiguous among same-agent tools (no description paraphrase).
# Template families are tagged so DEV/TEST never share a family.

_SCENARIOS: dict[str, list[dict[str, Any]]] = {
    "log_search": [
        {
            "family": "lockout",
            "gold_tools": ["search_failed_logins", "search_account_lockouts", "search_mfa_failures"],
            "text": "user {user} got locked out after a burst of attempts around {time}",
        },
        {
            "family": "odd_login",
            "gold_tools": ["search_successful_logins", "search_new_device_logins", "search_impossible_travel"],
            "text": "{user} signed in from somewhere that looks unusual for them tonight",
        },
        {
            "family": "vpn_issue",
            "gold_tools": ["search_vpn_logs", "search_auth_logs", "search_failed_logins"],
            "text": "VPN for {user} has been flaky all morning — need the relevant trail",
        },
        {
            "family": "host_noise",
            "gold_tools": ["summarize_host_activity", "search_process_logs", "correlate_by_host"],
            "text": "host {host} is noisy in the SIEM since {time}; what is it doing?",
        },
        {
            "family": "priv",
            "gold_tools": ["search_privileged_access", "search_sudo_logs", "search_service_account_usage"],
            "text": "someone used elevated rights on {host} after hours — pull the trail",
        },
        {
            "family": "timeline",
            "gold_tools": ["build_event_timeline", "export_siem_timeline", "correlate_by_session_id"],
            "text": "need a clean chronology for the {host} incident starting {time}",
        },
        {
            "family": "dns_weird",
            "gold_tools": ["search_dns_query_logs", "search_proxy_logs", "correlate_by_source_ip"],
            "text": "{host} keeps resolving odd names; start with whatever is logged",
        },
        {
            "family": "cloud_api",
            "gold_tools": ["search_cloudtrail_events", "search_kubernetes_audit", "search_off_hours_activity"],
            "text": "unexpected API activity in the cloud account tied to {user}",
        },
    ],
    "threat_intel": [
        {
            "family": "ip_check",
            "gold_tools": ["lookup_ip_reputation", "lookup_ip_asn", "lookup_ip_geolocation"],
            "text": "is {ip} something we should worry about?",
        },
        {
            "family": "domain_check",
            "gold_tools": ["lookup_domain_reputation", "lookup_whois_record", "lookup_domain_age"],
            "text": "analysts keep seeing {domain} — any known badness?",
        },
        {
            "family": "hash_check",
            "gold_tools": ["lookup_file_hash_reputation", "lookup_malware_family", "lookup_sandbox_intel"],
            "text": "got hash {hash} from an endpoint — verdict?",
        },
        {
            "family": "campaign",
            "gold_tools": ["lookup_threat_actor", "lookup_campaign_attribution", "map_to_mitre_attack"],
            "text": "this cluster of hits around {domain} feels like a named campaign",
        },
        {
            "family": "url_payload",
            "gold_tools": ["lookup_url_reputation", "lookup_domain_categorization", "check_blocklist_membership"],
            "text": "user clicked {url} — what do we know?",
        },
        {
            "family": "bulk_iocs",
            "gold_tools": ["enrich_ioc_bulk", "score_indicator_confidence", "summarize_threat_context"],
            "text": "batch of indicators from the {host} case need a quick reputation pass",
        },
    ],
    "malware_analysis": [
        {
            "family": "sandbox_file",
            "gold_tools": ["submit_file_to_sandbox", "get_sandbox_report", "scan_with_yara_rules"],
            "text": "dropped sample on {host}; hash {hash} — what does it do?",
        },
        {
            "family": "macro",
            "gold_tools": ["analyze_macro_code", "extract_embedded_files", "analyze_script_obfuscation"],
            "text": "office doc from email looks weaponized; hash {hash}",
        },
        {
            "family": "packer",
            "gold_tools": ["identify_packer", "unpack_packed_binary", "detect_anti_analysis"],
            "text": "binary {hash} looks packed / evasive — peel it back",
        },
        {
            "family": "url_detonate",
            "gold_tools": ["detonate_url_in_sandbox", "capture_network_iocs", "extract_c2_config"],
            "text": "want dynamic behavior for {url} without browsing it ourselves",
        },
        {
            "family": "attck_map",
            "gold_tools": ["map_sample_to_attack", "generate_detection_signature", "trace_api_calls"],
            "text": "map sample {hash} to techniques and a detection if possible",
        },
        {
            "family": "strings",
            "gold_tools": ["extract_file_strings", "extract_pe_metadata", "compute_file_hashes"],
            "text": "quick static look at {hash} before we spend sandbox time",
        },
    ],
    "network_analysis": [
        {
            "family": "beacon",
            "gold_tools": ["detect_beaconing_pattern", "query_netflow_records", "detect_c2_over_https"],
            "text": "{host} might be beaconing to {ip} — confirm from traffic",
        },
        {
            "family": "fw_deny",
            "gold_tools": ["analyze_firewall_deny_storm", "lookup_firewall_rule", "query_netflow_records"],
            "text": "firewall noise involving {ip} and {host} since this morning",
        },
        {
            "family": "dns_tunnel",
            "gold_tools": ["detect_dns_tunneling", "analyze_dns_query_volume", "detect_dga_domains"],
            "text": "suspicious DNS volume from {host}; could be tunneling",
        },
        {
            "family": "lateral",
            "gold_tools": ["detect_lateral_movement", "map_internal_connections", "analyze_rdp_connections"],
            "text": "possible east-west movement from {host} after the login alert",
        },
        {
            "family": "pcap",
            "gold_tools": ["inspect_pcap_capture", "extract_pcap_sessions", "extract_files_from_pcap"],
            "text": "have a pcap for the {ip} conversation — dig in",
        },
        {
            "family": "exfil",
            "gold_tools": ["detect_data_exfiltration", "detect_bandwidth_spike", "analyze_traffic_volume"],
            "text": "large outbound transfer from {host} looks like possible exfil",
        },
    ],
    "email_security": [
        {
            "family": "phish_report",
            "gold_tools": ["parse_email_headers", "lookup_sender_domain_reputation", "detect_credential_harvest_page"],
            "text": "user reported a suspicious mail from {domain} with link {url}",
        },
        {
            "family": "bec",
            "gold_tools": ["detect_invoice_fraud", "analyze_reply_to_mismatch", "detect_bec_pattern"],
            "text": "finance got a payment-change request that smells like BEC",
        },
        {
            "family": "spoof",
            "gold_tools": ["detect_sender_spoofing", "check_dmarc_alignment", "check_spf_result"],
            "text": "message claims to be from an exec but looks spoofed",
        },
        {
            "family": "attach",
            "gold_tools": ["extract_email_attachments", "detonate_email_attachment", "scan_attachment_for_malware"],
            "text": "need the attachment from the phish reported by {user}",
        },
        {
            "family": "campaign_mail",
            "gold_tools": ["count_campaign_recipients", "recall_delivered_email", "correlate_phishing_campaign"],
            "text": "how widely did the mail from {domain} land in the org?",
        },
        {
            "family": "dmarc",
            "gold_tools": ["check_dmarc_alignment", "check_dkim_signature", "analyze_return_path"],
            "text": "auth results on mail claiming {domain} look off",
        },
    ],
}

_USERS = ["jsmith", "svc-backup", "admin-ops", "contractor.lee", "alice.ng", "rpatel"]
_HOSTS = ["prod-bastion-01", "web-03", "db-primary", "jumpbox-2", "k8s-node-14", "laptop-42"]
_IPS = ["203.0.113.44", "198.51.100.7", "10.4.2.88", "192.0.2.55", "172.16.9.3"]
_DOMAINS = ["evil-cdn.example", "phish.corp-mail.net", "updates.legit-cdn.com", "login.company-sso.io"]
_URLS = ["https://evil.example/login", "http://phish.test/reset", "https://cdn.example/pkg.exe"]
_HASHES = ["a" * 64, "b" * 64, "c" * 64, "d" * 64]
_TIMES = ["02:14 UTC", "09:05", "last night", "the last 2 hours", "Sunday evening"]


def _fill(text: str, rng: random.Random) -> str:
    return text.format(
        user=rng.choice(_USERS),
        host=rng.choice(_HOSTS),
        ip=rng.choice(_IPS),
        domain=rng.choice(_DOMAINS),
        url=rng.choice(_URLS),
        hash=rng.choice(_HASHES),
        time=rng.choice(_TIMES),
    )


def _tool_meta(registry: dict, tool_id: str) -> dict[str, str]:
    for t in registry["tools"]:
        if t["tool_id"] == tool_id:
            return {
                "tool_id": t["tool_id"],
                "name": t["name"],
                "description": t["description"],
                "agent_id": t["agent_id"],
            }
    raise KeyError(tool_id)


def _existing_tools(registry: dict) -> set[str]:
    return {t["tool_id"] for t in registry["tools"]}


def synthesize_hard_queries(
    registry: dict[str, Any],
    *,
    per_scenario: int = 8,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Natural ambiguous requests; gold = first available gold_tool in registry."""
    rng = random.Random(seed)
    available = _existing_tools(registry)
    rows: list[dict[str, Any]] = []
    for agent_id, scenarios in _SCENARIOS.items():
        for sc in scenarios:
            golds = [g for g in sc["gold_tools"] if g in available]
            if not golds:
                # fall back to any tool for this agent
                golds = [
                    t["tool_id"] for t in registry["tools"] if t["agent_id"] == agent_id
                ][:3]
            if not golds:
                continue
            distractors = [g for g in golds[1:]]
            for i in range(per_scenario):
                gold = golds[i % len(golds)]
                query = _fill(sc["text"], rng)
                # Light surface paraphrase without adding capability language
                if i % 2 == 1:
                    query = query[0].upper() + query[1:] + "?"
                rows.append(
                    {
                        "query_text": query,
                        "agent_id": agent_id,
                        "tool_id": gold,
                        "family": sc["family"],
                        "candidate_tools": golds[:3],
                        "distractors": distractors,
                        "source": "hard_scenario_v2",
                        "style": sc["family"],
                    }
                )
    rng.shuffle(rows)
    return rows


def split_dev_test(
    rows: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    n_test: int = 160,
    n_dev: int = 120,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split by scenario family so DEV/TEST share no template family.

    Returns (train_pool, dev, test). Train pool = everything not in DEV/TEST families
    used for vectors / probes; DEV and TEST are disjoint by family.
    """
    by_family: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_family[r["family"]].append(r)

    families = sorted(by_family)
    rng = random.Random(seed)
    rng.shuffle(families)

    # Assign whole families to TEST then DEV until quotas met
    test: list[dict] = []
    dev: list[dict] = []
    test_fams: set[str] = set()
    dev_fams: set[str] = set()

    for fam in families:
        bucket = by_family[fam][:]
        rng.shuffle(bucket)
        if len(test) < n_test:
            need = n_test - len(test)
            take = bucket[:need]
            test.extend(take)
            test_fams.add(fam)
            leftover = bucket[need:]
            if leftover and len(dev) < n_dev and fam not in test_fams:
                pass  # family already used for test — do not also put in DEV
            continue
        if len(dev) < n_dev and fam not in test_fams:
            need = n_dev - len(dev)
            take = bucket[:need]
            dev.extend(take)
            dev_fams.add(fam)

    # If still short, pull remaining unused families
    for fam in families:
        if fam in test_fams or fam in dev_fams:
            continue
        bucket = by_family[fam][:]
        rng.shuffle(bucket)
        if len(test) < n_test:
            need = n_test - len(test)
            test.extend(bucket[:need])
            test_fams.add(fam)
        elif len(dev) < n_dev:
            need = n_dev - len(dev)
            dev.extend(bucket[:need])
            dev_fams.add(fam)

    # Train/vector pool = everything not in TEST (may include DEV families' leftovers
    # and unused families). DEV is only for hyperparameter selection; TEST is report-only.
    test_q = {r["query_text"] for r in test}
    train = [r for r in rows if r["query_text"] not in test_q]
    assert test_fams.isdisjoint(dev_fams), (test_fams, dev_fams)
    assert {r["query_text"] for r in test}.isdisjoint({r["query_text"] for r in dev})

    keep = ("query_text", "agent_id", "tool_id", "family", "candidate_tools")
    def slim(rs):
        out = []
        for r in rs:
            item = {k: r[k] for k in keep if k in r}
            out.append(item)
        return out

    return slim(train), slim(dev), slim(test)


def build_hard_pairs(
    registry: dict[str, Any],
    *,
    n_pairs: int = 160,
    seed: int = DEFAULT_SEED,
    allowed_families: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Pairs: same scenario shell, two different gold tools from the same family."""
    rng = random.Random(seed + 7)
    available = _existing_tools(registry)
    pairs: list[dict[str, Any]] = []
    scenarios = []
    for agent_id, scs in _SCENARIOS.items():
        for sc in scs:
            if allowed_families is not None and sc["family"] not in allowed_families:
                continue
            golds = [g for g in sc["gold_tools"] if g in available]
            if len(golds) < 2:
                continue
            scenarios.append((agent_id, sc, golds))

    if not scenarios:
        raise RuntimeError("no scenarios available for pairs")

    while len(pairs) < n_pairs:
        agent_id, sc, golds = rng.choice(scenarios)
        a, b = rng.sample(golds, 2)
        # Shared entity fill so only the implied need differs via a subtle cue
        entity = {
            "user": rng.choice(_USERS),
            "host": rng.choice(_HOSTS),
            "ip": rng.choice(_IPS),
            "domain": rng.choice(_DOMAINS),
            "url": rng.choice(_URLS),
            "hash": rng.choice(_HASHES),
            "time": rng.choice(_TIMES),
        }
        base = sc["text"].format(**entity)
        # Minimal difference: append a short cue that biases one tool without naming it
        cue_a = _cue_for_tool(a, entity)
        cue_b = _cue_for_tool(b, entity)
        clean_q = f"{base} — {cue_a}"
        corrupt_q = f"{base} — {cue_b}"
        if clean_q == corrupt_q:
            continue
        pairs.append(
            {
                "pair_id": len(pairs),
                "agent_id": agent_id,
                "family": sc["family"],
                "clean_query": clean_q,
                "corrupt_query": corrupt_q,
                "clean_tool": a,
                "corrupt_tool": b,
                "clean_tool_meta": _tool_meta(registry, a),
                "corrupt_tool_meta": _tool_meta(registry, b),
            }
        )
    return pairs


def _cue_for_tool(tool_id: str, entity: dict) -> str:
    """Short situational cue biased toward a tool without quoting its description."""
    tid = tool_id.lower()
    if "failed" in tid or "lockout" in tid or "mfa" in tid:
        return f"mostly failures for {entity['user']}"
    if "successful" in tid or "new_device" in tid or "impossible" in tid:
        return f"the login that succeeded is the odd part"
    if "vpn" in tid:
        return "VPN concentrator side"
    if "sudo" in tid or "privileged" in tid or "service_account" in tid:
        return "elevated / non-interactive rights"
    if "timeline" in tid or "export_siem" in tid:
        return "need it ordered as a case timeline"
    if "dns" in tid and "tunnel" not in tid:
        return "focus on name lookups"
    if "tunnel" in tid:
        return "looks like encoded DNS exfil"
    if "cloudtrail" in tid or "kubernetes" in tid:
        return "cloud control-plane audit angle"
    if "reputation" in tid and "ip" in tid:
        return f"just the IP {entity['ip']} first"
    if "reputation" in tid and "domain" in tid:
        return f"domain {entity['domain']} specifically"
    if "reputation" in tid and ("url" in tid or "hash" in tid or "file" in tid):
        return "reputation only, not detonation yet"
    if "enrich" in tid or "bulk" in tid:
        return "do the whole IOC batch"
    if "whois" in tid:
        return "registration / WHOIS angle"
    if "actor" in tid or "campaign" in tid:
        return "attribution / campaign context"
    if "sandbox" in tid and "url" in tid:
        return "detonate the URL safely"
    if "sandbox" in tid or "detonate_file" in tid:
        return "run it in the sandbox"
    if "macro" in tid:
        return "the macros are the concern"
    if "yara" in tid or "signature" in tid:
        return "rule / signature angle"
    if "packer" in tid or "shellcode" in tid or "anti_analysis" in tid:
        return "packing / evasion focus"
    if "attack" in tid or "api_calls" in tid:
        return "map behavior / API activity"
    if "strings" in tid or "static" in tid:
        return "static strings only for now"
    if "beacon" in tid:
        return "periodic outbound pattern"
    if "pcap" in tid or "http_artifacts" in tid:
        return "packet capture deep dive"
    if "firewall" in tid or "flow" in tid:
        return "firewall / flow records"
    if "lateral" in tid:
        return "east-west movement mapping"
    if "proxy" in tid:
        return "web proxy trail"
    if "header" in tid or "dmarc" in tid or "spoof" in tid:
        return "auth / header authenticity"
    if "invoice" in tid or "reply_to" in tid or "sender_history" in tid:
        return "BEC / payment-change angle"
    if "attachment" in tid:
        return "pull the attachment"
    if "recipient" in tid or "recall" in tid:
        return "blast radius / recall angle"
    if "credential_harvest" in tid:
        return "looks like a fake login page"
    return f"prefer the {tool_id.replace('_', ' ')} angle"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
