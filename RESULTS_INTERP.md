# Mechanistic Interpretability Verification Results

## What was run

- Model: `Qwen/Qwen2.5-7B-Instruct` (dtype=bfloat16, quantization=None)
- Seed: `1337`
- Layers: `[0, 4, 8, 12, 16, 20, 24, 27]`
- Holdout size: `50`; patch pairs: `120`
- Wall time: `2240.1` seconds

### Data

- Built by `scripts/build_interp_data.py` (seed=1337): 2400 synthetic queries, 2345 train, 50 holdout, 120 clean/corrupt pairs.
- Note: eval_holdout.jsonl was missing on main; synthesized from registry tool descriptions with fixed seed and leak-free query_text split (mirrors scripts/make_holdout.py).

## Headline numbers

| Experiment | Metric | Value | 95% CI | Control | Notes |
|---|---|---|---|---|---|
| baseline | tool_choice_accuracy | 1.0000 | [1.0000, 1.0000] | n/a | n=50 |
| probe_sweep | tool_recall@5_layer_27 | 0.7600 |  | n/a | best layer by tool recall@5 |
| ablation | zero_delta_acc | -0.4800 | [0.3800, 0.6600] | 0.0000 | layer=24; control=random direction |
| ablation | zero_flip_rate | 0.4800 |  | 0.0000 | layer=24 |
| patching | best_layer_recovery | 0.7502 | [0.6674, 0.8220] | n/a | layer=27; n_pairs=120 |
| steering | probe_weight_toward_target@scale8 | 0.0000 | [0.0000, 0.0000] |  | layer=24; coherent=1.0 |
| steering | diff_means_toward_target@scale8 | 0.0000 | [0.0000, 0.0000] |  | layer=24; coherent=1.0 |
| steering | random_control_toward_target@scale8 | 0.0000 | [0.0000, 0.0000] |  | layer=24; coherent=1.0 |

## 0. Baseline sanity

- Generative tool-choice accuracy (no intervention): **1.0000** (95% CI [1.0000, 1.0000]) (n=50).
- Probe layer sweep (tool recall@5 / agent recall@2):

| Layer | tool@1 | tool@5 | agent@1 | agent@2 |
|---|---|---|---|---|
| 0 | 0.0600 | 0.1400 | 0.8400 | 0.9000 |
| 4 | 0.2600 | 0.4200 | 0.9000 | 0.9800 |
| 8 | 0.2600 | 0.3800 | 0.7800 | 0.9800 |
| 12 | 0.3400 | 0.4400 | 0.8200 | 0.9800 |
| 16 | 0.3200 | 0.4800 | 0.8400 | 0.9800 |
| 20 | 0.3000 | 0.5000 | 0.8400 | 1.0000 |
| 24 | 0.4000 | 0.6600 | 0.8600 | 1.0000 |
| 27 | 0.6200 | 0.7600 | 0.9200 | 1.0000 |

![probe by layer](results/interp/probe_accuracy_by_layer.png)

## 1. Ablations

- Baseline accuracy inside ablation eval: 1.0000 (n=50).

| Layer | zero Δacc | mean Δacc | direction Δacc | random Δacc | zero flip | random flip |
|---|---|---|---|---|---|---|
| 0 | -0.1000 | -0.0200 | 0.0000 | 0.0000 | 0.1000 | 0.0000 |
| 4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 8 | -0.0200 | -0.0200 | 0.0000 | 0.0000 | 0.0200 | 0.0000 |
| 12 | -0.0400 | -0.0200 | 0.0000 | 0.0000 | 0.0400 | 0.0000 |
| 16 | -0.2800 | -0.3600 | 0.0000 | 0.0000 | 0.2800 | 0.0000 |
| 20 | 0.0000 | -0.4200 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 24 | -0.4800 | -0.4200 | 0.0000 | 0.0000 | 0.4800 | 0.0000 |
| 27 | -0.2400 | -0.3800 | 0.0000 | 0.0000 | 0.2400 | 0.0000 |

![ablation](results/interp/ablation_delta_acc_by_layer.png)

**Verdict (ablations):** supported — at layer 24, zero-ablation flip_rate=0.4800 exceeds random-control 0.0000, with larger accuracy drop (-0.4800 vs 0.0000).

## 2. Activation patching

- Pairs evaluated: 120

| Layer | recovery mean | 95% CI | n_valid |
|---|---|---|---|
| 0 | 0.0000 | [-0.0005, 0.0007] | 120 |
| 4 | 0.0000 | [-0.0008, 0.0008] | 120 |
| 8 | -0.0012 | [-0.0022, -0.0002] | 120 |
| 12 | -0.0050 | [-0.0068, -0.0033] | 120 |
| 16 | -0.0043 | [-0.0064, -0.0023] | 120 |
| 20 | 0.4687 | [0.4179, 0.5123] | 120 |
| 24 | 0.5654 | [0.5024, 0.6206] | 120 |
| 27 | 0.7502 | [0.6674, 0.8220] | 120 |

![patching](results/interp/patching_recovery_by_layer.png)

**Verdict (patching):** supported — peak normalized recovery 0.7502 at layer 27 (n_pairs=120), exceeding early-layer recovery 0.0000.

## 3. Activation steering

- Layer `24`, target tool `recall_delivered_email`, n_eval=49.

| Vector | scale | toward_target | flip_rate | coherent |
|---|---|---|---|---|
| probe_weight | 0.0 | 0.0000 | 0.0000 | 1.0000 |
| probe_weight | 2.0 | 0.0000 | 0.0000 | 1.0000 |
| probe_weight | 4.0 | 0.0000 | 0.0000 | 1.0000 |
| probe_weight | 8.0 | 0.0000 | 0.0000 | 1.0000 |
| probe_weight | 16.0 | 0.0000 | 0.0000 | 1.0000 |
| diff_means | 0.0 | 0.0000 | 0.0000 | 1.0000 |
| diff_means | 2.0 | 0.0000 | 0.0000 | 1.0000 |
| diff_means | 4.0 | 0.0000 | 0.0000 | 1.0000 |
| diff_means | 8.0 | 0.0000 | 0.0000 | 1.0000 |
| diff_means | 16.0 | 0.0000 | 0.0000 | 1.0000 |
| random_control | 0.0 | 0.0000 | 0.0000 | 1.0000 |
| random_control | 2.0 | 0.0000 | 0.0000 | 1.0000 |
| random_control | 4.0 | 0.0000 | 0.0000 | 1.0000 |
| random_control | 8.0 | 0.0000 | 0.0000 | 1.0000 |
| random_control | 16.0 | 0.0000 | 0.0000 | 1.0000 |

![steering](results/interp/steering_flip_vs_scale.png)

**Verdict (steering):** not supported — steered toward-target (best=0.0000) does not beat random control (0.0000).

## Controls

- Ablation: random direction matched to the between-class direction norm.
- Steering: random unit direction with the same scale sweep.
- Patching: recovery normalized so 0 = corrupted baseline, 1 = clean LD.
- Data: holdout query_text disjoint from train (seed 1337).


## Methodology note

An initial run patched/ablated/steered sequence index `-1` during teacher-forced scoring of multi-token tool ids, which incorrectly targeted the *last continuation token* rather than the last prompt token. That run produced exact-zero recovery and is discarded. Final numbers above use absolute `prompt_len - 1` positions (`src.interp.prompts.prompt_last_index`).
## Limitations

- Upstream labeled corpora (`registry_clean.jsonl`, original holdout) were absent on `main`; queries were synthesized from registry descriptions. This preserves label structure but is less naturalistic than the original NL set.
- Tool choice is measured via a forced shortlist prompt (same-agent candidates), not free-form catalog selection over all 200 tools.
- Interventions act on the last prompt token residual only.
- Qwen2.5-7B-Instruct was not present in the local HF cache at start; weights were downloaded into `~/.cache/huggingface` for this run.

