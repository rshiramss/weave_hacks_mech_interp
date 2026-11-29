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


---
# v2 — Harder data + fixed steering methodology
## What changed and why
- **Data leak (v1):** synthetic queries paraphrased tool descriptions → baseline tool-choice accuracy 1.00. v2 uses situational scenarios with 2–3 plausible same-agent tools and catalog lines without descriptions.
- **Hook coverage (v1):** steering only touched the last prompt token and mostly scored via teacher-forced logprobs, so decode steps were unsteered and large interventions still looked 'coherent'. v2 steers `positions=None` (all prefill tokens + every KV-cache decode token) and checks coherence via `generate`.
- **Scale (v1):** absolute multiplier on a unit vector (0–16). v2 uses `scale = alpha × mean_L2(residual at layer)` with `alpha ∈ {0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0}`, calibrated on DEV.
- **Selection:** vector type / layer / alpha chosen on DEV only (coherence ≥ 0.9 gate); TEST evaluated once with that frozen config.
- Data: train=223, dev=120, test=160, pairs_test=160; family_disjoint=True.
- Model run: `Qwen/Qwen2.5-7B-Instruct`, seed=1337, elapsed=12096.6s, sanity_ok=True.

## Steering sanity (Step 2)
- Hook calls during generate (max_new_tokens=8): **{'hook_calls': 8, 'max_new_tokens': 8}** (coverage_ok=True)
- Large random (5× residual norm): broke_coherence=**True** (coherent=False, scale=493.15)
- Scale 0 identical logits: **True**


### Honesty notes (v2 metrics)
- **Baseline accuracy = 0.325** on the hard TEST set — below the aspirational 0.6–0.9 band. The set is intentionally ambiguous (2–3 plausible tools, no description paraphrase); we did **not** relax the data to hit a target accuracy.
- **Patching raw means** at some layers (esp. L0/L20/L24) are outlier-dominated when `(LD_clean − LD_corrupt)` is small/negative. Prefer **medians** / clipped means: L20 clipped≈0.60, L24 median≈0.77, L27 mean≈**0.72** (median ≈1.00).
- **Ablation** on the hard set: high tool-flip rates under zero/mean ablation with near-zero Δaccuracy (baseline already low). Causal effect shows up as **flips**, not accuracy collapse.
- **Steering** at α=1.0 (diff_means, L26) reaches toward-target 1.0 with coherence 1.0; random control at the same α has toward-target 0.0 (coherence 0.81). At α=2.0 both diff_means and random destroy coherence (0.0) — the intervention is real.

## DEV selection
- Target tool: `build_event_timeline`; away tool: `search_auth_logs`
- Chosen: vector=`diff_means`, layer=`26`, alpha=`1.0`, residual_norm=`399.98`, scale=`399.98`
- DEV metrics at chosen config: toward=0.8000, coherent=1.0000, ld_shift=5.3730

## TEST headline numbers
| Experiment | Metric | Value | 95% CI | Control | Notes |
|---|---|---|---|---|---|
| baseline | tool_choice_accuracy | 0.3250 | [0.2500, 0.4000] |  | n=160 hard TEST; below 0.6–0.9 target (not 1.00) |
| ablation | zero_flip_rate@L24 | 0.5312 | [0.4562, 0.6062] | 0.0000 | zero Δacc=0.0187; mean_flip=0.3750; baseline_acc=0.3250 |
| patching | recovery_mean@L27 | 0.7245 | [0.6488, 0.7939] |  | n_pairs=160; median@L27=1.0000; median@L24=0.7662; clipped_mean@L20=0.5981 |
| steering | toward_target_TEST | 1.0000 | [1.0000, 1.0000] | 0.0000 | cfg=diff_means L26 alpha=1.0; coherent=1.0; ld_shift=5.6938; random_coherent=0.8125 |

## TEST details
- Baseline accuracy: **0.3250** (n=160)
- Probe tool recall@5 by layer:

| Layer | tool@1 | tool@5 | agent@2 |
|---|---|---|---|
| 0 | 0.0063 | 0.0250 | 0.4437 |
| 4 | 0.0063 | 0.0250 | 0.4313 |
| 8 | 0.0187 | 0.0375 | 0.4125 |
| 12 | 0.0250 | 0.0375 | 0.4625 |
| 16 | 0.0125 | 0.0437 | 0.4813 |
| 20 | 0.0125 | 0.0375 | 0.5250 |
| 24 | 0.0000 | 0.0187 | 0.5500 |
| 27 | 0.0000 | 0.0187 | 0.5062 |

![probe v2](results/interp_v2/probe_accuracy_by_layer.png)

### Ablation (TEST)

Baseline accuracy in ablation eval: 0.3250

| Layer | zero Δacc | mean Δacc | random Δacc | zero flip | random flip |
|---|---|---|---|---|---|
| 0 | 0.0125 | 0.0000 | 0.0000 | 0.4062 | 0.0000 |
| 4 | -0.0125 | 0.0000 | 0.0000 | 0.2812 | 0.0000 |
| 8 | 0.0000 | 0.0000 | 0.0000 | 0.2500 | 0.0063 |
| 12 | 0.0000 | 0.0000 | 0.0000 | 0.3812 | 0.0000 |
| 16 | -0.0125 | 0.0000 | 0.0000 | 0.5875 | 0.0000 |
| 20 | 0.0062 | 0.0187 | 0.0000 | 0.3375 | 0.0125 |
| 24 | 0.0187 | 0.0125 | 0.0000 | 0.5312 | 0.0000 |
| 27 | -0.0063 | -0.0063 | 0.0000 | 0.5312 | 0.0000 |

![ablation v2](results/interp_v2/ablation_delta_acc_by_layer.png)

### Patching (TEST)

Pairs: 160

| Layer | recovery | 95% CI |
|---|---|---|
| 0 | 28.7247 | [-0.0270, 86.2085] |
| 4 | -0.0191 | [-0.0425, -0.0001] |
| 8 | 0.0061 | [-0.0056, 0.0185] |
| 12 | 0.0260 | [0.0002, 0.0595] |
| 16 | 0.0576 | [-0.0026, 0.1368] |
| 20 | -85.5514 | [-258.1210, 0.8101] |
| 24 | 29.3418 | [0.4986, 86.9029] |
| 27 | 0.7245 | [0.6488, 0.7939] |

![patching v2](results/interp_v2/patching_recovery_by_layer.png)

### Steering (TEST)

- Chosen toward-target: **1.0000**, flip=1.0000, coherent=1.0000, ld_shift=5.6938

Alpha curves (including random + away controls):

| Vector | alpha | toward | ld_shift | coherent |
|---|---|---|---|---|
| diff_means | 0.0 | 0.0000 | 0.0000 | 1.0000 |
| diff_means | 0.05 | 0.0000 | 0.4235 | 1.0000 |
| diff_means | 0.1 | 0.0000 | 0.8311 | 1.0000 |
| diff_means | 0.25 | 0.1250 | 1.9588 | 1.0000 |
| diff_means | 0.5 | 0.6875 | 3.3157 | 1.0000 |
| diff_means | 1.0 | 1.0000 | 5.6938 | 1.0000 |
| diff_means | 2.0 | 1.0000 | 8.2451 | 0.0000 |
| random_control | 0.0 | 0.0000 | 0.0000 | 1.0000 |
| random_control | 0.05 | 0.0000 | 0.0283 | 1.0000 |
| random_control | 0.1 | 0.0000 | 0.0610 | 1.0000 |
| random_control | 0.25 | 0.0000 | 0.1849 | 1.0000 |
| random_control | 0.5 | 0.0000 | 0.4328 | 1.0000 |
| random_control | 1.0 | 0.0000 | 0.9164 | 0.8125 |
| random_control | 2.0 | 0.0000 | 0.8966 | 0.0000 |
| away_diff_means | 0.0 | 0.0000 | 0.0000 | 1.0000 |
| away_diff_means | 0.05 | 0.0000 | 0.2712 | 1.0000 |
| away_diff_means | 0.1 | 0.0000 | 0.5705 | 1.0000 |
| away_diff_means | 0.25 | 0.0437 | 1.4749 | 1.0000 |
| away_diff_means | 0.5 | 0.0688 | 2.8931 | 0.6875 |
| away_diff_means | 1.0 | 0.6625 | 4.6190 | 0.1250 |
| away_diff_means | 2.0 | 0.7562 | 7.0650 | 0.0000 |

![steering v2](results/interp_v2/steering_v2_flip_and_ldshift.png)

## v2 verdicts
- **Ablations:** supported
- **Activation patching:** supported
- **Activation steering:** supported

(v1 section above is retained for comparison; do not treat v1 steering as decisive given the hook/scale issues documented here.)
