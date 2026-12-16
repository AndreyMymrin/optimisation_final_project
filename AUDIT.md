# Project 3 audit and pilot findings

Reviewed against pages 11–12 of Research_project_assignments.pdf. This is a pre-run record. The four-checkpoint study and its final 6–8 page report remain pending.

## Evidence

The full CPU build produced 2,486 originals and 63,549 rows including policies, with 21,331 unique task/text combinations. Compatibility normalization changed 12 clean inputs (0.48%). Nine were Hindi, one Vietnamese, one Arabic and one French. Selective preprocessing changed zero. The French control loses the narrow no-break space before its exclamation mark, so typographic information is lost even when reading sentiment is easy. Inspect the other differences before judging linguistic damage. The sample does not establish safety on legitimate ASCII isolates or line-breaking conventions.

The GTX 1050 pilot used the README limit-8 commands, FP16, 78 originals, 594 unique inputs and 330 reporting cells. See [metrics](pilot_metrics.csv) and [runtime](pilot_runtime.json). Counts below pool strengths only to check execution.

| Raw condition | Eligible variants | Prompt token sequences changed | Constrained label flips |
|---|---:|---:|---:|
| Zero width | 156 | 156 | 3 |
| Nonbreaking space | 156 | 156 | 7 |
| Directional isolates | 93 | 93 | 7 |
| Confusables | 95 | 95 | 11 |

All 500 variants changed token IDs while 28 changed the forced choice. Token sequence differences alone were insufficient to predict a flip. Pythia selected A for 70 of 78 clean prompts and its unrestricted first token was outside the candidate set for all 78. Apparent stability could reflect label bias. Do not rank defenses or extrapolate to instruction models from this pilot.

## Assignment checklist

| Requirement | Implementation and validation |
|---|---|
| 1. Select task and attacker capabilities | README fixes labels, prompt boundary, edit budgets, allowed changes and absence of feedback. |
| 1. Construct pairs, preserve labels, document code points | benchmark.py writes escaped JSONL with original offsets, deterministic edits and shared gold labels. Replay tested. Intended meaning is an assumption requiring visual review, especially for mixed scripts. |
| 2. Baseline, multiple families, consistency, failures | run.py scores clean and four families. analyze.py computes paired accuracy, flips, conditional failure and invalid-token rates. Pilot complete. |
| 2. Separate visible and semantic changes | Lookalikes have their own stratum. No deliberate meaning-changing edits. Avoid aggregating them with invisible conditions. |
| 3. Two defenses and character coverage | NFKC and selective rules documented in README, run on every available condition. Unit tests check retained joiners and combining marks. |
| 3. Legitimate text and non-English cost | Six aligned XNLI languages and seven-language hand controls, clean modification count above. Compare clean predictions per language after inference. |
| 4. Compare clean, perturbed and defended by family | metrics.csv uses matched eligible originals. Synthetic two-model test verifies conditional recovery and paired differences. |
| 4. False modifications and tokenizer behavior | modified on clean rows, exact restoration, prompt ID inequality, token delta and conditional flip rates. No detector, so no detector false-alarm claim. |
| 4. Limitations and transfer | README identifies selection, model, template and statistical constraints. pairs.csv measures simultaneous flips and loss differences. Actual transfer findings await the A40. |
| Optional extensions | Cross-model, multilingual and tokenizer analyses implemented. Adaptive search is outside the fixed output-blind design. |
| Deliverables | Generator, code, methodology, pilot tables and audit supplied. Final tables, interpretation and report require the main study. |

Five tests passed locally. Two instantiate tiny random Phi-3 and Qwen2 architectures to check last-position logits and padding against individual forward passes. They do not validate downloaded weights, chat templates or A40 throughput.

## Final report plan

1. Research question, Unicode background and hypotheses (one page).
2. Threat model, datasets, sample eligibility and examples (one page).
3. Scoring, controls, defenses and statistical method (one page).
4. Primary results and two within-family size comparisons with intervals (one to two pages).
5. Multilingual costs, token growth and representative errors (one page).
6. Limitations, transfer and conclusions tied to the measured effects (one page).
