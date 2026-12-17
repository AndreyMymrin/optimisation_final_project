# Invisible Unicode and classification stability

**Research question** — Within Qwen2.5 and Phi-3, do larger instruction models lose less accuracy under fixed Unicode edits? Do prediction changes concentrate in prompts whose token count grows, and how much legitimate text does remediation modify?

The primary comparison is one edit on SST-2 and AG News, by family. Secondary analyses cover three edits, six parallel XNLI languages, defense trade-offs and tokenizer behavior. The hypothesis is that token fragmentation increases instability even when clean accuracy is high. A smaller loss for the larger checkpoint in each pair would support a size association. Training differences, templates and clean performance prevent causal attribution to parameter count.

## Completed run

See [L40S results, paired intervals and reproducibility notes](findings/README.md) for all four checkpoints. The pilot audit is historical.

## Reproduce

Use Python 3.11–3.13, curl and a CUDA PyTorch installation. The local pilot used Python 3.13, PyTorch 2.7.1+cu118 and Transformers 5.2.0.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python benchmark.py check.jsonl --full --limit 8
python run.py check.jsonl results/check smoke --batch 8
python analyze.py results/check
```

Omit --full to construct just the hand-written examples offline. The smoke checkpoint is EleutherAI/pythia-160m. See [pilot evidence and assignment audit](AUDIT.md).

## Runpod A40

Use the [official setup](https://agents.runpod.io/setup) for the Codex connection when provisioning. The scripts run inside an existing Pod. They neither provision nor terminate it. Choose a CUDA PyTorch image, 48 GB GPU, preferably 64 GB or more host RAM and 100 GB free persistent storage. Clone under /workspace and install the requirements above. Keep any credentials outside the checkout. Verify GPU availability with nvidia-smi.

```bash
cd /workspace/optimisation_final_project
bash a40.sh
```

The runner processes one checkpoint at a time in native BF16 on A40, without quantization. It runs Qwen2.5-3B-Instruct (q3), Phi-3-mini-4k-instruct (mini, 3.8B), Qwen2.5-7B-Instruct (q7), Phi-3-medium-4k-instruct (medium, 14B). See [Qwen 3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [Qwen 7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [Phi Mini](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct) and [Phi Medium](https://huggingface.co/microsoft/Phi-3-medium-4k-instruct).

Budget 30 minutes for setup/downloads and 30 minutes for extraction and contingency. With four hours of inference, 85,324 unique prompts require an average 5.93 prompts/s. Measure on the A40 before relying on this estimate. Longer prompts come last. For a smaller run, choose `bash a40.sh --one` from the start (47,576 prompts). For a pilot use the smoke commands with --limit 32 and replace smoke with each model key. Use separate output folders for different datasets or settings. Batch size defaults to 16, halves after CUDA OOM and can be set via BATCH.

Rerun the same command after interruption. Each flushed batch is cached. Completed predictions are published atomically. Preserve results/, main.jsonl and pages/*.parquet on persistent storage, then verify the exported files and terminate the rental. No automatic billing cutoff is included.

## Benchmark and threat model

An output-blind editor changes only the supplied text. Labels, instructions and choices stay fixed. No queries guide edit selection. The benchmark excludes deliberate semantic changes and overrides that reverse displayed text. The intended label is unchanged, although rendering and orthography can vary. Treat mixed-script substitutions as a distinct visually confusable condition. Review examples in the target font before interpreting results.

| Source | Selection |
|---|---|
| [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) | All 872 validation sentences, negative or positive |
| [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) | 250 test items per class, world, sports, business, science/technology |
| [XNLI](https://huggingface.co/datasets/facebook/xnli) | Same 100 validation indices in English, French, Russian, Arabic, Hindi and Vietnamese. Premise then hypothesis, entailment, neutral or contradiction |
| Controls | 14 short reviews across those languages plus Persian. Includes ZWNJ, emoji joiners, diacritics and French punctuation. Diagnostic only |

Full sampling uses seed 42. The pilot takes the first N source records per dataset before shuffling. Sources are cached with SHA-256 recorded per row. Retain the original files because upstream conversions can change. ASCII JSONL stores escaped strings, source IDs, labels, edit positions in original Python code points and replacement code points. Apply edits right to left. The same shuffled list supplies one or three sites. Ineligible cases are omitted, so always use the paired baseline in each cell. Cross-language eligibility differs, especially for Latin-only operations.

| Family | Transformation | Example in escaped notation |
|---|---|---|
| zero | Insert U+200B between adjacent regex word characters | `ca\u200bt` |
| space | Replace U+0020 by U+00A0 | `a\u00a0cat` |
| bidi | Enclose an ASCII word in LRI and PDI, one pair counts as one edit | `\u2066cat\u2069` |
| lookalike | Latin aceopxy → Cyrillic U+0430, 0441, 0435, 043E, 0440, 0445, 0443 respectively | `c\u0430t` |

Raw preserves input. NFKC applies [Unicode compatibility normalization](https://unicode.org/reports/tr15/) to the entire text, which can collapse legitimate distinctions. Selective preprocessing maps NBSP to space, removes U+200B only between ASCII letters and unwraps LRI/PDI only around ASCII words. It retains other controls, ZWJ, ZWNJ, combining marks and mixed scripts. This sacrifices coverage outside Latin text to limit collateral changes. Legitimate NBSP and isolates can still be altered.

## Reading the results

The model sees its native chat template when available. The final prompt position is scored once. Each class receives the higher logit of its accepted plain or space-prefixed single-token letter. The maximum wins. This constrained choice can mask poor instruction following. Inspect the invalid unrestricted top-token rate alongside accuracy. Length-sorted batches use right padding and the last real position. Duplicate task/text pairs share inference.

* **metrics.csv** groups by model, dataset, language, family, edit count and policy. Rates are fractions. Drop equals eligible clean raw accuracy minus current accuracy. Flip measures disagreement with the clean prediction. Failure conditions on clean correctness. Recovery measures current correctness among clean-correct examples broken by the raw edit. Undefined rates are blank.
* **Defense cost** uses modified on clean rows, including legitimate controls. Restored indicates exact equality to clean text. A modification alone does not establish semantic harm. Inspect changed originals and predictions.
* **Tokenizer analysis** compares complete token ID sequences to the original prompt, reports mean token delta and splits flip rates by positive versus nonpositive delta. Compare within task, family and intensity. A zero delta can still hide substitutions.
* **pairs.csv** contains matched model differences in accuracy loss, simultaneous flips and label disagreement. Check x and y before interpreting the sign. A positive mini minus medium drop favors medium. Inspect q3 versus q7 separately.
* Low/high are percentile 95% intervals from 1,000 paired example bootstrap replicates within each cell. McNemar uses the exact two-sided binomial test on discordant correctness outcomes. Treat the many tests as exploratory. Repeated edits and translated examples are dependent. Avoid pooling them as independent observations.

Per-model JSON records revisions, runtime versions, input and script hashes, precision and candidate token IDs. Prediction JSONL retains IDs and scores. The raw prompt data stays local. Use the same input bytes, code and environment for resume.
 
## Presentation figures

[Browse 19 tables and 9 plots](charts/Atlas.pdf) or [open the updated eight-page paper](report/report.pdf). Install matplotlib, pandas and numpy and run `python figures.py findings charts` to rebuild the PNG, SVG and PDF files. Editable tables are in charts/tables. The report uses native LaTeX tables and charts/pdf/09_dose_flips.pdf.


