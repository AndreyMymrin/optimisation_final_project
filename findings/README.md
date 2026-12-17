# Unicode robustness on four instruction models

Larger checkpoints changed their answers less often in both families on both English tasks. The evidence for smaller accuracy losses depends on the task. This distinction matters because a changed answer can correct a mistake.

![Paired accuracy loss and prediction change rates](one_edit.png)

## Clean accuracy and one-edit instability

| Model | SST-2 | AG News | XNLI, six languages | SST-2 flips | AG News flips |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 3B | 90.71% | 41.30% | 53.17% | 3.56% | 3.80% |
| Qwen2.5 7B | 91.06% | 79.10% | 64.33% | 1.75% | 3.32% |
| Phi-3 Mini | 91.97% | 47.20% | 56.00% | 2.41% | 5.90% |
| Phi-3 Medium | 92.09% | 78.00% | 64.00% | 1.26% | 3.82% |

Flip rates use untreated variants with one edit. Every English item admitted all four families at this strength. Clean scores use constrained letter choices. Qwen 7B's unrestricted first token fell outside the allowed set for 1.95% of SST-2 and 1.30% of AG News originals. The other checkpoints always selected a valid first token on these originals.

## Does size predict robustness?

| Dataset | Pair | Small minus large accuracy loss, pp | 95% paired interval, pp |
|---|---|---:|---:|
| SST-2 | Qwen | +2.67 | +1.43 to +3.76 |
| AG News | Qwen | +0.33 | −0.68 to +1.28 |
| SST-2 | Phi | +0.17 | −0.66 to +0.95 |
| AG News | Phi | +1.48 | +0.22 to +2.68 |

The strongest difference occurred on SST-2 for Qwen. One confusable substitution cost 3B 5.85 percentage points and 7B 0.69 points. On AG News, the smaller models assigned 719 and 701 of 1,000 articles to World for Qwen and Phi respectively, despite only 250 World articles. Qwen 3B never chose Science and Technology. Stable errors can depress flip rates. Differences in training, templates and baseline accuracy limit causal claims about scale.

## Defenses and tokenization

Selective preprocessing gave the lowest one-edit flip rate in all eight English model/task cells. For Phi Mini on AG News the rate fell from 5.90% untreated to 4.72% with NFKC and 1.35% with selective preprocessing. The rules directly reverse most edits in three families, so this measures performance against known transformations. Confusables remain untreated.

Every untreated English single edit changed prompt token IDs. Token count increased in 29,300 of 29,952 model/variant observations, including every isolate pair. This leaves few no-growth examples and no such control for isolates. Token changes alone therefore have limited value for distinguishing which predictions will flip.

On XNLI, a single nonbreaking space changed Qwen 3B predictions on 11 of 100 Arabic items and 4 of 100 English items. Language samples are small and aligned by source. Comparisons involving Latin-only edits have additional selection effects. NFKC changed one clean Hindi answer from correct to incorrect for Phi Medium, reducing accuracy from 55% to 54%. The Hindi strings remained canonically equivalent. This demonstrates model sensitivity even when the underlying linguistic content is preserved.

## Run record

The full design ran on a single Runpod L40S in BF16 with a requested batch size of 32. The source was commit [6187369](https://github.com/AndreyMymrin/optimisation_final_project/tree/6187369). The runs used PyTorch 2.8.0+cu129 and Transformers 5.2.0. All model manifests are included here. The benchmark SHA-256 with LF line endings is `1d4d75a597f4e7dae2953eac71e6682c23f0d001b37ee95ee832bd711de1392b`.

Each model evaluated 21,331 distinct task/text pairs. Reusing identical prompts yielded 63,549 rows per model, including clean controls and both defense policies. Repeated predictions for identical strings do not provide independent observations.

## Reading the tables

* [metrics.csv](metrics.csv) breaks the results down by language, family, edit count and defense. [pairs.csv](pairs.csv) compares models on the same examples within each condition.
* [scaling.csv](scaling.csv) is an exploratory summary. Average the clean-minus-perturbed correctness difference over each item's eligible one-edit families, then average across items. Positive small-minus-large differences favor the larger model. Percentile intervals resample paired items 1,000 times. They do not adjust for multiple comparisons.
* [confusion.csv](confusion.csv) counts clean labels and predictions, indexed from zero. [policies.csv](policies.csv) weights each eligible variant equally within a language and strength. [growth.csv](growth.csv) separates increased token counts from equal or shorter sequences. Empty denominators are omitted or blank.
* NFKC modified 12 of 2,486 originals. Eleven changes were canonically equivalent under NFC, including all nine Hindi cases. The French control lost a narrow no-break space. The selective policy changed zero originals. These counts measure text changes. A different encoding alone cannot establish semantic damage.

## Reproduce the analysis

Run the full benchmark from the repository root using the README instructions. On this Pod the checkout and disposable model cache used container storage because the mounted volume rejected Git permission changes. Results went to persistent storage. Completed checkpoint weights were evicted as needed. For the default output layout run the following after inference.

```bash
python analyze.py results/main
python verify_run.py results/main
python -m pip install matplotlib
python plot_results.py results/main
```

The verifier expects the full design. It reads main.jsonl from the project root or a compressed main.jsonl.gz next to the main directory. The raw datasets, prediction files and caches stay outside Git.
