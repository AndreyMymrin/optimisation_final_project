# Unicode robustness figures

Blue = Qwen2.5. Orange = Phi-3. Open circles and dashed lines mark the smaller checkpoint. Filled squares and solid lines mark the larger checkpoint. Pairwise figures combine both sizes.

- [01_baseline](pdf/01_baseline.pdf) — Clean accuracy varies most on AG News
- [02_class_bias](pdf/02_class_bias.pdf) — Smaller models favor the World label
- [03_drop1](pdf/03_drop1.pdf) — Accuracy loss after one edit
- [04_flip1](pdf/04_flip1.pdf) — Prediction flips after one edit
- [05_failure1](pdf/05_failure1.pdf) — Failures among clean-correct answers after one edit
- [06_drop3](pdf/06_drop3.pdf) — Accuracy loss after three edits
- [07_flip3](pdf/07_flip3.pdf) — Prediction flips after three edits
- [08_failure3](pdf/08_failure3.pdf) — Failures among clean-correct answers after three edits
- [09_dose_flips](pdf/09_dose_flips.pdf) — Three edits change more predictions than one
- [10_dose_drop](pdf/10_dose_drop.pdf) — Accuracy loss depends on the task and edit budget
- [11_scaling](pdf/11_scaling.pdf) — Two of four size comparisons exclude zero
- [12_defense1](pdf/12_defense1.pdf) — Selective preprocessing yields the fewest flips at one edit
- [13_defense3](pdf/13_defense3.pdf) — Selective preprocessing yields the fewest flips at three edits
- [14_residual_nfkc](pdf/14_residual_nfkc.pdf) — Residual flips after NFKC normalization
- [15_residual_selective](pdf/15_residual_selective.pdf) — Residual flips after selective preprocessing
- [16_tokens](pdf/16_tokens.pdf) — Directional isolates add the most tokens on average
- [17_growth](pdf/17_growth.pdf) — Token counts increase for nearly every single edit
- [18_xnli_clean](pdf/18_xnli_clean.pdf) — Clean inference accuracy by language
- [19_xnli_space](pdf/19_xnli_space.pdf) — One nonbreaking space can change an inference
- [20_xnli_zero](pdf/20_xnli_zero.pdf) — One zero-width space across six languages
- [21_clean_cost](pdf/21_clean_cost.pdf) — NFKC changed one clean Hindi decision
- [22_joint](pdf/22_joint.pdf) — How often do both sizes change their answers?
- [23_accuracy_defense](pdf/23_accuracy_defense.pdf) — Accuracy before and after preprocessing
- [24_invalid](pdf/24_invalid.pdf) — Only Qwen 7B chose an invalid first token on clean text