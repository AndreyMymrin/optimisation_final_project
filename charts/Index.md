# Matplotlib figures

Blue = Qwen2.5, orange = Phi-3. Open markers = Small, filled = Large. Circles = SST-2, squares = AG News, triangles = XNLI. Figures 11 and 22 compare both sizes together. NBSP means nonbreaking space.

- [01_baseline](pdf/01_baseline.pdf) — Clean accuracy by dataset
- [02_class_bias](pdf/02_class_bias.pdf) — AG News: predicted class distribution
- [03_drop1](pdf/03_drop1.pdf) — Accuracy drop with 95% bootstrap intervals, k = 1
- [04_flip1](pdf/04_flip1.pdf) — Prediction changes, k = 1
- [05_failure1](pdf/05_failure1.pdf) — Errors among originally correct predictions, k = 1
- [06_drop3](pdf/06_drop3.pdf) — Accuracy drop with 95% bootstrap intervals, k = 3
- [07_flip3](pdf/07_flip3.pdf) — Prediction changes, k = 3
- [08_failure3](pdf/08_failure3.pdf) — Errors among originally correct predictions, k = 3
- [09_dose_flips](pdf/09_dose_flips.pdf) — Prediction stability vs. number of edits
- [10_dose_drop](pdf/10_dose_drop.pdf) — Accuracy drop vs. number of edits
- [11_scaling](pdf/11_scaling.pdf) — Model size comparison with 95% paired bootstrap intervals
- [12_defense1](pdf/12_defense1.pdf) — Preprocessing comparison, k = 1
- [13_defense3](pdf/13_defense3.pdf) — Preprocessing comparison, k = 3
- [14_residual_nfkc](pdf/14_residual_nfkc.pdf) — Prediction changes after NFKC, k = 1
- [15_residual_selective](pdf/15_residual_selective.pdf) — Prediction changes after selective preprocessing, k = 1
- [16_tokens](pdf/16_tokens.pdf) — Token count change by perturbation, k = 1
- [17_growth](pdf/17_growth.pdf) — Prompts with increased token count, k = 1
- [18_xnli_clean](pdf/18_xnli_clean.pdf) — XNLI: Clean accuracy
- [19_xnli_space](pdf/19_xnli_space.pdf) — XNLI: Flip rate after one nonbreaking space
- [20_xnli_zero](pdf/20_xnli_zero.pdf) — XNLI: Flip rate after one zero-width space
- [21_clean_cost](pdf/21_clean_cost.pdf) — XNLI: prediction changes after NFKC on clean inputs
- [22_joint](pdf/22_joint.pdf) — Both sizes change their prediction on the same item, k = 1
- [23_accuracy_defense](pdf/23_accuracy_defense.pdf) — Preprocessing comparison, k = 1
- [24_invalid](pdf/24_invalid.pdf) — Invalid first tokens vs. number of edits
- [25_intensity_zero](pdf/25_intensity_zero.pdf) — Zero-width space: flip rate vs. number of edits
- [26_intensity_space](pdf/26_intensity_space.pdf) — Nonbreaking space: flip rate vs. number of edits
- [27_intensity_bidi](pdf/27_intensity_bidi.pdf) — Directional isolates: flip rate vs. number of edits
- [28_intensity_lookalike](pdf/28_intensity_lookalike.pdf) — Confusables: flip rate vs. number of edits