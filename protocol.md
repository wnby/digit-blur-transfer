# Prespecified analysis

This file records the study design before evaluation on the test set.

**Question.** Does augmenting clean training data with one fixed amount of Gaussian blur improve accuracy at a stronger, untrained blur level? The primary comparison is the difference in RBF SVM accuracy (augmented minus clean training) at test sigma 1.2. We expect an improvement. Clean accuracy measures any trade-off.

**Data.** Use the original UCI Optical Recognition of Handwritten Digits training and test files, preserving their published writer-disjoint split. Divide each 8-by-8 array by 16. Train on all official training rows. Keep the official test rows separate throughout fitting. All model settings are fixed in advance. There is no validation or model selection.

**Conditions.** Use clean examples alone (weight 1), or both clean and sigma-0.8 copies (weight 0.5 per copy). Labels are retained. Filter the two spatial axes independently of the example axis, with reflective boundaries, Gaussian truncation at 4 standard deviations and float64 precision. Apply the same test transformation to each of the four fitted models at sigma 0, 0.4, 0.8, 1.2, 1.6, and 2.0 input cells. Sigma 0 is the identity.

**Classifiers.** Use an RBF SVM with C=10, gamma=0.1, tolerance 0.001 and one-versus-one training. Use multinomial logistic regression with L2 penalty, C=1, LBFGS, tolerance 0.0001 and 3,000 iterations as a comparison. Use no per-condition normalization. The SVM kernel width is fixed numerically to avoid recalibration on the augmented data.

**Analysis.** Report top-1 accuracy for all four conditions at each blur level. Compute the augmented-minus-clean accuracy difference using matched test examples within classifier and blur level. Compute a two-sided 95% percentile bootstrap interval using 10,000 resamples of test rows with replacement, a fixed seed of 2026, and the same resamples for all comparisons. The interval concerns image-level variation conditional on these fitted models. It does not measure writer-level or retraining variability. Report the counts of baseline errors corrected and baseline successes lost. The secondary comparisons are descriptive, with no multiplicity adjustment.
