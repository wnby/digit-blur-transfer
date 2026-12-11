# Frozen-protocol results

The primary comparison uses reflecting heat blur at a width of 15% of the image side, 8-bit rounding, and 512 unlabeled calibration images. Each test image contributes the mean paired correctness difference across three CNN seeds. Intervals are percentiles of 10,000 image bootstrap resamples and condition on the fixed models and calibration set.

| Dataset | Test digits | Raw (%) | DCT + correction (%) | Gain (pp) | 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST | 9488 | 22.78 | 85.90 | +63.12 | [62.26, 63.98] |
| USPS | 1495 | 61.63 | 93.04 | +31.42 | [29.14, 33.73] |

The prespecified replication criterion was met. The lower confidence limit exceeded two points in both datasets.

## Secondary checks

The following signed differences in percentage points are descriptive. Each row compares predictions on the same evaluation digits and fixed training seeds.

| Contrast at the primary width | MNIST | USPS |
| --- | ---: | ---: |
| Noise compensation versus plain DCT, Q8 | +2.23 | +0.00 |
| Noise compensation versus plain DCT, Q4 | +32.23 | +0.71 |
| DCT versus FFT, Q8 reflecting | +29.42 | +2.52 |
| DCT versus FFT, Q8 periodic | -6.46 | -0.45 |
| Mixed-width versus same-width calibration, Q8 | -51.65 | -21.92 |
| 32 versus 512 calibration images, Q8 | -1.21 | -0.42 |
| Calibrated clean CNN versus pooled training, Q8 | +1.41 | +6.02 |
| Calibrated clean CNN versus width-matched training, Q8 | -0.70 | +4.91 |
| Calibrated versus uncorrected logistic regression, Q8 | +55.41 | +24.82 |
