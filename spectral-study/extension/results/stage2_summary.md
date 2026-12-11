# Focus-conditioned calibration

| Dataset | Raw | Global 512 | Fixed 64 | Local 64 | Known width | Local - global (pp) | Same-width neighbors (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | 58.33 | 64.77 | 65.02 | 85.73 | 88.25 | 20.96 | 92.98 |
| USPS | 76.48 | 80.74 | 81.29 | 89.05 | 92.73 | 8.32 | 58.08 |
| KMNIST | 56.75 | 62.28 | 62.52 | 76.03 | 79.51 | 13.75 | 79.67 |

All accuracies are percentages averaged over the three frozen CNNs. The known-width reference receives the true condition of calibration and evaluation images. Neighbor purity is the proportion of selected calibration images sharing the query width.

KMNIST prospective effect: +13.75 pp, 95% paired bootstrap interval [13.12, 14.38]. The prespecified two-point lower-bound criterion was met.
