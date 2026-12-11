# Which Blurred Images Belong in the Same Calibration Pool?

**wu hao yang** · [Download the English paper](spectral-study/paper/main.pdf) · [Code, data provenance and reproduction instructions](spectral-study/README.md)

The study tests which unlabeled images should be used to correct blurred handwriting before classification. A study on MNIST and USPS exposed a failure of global spectral calibration on mixed blur widths. A separately specified evaluation on Kuzushiji-MNIST tested a query-specific repair. With 64 focus-matched neighbors, recognition improved from **62.28% to 76.03%** over using the entire mixed pool. The same selection had a small cost when every image shared one width.

The repository includes the compiled paper, prospective protocols, trained standard-budget models, predictions for every query and seed, and independent numerical audits.

- [Paper and complete numerical appendix](spectral-study/paper/main.pdf)
- [Homogeneous-blur results](spectral-study/analysis/results/summary.md) and [mixed-blur results](spectral-study/extension/results/stage2_summary.md)
- [Code and ARIS workflow](spectral-study/README.md)

The earlier [exploratory OptDigits paper](paper/main.pdf) and its [original code and results](https://github.com/wnby/digit-blur-transfer/tree/199ac3c6a559daab3358efd99921d4261e2ae2d0) are retained for comparison.
