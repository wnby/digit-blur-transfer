# Which Blurred Images Belong in the Same Calibration Pool?

**wu hao yang** · [Paper with experimental appendix](paper/main.pdf) · [Stage 1 results](analysis/results/summary.md) · [Stage 2 results](extension/results/stage2_summary.md)

An unlabeled calibration batch can help a frozen handwriting classifier cope with blur. Pooling several different blur widths weakens the correction for severely blurred images. For a mixed batch, this study selects the 64 calibration images closest to each query in normalized gradient energy and estimates a spectral correction from their powers.

| Prospective test | Baseline | Corrected | Gain in percentage points (95% paired interval) |
| --- | ---: | ---: | ---: |
| MNIST, one blur width; raw vs calibrated | 22.78% | 85.90% | +63.12 [62.26, 63.98] |
| USPS, one blur width; raw vs calibrated | 61.63% | 93.04% | +31.42 [29.14, 33.73] |
| Kuzushiji-MNIST, mixed widths; global vs local calibration | 62.28% | 76.03% | +13.75 [13.12, 14.38] |

The comparison uses 512 calibration images disjoint from the evaluation set and three CNN initializations. An image-level interval is conditional on these models and the fixed calibration pool. On homogeneous batches local selection reduced mean accuracy on all three datasets. With four times the training budget, supervised blur training substantially outperformed calibrated clean training on MNIST at the primary width. [Matched-count controls](extension/results/homogeneous_blocks_summary.csv) · [Training budget comparison](long_budget/results/budget_comparison.csv)

## Quick independent check

From this directory, the following commands recreate the core summaries and the paper's analytical figures from the distributed predictions. This path uses no original image downloads or GPU. A Python environment with NumPy, SciPy, Matplotlib and threadpoolctl is sufficient for these three commands.

```shell
python analysis/analyze.py --inputs runs --output analysis/results
python extension/local_calibration.py report
python paper/make_tables.py
```

The [per-seed table](analysis/results/primary_seeds.csv), [mixed-stream table](extension/results/stage2_per_seed.csv), and [complete grid](analysis/results/accuracy.csv) retain the underlying contrasts. The prediction archives contain evaluation labels/indices, calibration indices and outputs. The mixed-stream archives also retain per-query neighbor ranks and assigned widths.

## Reproduce predictions and training

The CNN environment used Python 3.9.13, PyTorch 2.8.0+cu128, NumPy 1.26.4, SciPy 1.13.1 and scikit-learn 1.6.1. Use `python -m pip install -r requirements.txt` with a compatible PyTorch wheel for your device. Commands below can use `--device cpu`. The independent OptDigits experiment was run with Python 3.12.4, NumPy 2.2.6, SciPy 1.15.3 and scikit-learn 1.6.1. Data provenance and processing are documented for [digit datasets](data_prep/DATA.md) and [KMNIST](extension/KMNIST.md). The data readers fetch and verify their original source archives.

```shell
python check_operators.py
python evaluate.py --device cpu
python extension/local_calibration.py self-test
python extension/local_calibration.py evaluate --device cpu
python extension/local_calibration.py report
python extension/homogeneous_controls.py --device cpu
```

All 21 standard-budget checkpoints and epoch logs are supplied in [runs/checkpoints](runs/checkpoints). The training scripts reuse complete checkpoints. To refit from scratch, give both commands a new empty directory via `--checkpoint-dir new_checkpoints`. Pass that directory to the evaluators with `--checkpoints new_checkpoints`.

```shell
python train_component/neural_training.py --datasets usps mnist --device cuda --checkpoint-dir new_checkpoints
python extension/train_kmnist.py --device cuda --checkpoint-dir new_checkpoints
```

- The [extended-budget script](long_budget/README.md) retrains all 18 controls from scratch using a separate checkpoint directory. Each saved extended-budget score can also be inspected from the included predictions and epoch logs.
- The [independent CPU audit](independent/audit_primary.py) reimplements the primary forward operator and inference, then compares each raw and calibrated prediction against the archived arrays. First obtain the data with the evaluator. The [audit results](independent/primary_audit.json) include model checksums and split-overlap checks.
- The [training-only diagnostics](noise_diagnostic/DESIGN.md) measure residual spectra and reconstruction RMSE. Run `python noise_diagnostic/measure_noise.py` and `python noise_diagnostic/cross_moment.py` after downloading the data.
- The [acquisition-order experiment](upstream/README.md) includes its own independent verification. It takes the [official OptDigits ZIP](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip) with a pinned hash. It checks that original bitmaps reproduce every released feature row before fitting.
- Rebuild the KMNIST illustration with `python extension/local_calibration.py gallery`. It uses three fixed rows and is distributed under [CC BY-SA 4.0 with attribution](extension/results/GALLERY_LICENSE.md).

## Paper and provenance

To rebuild the English PDF from its supplied figures and tables, enter [paper](paper) and run `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`. It uses the [official CVPR 2026 author kit](https://github.com/cvpr-org/author-kit/tree/12909ae437f6dbc7435069cfdb4ca44c18e6a02f).

The [first protocol](https://github.com/wnby/digit-blur-transfer/commit/ac01f832ba48b98970aa2fcae6c04174ff4e226a) precedes the MNIST/USPS evaluations. The [follow-up protocol](https://github.com/wnby/digit-blur-transfer/commit/bc4b6c747160418ecaa3f2cacf0ee89c43f04d50) records the focus rule and KMNIST endpoint after the stage-one failure and before scoring KMNIST. [ARIS workflow and review record](workflow/README.md)
