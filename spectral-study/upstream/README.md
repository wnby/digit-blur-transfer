# Blur before or after block averaging

This exploratory comparison evaluates OptDigits on the official writer-disjoint split. It uses the original 32 × 32 binary samples released in the [UCI archive](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip). The original dataset by E. Alpaydin and C. Kaynak is available under CC BY 4.0. [Dataset record](https://doi.org/10.24432/C50P49)

The two pipelines use equal fractional blur widths. In one, reflective heat blur acts on the 32 × 32 bitmap before 4 × 4 block averaging. In the other, the same type of blur acts on the 8 × 8 block averages. Q8 rounding is applied to the final 8 × 8 grid in both pipelines. Equal fractional widths do not ensure equal filters after subsampling. The DCT on the 8 × 8 observed grid exactly diagonalizes the latter heat operator in unquantized arithmetic. The first pipeline also mixes within-block information.

All 3,823 unrounded training grids are reconstructed from the bitmaps and train a single multinomial logistic classifier. Of 1,797 original test rows, 512 provide only input moments for the calibrator; the remaining 1,285 provide all reported predictions. The 512 calibration row IDs are the first entries of `np.random.default_rng(20261212).permutation(1797)`. This split and every model coefficient remain fixed across both pipelines and all five blur widths.

## Reproduce

Use NumPy, SciPy, scikit-learn and threadpoolctl. The raw archive reader requires gzip with UNIX compress support, or the Python package `unlzw3`. From the directory containing `upstream` and `writers`, run:

```shell
python upstream/run_upstream.py --archive path/to/optdigits.zip
python upstream/verify_upstream.py --archive path/to/optdigits.zip
python upstream/paired_uncertainty.py
```

`results/metadata.json` records source and result digests. The verification script checks all reported accuracies against the saved predictions and reimplements the transforms using a dense matrix exponential for reflective heat and an explicit cosine basis. It refits the classifier on the published 8 × 8 features and compares each independent prediction. The paired summary uses 10,000 resamples of the 1,285 evaluation rows; intervals condition on this model and calibration set. A writer-level interval cannot be calculated from the provided individual records.
