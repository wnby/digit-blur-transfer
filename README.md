# How Far Does Blur Augmentation Transfer in Handwritten Digit Recognition?

**wu hao yang** · [English paper (PDF)](paper/main.pdf) · [Complete results](results/results.csv) · [Per-image predictions](results/predictions.csv)

Does training on one amount of blur help a classifier recognize handwriting at a different blur level? This experiment trains on the clean UCI optical digits and copies blurred with a Gaussian width of 0.8 input cells. It evaluates two fixed classifiers on the official 1,797 held-out test digits at six widths.

At the primary test width of 1.2, augmentation raises SVM accuracy from **65.89% to 87.09%**. It fixes 412 errors and introduces 31. At 2.0, the same change lowers SVM accuracy from **40.12% to 31.22%**, while logistic regression improves from **11.91% to 36.78%**. All reported widths refer to smoothing the already aggregated 8×8 input.

## Reproduce the experiment

Tested with Python 3.12.4 on CPU. From the root of the repository, run these commands in a Python environment:

```shell
python -m pip install -r requirements.txt
python experiment.py
python verify_results.py
python make_figures.py
```

The two unmodified UCI splits are included with attribution and SHA-256 hashes in [data/README.md](data/README.md). The experiment checks each file before fitting and will download a missing split from UCI. A fresh run writes [results/results.csv](results/results.csv) and [results/predictions.csv](results/predictions.csv). To preserve the distributed CSVs, use `python experiment.py --output-dir rerun` and compare the new files. The figure script writes both plots under [paper/figures](paper/figures).

The two training conditions use equal total sample weight. The six test views of a digit share the original test row number. In the results file, `gain_pp` is augmented minus clean accuracy in percentage points. Confidence limits use a paired image-level bootstrap with 10,000 resamples. They condition on the fitted models and do not quantify writer-level variation. The study design and fixed model settings are in [protocol.md](protocol.md).

## Build the paper

The compiled [paper](paper/main.pdf) is included. To rebuild it, use a LaTeX installation with the standard CVPR dependencies and BibTeX.

```shell
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The manuscript uses the official [CVPR 2026 LaTeX author kit](https://github.com/cvpr-org/author-kit/tree/12909ae437f6dbc7435069cfdb4ca44c18e6a02f). Source references are in [references.bib](paper/references.bib).

## ARIS workflow

This coursework used the Codex version of [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/ae2e4ae49d12ed8cce01f4927c43c7ade97271df) to link the paper plan and claims to experimental evidence. The [workflow record](workflow/README.md) identifies the steps used, the machine check, the fresh-context reviews, and the resulting edit.
