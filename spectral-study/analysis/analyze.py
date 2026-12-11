"""Summarize the frozen blur-calibration grid and draw the paper's three figures."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter


DATASETS = {"mnist": 10000, "usps": 2007}
SEEDS = (17, 29, 43)
WIDTHS = (0, 5, 10, 15, 20)
BITS = ("f32", "q8", "q4")
BASE = ("raw", "pixel", "dct", "dct_noise", "fft", "fft_noise", "known", "pooled", "matched")
EXTRA = ("dct_n32", "dct_n128", "dct_mixed", "log_raw", "log_dct_noise")
PRIMARY = ("reflect", 15, "q8")

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
                     "axes.linewidth": .65, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "xtick.major.width": .6, "ytick.major.width": .6, "pdf.fonttype": 42,
                     "font.family": "DejaVu Sans"})
INK = "#28323b"
TEAL = "#007e73"
BLUE = "#3971aa"
ORANGE = "#bd601d"
PURPLE = "#85568e"
PDF_META = {"CreationDate": None, "ModDate": None}


def keys():
    for width in WIDTHS:
        for precision in BITS:
            cell = ("reflect", width, precision)
            for method in BASE:
                yield (*cell, method)
    for method in EXTRA:
        yield (*PRIMARY, method)
    for method in BASE:
        yield ("periodic", 15, "q8", method)


def read_archive(dataset, path):
    with np.load(path, allow_pickle=False) as archive:
        missing = {"label", "seeds", "test_id", "calibration_id"} - set(archive.files)
        if missing:
            raise ValueError(f"{dataset}: missing metadata {sorted(missing)}")
        total = DATASETS[dataset]
        perm = np.random.default_rng(20261212).permutation(total)
        np.testing.assert_array_equal(np.sort(archive["test_id"]), np.sort(perm[512:]))
        np.testing.assert_array_equal(np.sort(archive["calibration_id"]), np.sort(perm[:512]))
        np.testing.assert_array_equal(archive["seeds"], SEEDS)
        label = archive["label"]
        if label.shape != (total - 512,) or label.dtype.kind not in "iu" or not np.all((label >= 0) & (label < 10)):
            raise ValueError(f"{dataset}: invalid label vector")
        correct = {}
        expected = set()
        for boundary, width, precision, method in keys():
            name = f"pred__{boundary}__r{width:02d}__{precision}__{method}"
            expected.add(name)
            pred = archive[name]
            num_models = 1 if method.startswith("log_") else len(SEEDS)
            if pred.shape != (num_models, len(label)) or pred.dtype.kind not in "iu" or not np.all((pred >= 0) & (pred < 10)):
                raise ValueError(f"{dataset}: invalid predictions for {name}")
            correct[boundary, width, precision, method] = pred == label[None, :]
        unexpected = {k for k in archive if k.startswith("pred__")} - expected
        if unexpected:
            raise ValueError(f"{dataset}: unrecognized prediction keys {sorted(unexpected)}")
    return correct


def paired_interval(correct_a, correct_b):
    # Each resampled unit contains both methods and every training seed for that digit.
    difference = (correct_a.astype(np.int8) - correct_b.astype(np.int8)).mean(axis=0)
    rng = np.random.default_rng(5617)
    estimates = np.empty(10000, dtype=np.float64)
    for start in range(0, len(estimates), 64):
        end = min(start + 64, len(estimates))
        idx = rng.integers(len(difference), size=(end - start, len(difference)))
        estimates[start:end] = difference[idx].mean(axis=1) * 100
    return np.percentile(estimates, (2.5, 97.5))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.8f}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def accuracy_rows(dataset, correct):
    output = []
    for (boundary, width, precision, method), hits in correct.items():
        info = dict(dataset=dataset, boundary=boundary, relative_width=width / 100,
                    precision=precision, method=method, n_test=hits.shape[1])
        ids = SEEDS if len(hits) == len(SEEDS) else ("deterministic",)
        for seed, one in zip(ids, hits):
            output.append(dict(**info, seed=seed, n_correct=int(one.sum()), accuracy_pct=100 * one.mean()))
        output.append(dict(**info, seed="mean", n_correct=hits.sum(axis=1).mean(), accuracy_pct=100 * hits.mean()))
    return output


def compare(dataset, cell, pair, correct, primary=False):
    boundary, width, precision = cell
    left, right = pair
    a, b = (correct[(*cell, method)] for method in pair)
    if a.shape != b.shape:
        raise ValueError(f"Unmatched training seeds in contrast {pair}")
    delta = 100 * (a.mean() - b.mean())
    low, high = paired_interval(a, b) if primary else ("", "")
    return dict(dataset=dataset, boundary=boundary, relative_width=width/100, precision=precision,
                method=left, reference=right, n_test=a.shape[1], n_models=a.shape[0],
                method_accuracy_pct=100*a.mean(), reference_accuracy_pct=100*b.mean(),
                delta_pp=delta, lower_95_pp=low, upper_95_pp=high,
                status="primary" if primary else "descriptive")


def summarize(dataset, correct):
    contrasts = []
    paired = []
    for boundary, width, precision, method in keys():
        if method != "raw":
            continue
        cell = (boundary, width, precision)
        pairs = [("dct_noise","raw"), ("dct_noise","dct"), ("fft_noise","fft"),
                 ("dct_noise","fft_noise"), ("dct_noise","pixel"), ("dct_noise","known"),
                 ("dct_noise","pooled"), ("dct_noise","matched")]
        if cell == PRIMARY:
            pairs.extend([("dct_n32","dct_noise"), ("dct_n128","dct_noise"),
                          ("dct_mixed","dct_noise"), ("log_dct_noise","log_raw")])
        for pair in pairs:
            is_primary = (cell == PRIMARY and pair == ("dct_noise", "raw"))
            contrasts.append(compare(dataset, cell, pair, correct, is_primary))
        if cell == PRIMARY:
            raw = correct[(*cell, "raw")]
            calibrated = correct[(*cell, "dct_noise")]
            for seed, a, b in zip(SEEDS, calibrated, raw):
                fixed = int((a & ~b).sum())
                lost = int((~a & b).sum())
                paired.append(dict(dataset=dataset, seed=seed, n_test=len(a),
                                   raw_correct=int(b.sum()), calibrated_correct=int(a.sum()),
                                   fixed=fixed, lost=lost, both_correct=int((a & b).sum()),
                                   both_wrong=int((~a & ~b).sum()),
                                   delta_pp=100 * (fixed - lost) / len(a)))
    return contrasts, paired


def clean_axes(ax, horizontal=True):
    ax.grid(axis="y" if horizontal else "x", color="#d8dddf", linewidth=.55)
    ax.tick_params(length=3, pad=2.7, colors=INK)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#808b94")


def percent_width_axis(ax):
    ax.set_xticks(np.arange(0, 21, 5))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel("Blur width / image side")
    ax.set_xlim(-.35, 20.35)


def upper_legend(fig, axes, cols, top):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52, top), ncol=cols,
               frameon=False, fontsize=7.7, handlelength=2.0, handletextpad=.4, columnspacing=1.15)


def plot_transfer(acc, directory):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.65), sharey=True)
    fig.subplots_adjust(left=.085, right=.985, top=.74, bottom=.23, wspace=.16)
    series = [
        ("raw", "Uncorrected", INK, "o", "--"),
        ("dct_noise", "DCT + noise correction", TEAL, "o", "-"),
        ("fft_noise", "FFT + noise correction", BLUE, "^", ":"),
        ("pooled", "Pooled training", ORANGE, "s", "-."),
        ("matched", "15%-blur training", PURPLE, "D", "--"),
    ]
    for ax, dataset in zip(axes, DATASETS):
        for method, label, color, marker, style in series:
            vals = [acc[dataset, "reflect", w, "q8", method] for w in WIDTHS]
            ax.plot(WIDTHS, vals, label=label, color=color, linestyle=style, linewidth=1.25,
                    marker=marker, markersize=3.6, markerfacecolor=color if method=="dct_noise" else "white",
                    markeredgewidth=.8, clip_on=False)
        clean_axes(ax)
        ax.axvline(15, linewidth=.7, color="#bcc4c8", linestyle=":", zorder=0)
        percent_width_axis(ax)
        ax.set_title(dataset.upper(), loc="left", fontweight="bold", pad=2)
        ax.set_ylim(0, 101.5)
        ax.set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Accuracy (%)")
    upper_legend(fig, axes, 3, 1.0)
    fig.savefig(directory / "width_accuracy.pdf", metadata=PDF_META)
    plt.close(fig)


def plot_precision(acc, directory):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.25), sharey=True)
    fig.subplots_adjust(left=.10, right=.985, top=.78, bottom=.25, wspace=.16)
    for ax, dataset in zip(axes, DATASETS):
        for precision, label, color, style, marker in (
            ("f32","Float32",INK,":","s"), ("q8","8-bit",TEAL,"-","o"), ("q4","4-bit",ORANGE,"--","^")
        ):
            vals = [acc[dataset,"reflect",w,precision,"dct_noise"] - acc[dataset,"reflect",w,precision,"dct"]
                    for w in WIDTHS]
            ax.plot(WIDTHS, vals, label=label, color=color, linewidth=1.3,
                    linestyle=style, marker=marker, markersize=3.8,
                    markerfacecolor="white" if precision!="q8" else color, markeredgewidth=.85)
        clean_axes(ax)
        ax.axhline(0, linewidth=.7, color="#919ba1", zorder=0)
        percent_width_axis(ax)
        ax.set_title(dataset.upper(), loc="left", fontweight="bold", pad=2)
    lower, upper = axes[0].get_ylim()
    axes[0].set_ylim(min(lower, -1.5), max(upper, 1.5))
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].set_ylabel("Correction gain (pp)")
    upper_legend(fig, axes, 3, 1.015)
    fig.savefig(directory / "precision_gain.pdf", metadata=PDF_META)
    plt.close(fig)


def plot_assumptions(acc, directory):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.45), sharey=True)
    fig.subplots_adjust(left=.09, right=.985, top=.80, bottom=.23, wspace=.25)
    a, b = axes
    for dataset, ink, marker in (("mnist",TEAL,"o"), ("usps",PURPLE,"s")):
        ds_name = dataset.upper()
        values = [acc[dataset,"reflect",15,"q8",m] for m in ("dct_n32","dct_n128","dct_noise")]
        a.plot([0,1,2],values, color=ink, label=ds_name, marker=marker, markersize=4, linewidth=1.3)
        a.scatter([3.2], [acc[dataset,"reflect",15,"q8","dct_mixed"]], color=ink,
                  facecolors="white", marker=marker, s=22, linewidth=.9, zorder=4)
        for j, boundary in enumerate(("reflect","periodic")):
            vals = [acc[dataset,boundary,15,"q8",m] for m in ("dct_noise","fft_noise")]
            pos = np.array([0,1])+2.35*j
            b.plot(pos, vals, color=ink, label=ds_name if j==0 else None,
                   marker=marker, markersize=4, linewidth=1.3)
    a.axvline(2.6, color="#9fabad", linestyle=":", linewidth=.8)
    a.set_title("Calibration batch", loc="left", fontweight="bold", pad=3)
    b.set_title("Boundary and correction basis", loc="left", fontweight="bold", pad=3)
    a.set_xticks([0,1,2,3.2],["32","128","512","Mixed\n512"])
    a.set_xlabel("Calibration images")
    a.set_xlim(-.22,3.42)
    b.set_xticks([0,1,2.35,3.35],["DCT","FFT","DCT","FFT"])
    b.text(.5, -.28, "Reflecting", transform=b.get_xaxis_transform(), ha="center", va="top", fontsize=7.4)
    b.text(2.85,-.28, "Periodic", transform=b.get_xaxis_transform(), ha="center", va="top", fontsize=7.4)
    b.set_xlim(-.32,3.67)
    a.set_ylabel("Accuracy (%)")
    a.set_ylim(0,101.5)
    a.set_yticks([0,25,50,75,100])
    for ax in axes:
        clean_axes(ax)
    upper_legend(fig, axes, 2, 1.015)
    fig.savefig(directory / "calibration_boundary.pdf", metadata=PDF_META)
    plt.close(fig)


def write_summary(path, primary, acc):
    lines = ["# Frozen-protocol results", "",
             "The primary comparison uses reflecting heat blur at a width of 15% of the image side, "
             "8-bit rounding, and 512 unlabeled calibration images. Each test image contributes the "
             "mean paired correctness difference across three CNN seeds. Intervals are percentiles of "
             "10,000 image bootstrap resamples and condition on the fixed models and calibration set.", "",
             "| Dataset | Test digits | Raw (%) | DCT + correction (%) | Gain (pp) | 95% interval (pp) |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in primary:
        lines.append(f"| {row['dataset'].upper()} | {row['n_test']} | {row['reference_accuracy_pct']:.2f} | "
                     f"{row['method_accuracy_pct']:.2f} | {row['delta_pp']:+.2f} | "
                     f"[{row['lower_95_pp']:.2f}, {row['upper_95_pp']:.2f}] |")
    both_positive = all(r["lower_95_pp"] > 0 for r in primary)
    two_point = all(r["lower_95_pp"] > 2 for r in primary)
    lines.extend(["", f"The prespecified replication criterion was {'met' if both_positive else 'not met'}. "
                  f"The lower confidence limit exceeded two points in "
                  f"{'both datasets' if two_point else 'fewer than two datasets'}.", "",
                  "## Secondary checks", "",
                  "The following signed differences in percentage points are descriptive. "
                  "Each row compares predictions on the same evaluation digits and fixed training seeds.", "",
                  "| Contrast at the primary width | MNIST | USPS |",
                  "| --- | ---: | ---: |"])
    reported = (
        ("Noise compensation versus plain DCT, Q8", "reflect","q8","dct_noise","dct"),
        ("Noise compensation versus plain DCT, Q4", "reflect","q4","dct_noise","dct"),
        ("DCT versus FFT, Q8 reflecting", "reflect","q8","dct_noise","fft_noise"),
        ("DCT versus FFT, Q8 periodic", "periodic","q8","dct_noise","fft_noise"),
        ("Mixed-width versus same-width calibration, Q8", "reflect","q8","dct_mixed","dct_noise"),
        ("32 versus 512 calibration images, Q8", "reflect","q8","dct_n32","dct_noise"),
        ("Calibrated clean CNN versus pooled training, Q8", "reflect","q8","dct_noise","pooled"),
        ("Calibrated clean CNN versus width-matched training, Q8", "reflect","q8","dct_noise","matched"),
        ("Calibrated versus uncorrected logistic regression, Q8", "reflect","q8","log_dct_noise","log_raw"),
    )
    for title, bd, precision, lhs, rhs in reported:
        vals = [acc[ds,bd,15,precision,lhs] - acc[ds,bd,15,precision,rhs] for ds in DATASETS]
        lines.append(f"| {title} | {vals[0]:+.2f} | {vals[1]:+.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Directory containing mnist.npz and usps.npz")
    parser.add_argument("--output", type=Path, required=True, help="Destination for CSV summaries and figure PDFs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    accuracies, contrasts, paired = [], [], []
    index = {}
    for dataset in DATASETS:
        correct = read_archive(dataset, args.inputs / f"{dataset}.npz")
        accuracies.extend(accuracy_rows(dataset, correct))
        comparisons, paired_counts = summarize(dataset, correct)
        contrasts.extend(comparisons)
        paired.extend(paired_counts)
        index.update({(dataset, *key):100 * hits.mean() for key, hits in correct.items()})
    write_csv(args.output / "accuracy.csv", accuracies)
    write_csv(args.output / "contrasts.csv", contrasts)
    write_csv(args.output / "primary_seeds.csv", paired)
    plot_transfer(index, args.output)
    plot_precision(index, args.output)
    plot_assumptions(index, args.output)
    rows = [r for r in contrasts if r["status"] == "primary"]
    write_summary(args.output / "summary.md", rows, index)
    threshold_pass = all(r["lower_95_pp"] > 2 for r in rows)
    print("Paired image bootstrap for the two primary comparisons (95% intervals)")
    for r in rows:
        print(f'{r["dataset"].upper()}: {r["reference_accuracy_pct"]:.2f}% to {r["method_accuracy_pct"]:.2f}%, '
              f'{r["delta_pp"]:+.2f} pp [{r["lower_95_pp"]:.2f}, {r["upper_95_pp"]:.2f}].')
    print(f"Both lower limits exceed zero: {all(r['lower_95_pp'] > 0 for r in rows)}")
    print(f"Both lower limits exceed two percentage points: {threshold_pass}")


if __name__ == "__main__":
    main()
