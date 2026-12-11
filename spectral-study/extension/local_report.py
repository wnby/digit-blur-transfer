"""Reconstruct local calibration scores and neighbor purity from the prediction archives."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from local_calibration import DATA, SEEDS, WIDTHS, NEIGHBORS, split

METHODS = {"mixed": ("raw", "global512", "fixed64", "local64", "oracle"),
           "homogeneous": ("global512", "local64")}


def percentile_interval(local, baseline):
    signed = (local.astype(np.int8) - baseline.astype(np.int8)).mean(axis=0)
    rng = np.random.default_rng(5617)
    boot = np.empty(10000)
    for i in range(0, len(boot), 64):
        j = min(len(boot), i+64)
        indices = rng.integers(len(signed), size=(j-i,len(signed)))
        boot[i:j] = 100 * signed[indices].mean(axis=1)
    return np.percentile(boot,[2.5,97.5])


def inspect(dataset, path):
    accuracy, purity, contrasts, seeds = [], [], [], []
    with np.load(path, allow_pickle=False) as data:
        n = 2007 if dataset == "usps" else 10000
        refs, ids = split(n)
        np.testing.assert_array_equal(refs, data["calibration_id"])
        np.testing.assert_array_equal(ids, data["test_id"])
        np.testing.assert_array_equal(SEEDS, data["seeds"])
        label = data["label"]
        if label.shape != (len(ids),) or not np.all((label>=0)&(label<10)):
            raise ValueError("Invalid test labels")
        if len(json.loads(data["sha256_json"].item())) < 5:
            raise ValueError("Missing source or checkpoint checksums")
        for condition, methods in METHODS.items():
            def field(name):
                return data[f"{condition}__{name}"]
            cw, ew = field("calibration_width"), field("evaluation_width")
            expected_cw = WIDTHS[np.arange(len(refs))%5] if condition=="mixed" else np.full(len(refs),15)
            expected_ew = WIDTHS[np.arange(len(ids))%5] if condition=="mixed" else np.full(len(ids),15)
            np.testing.assert_array_equal(cw, expected_cw)
            np.testing.assert_array_equal(ew, expected_ew)
            neighbor = field("neighbor_calibration_rank")
            assert neighbor.shape == (len(ids), NEIGHBORS)
            assert np.all((neighbor>=0) & (neighbor<len(refs)))
            assert np.all(np.diff(np.sort(neighbor,axis=1),axis=1)>0)
            cal_score, eval_score = field("calibration_focus"), field("evaluation_focus")
            ranks = np.arange(len(refs))
            # Independent check of the full ordering: distance is primary, rank breaks ties.
            for query, selected in zip(eval_score, neighbor):
                best = np.lexsort((ranks, np.abs(cal_score - query)))[:NEIGHBORS]
                if not np.array_equal(best, selected):
                    raise ValueError(f"Neighbor selection mismatch in {dataset}/{condition}")
            same = np.sum(cw[neighbor] == ew[:,None],axis=1)
            width_counts = np.stack([np.sum(cw[neighbor]==w,axis=1) for w in WIDTHS],axis=1)
            np.testing.assert_array_equal(width_counts,field("neighbor_width_counts"))
            hit = {}
            for method in methods:
                p = field("pred_"+method)
                if p.shape!=(len(SEEDS),len(ids)) or not np.all((p>=0)&(p<10)):
                    raise ValueError(f"Prediction schema differs: {dataset}/{condition}/{method}")
                hit[method] = p == label
            widths = [None, *WIDTHS] if condition=="mixed" else [None]
            for width in widths:
                mask = np.ones(len(ids),bool) if width is None else ew==width
                group = "all" if width is None else f"{width/100:.2f}"
                info = dict(dataset=dataset, condition=condition, relative_width=group,
                            n_evaluation=int(mask.sum()))
                purity.append(dict(**info, n_neighbors=NEIGHBORS, same_width_fraction=float(same[mask].mean()/NEIGHBORS)))
                for method, matrix in hit.items():
                    selected = matrix[:,mask]
                    for seed, row in zip(SEEDS,selected):
                        accuracy.append(dict(**info, method=method, seed=seed,
                                             n_correct=int(row.sum()), accuracy_pct=100*row.mean()))
                    accuracy.append(dict(**info, method=method, seed="mean",
                                         n_correct=selected.sum(axis=1).mean(), accuracy_pct=100*selected.mean()))
                a, b = hit["local64"][:,mask], hit["global512"][:,mask]
                primary = dataset=="kmnist" and condition=="mixed" and width is None
                lo, hi = percentile_interval(a,b) if primary else ("","")
                contrasts.append(dict(**info, method="local64", reference="global512",
                                      contrast_pp=100*(a.mean()-b.mean()), lower_95_pp=lo,
                                      upper_95_pp=hi, inference="primary" if primary else "descriptive"))
                if width is None:
                    for seed, x, y in zip(SEEDS,a,b):
                        fixed = int((x & ~y).sum())
                        lost = int((~x & y).sum())
                        seeds.append(dict(**info, seed=seed, global_correct=int(y.sum()),local_correct=int(x.sum()),
                                          fixed=fixed, lost=lost, delta_pp=100*(fixed-lost)/len(x)))
    return accuracy, purity, contrasts, seeds


def write_csv(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k:f"{v:.8f}" if isinstance(v,(float,np.floating)) else v for k,v in row.items()})


def make_figure(path, acc):
    plt.rcParams.update({"font.size":8, "axes.labelsize":8, "axes.titlesize":9,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.linewidth":.65, "axes.axisbelow":True, "xtick.labelsize":7.5,
                         "ytick.labelsize":7.5, "pdf.fonttype":42})
    fig, (a,b) = plt.subplots(1,2,figsize=(6.75,2.45),sharey=True,
                              gridspec_kw={"width_ratios":[1.1,1]})
    fig.subplots_adjust(left=.085,right=.985,top=.77,bottom=.24,wspace=.18)
    style = [("global512","Global (512)","#3b4754","o","--"),
             ("local64","Focus neighbors (64)","#007e73","o","-"),
             ("oracle","Known-width group","#ac5a1f","s",":")]
    for j,(method,label,color,marker,ls) in enumerate(style):
        y=[acc["kmnist","mixed",f"{w/100:.2f}",method] for w in WIDTHS]
        a.plot(WIDTHS,y,linestyle=ls,label=label,color=color,marker=marker,
               markersize=3.9,markerfacecolor=color if j==1 else "white",markeredgewidth=.8,linewidth=1.35)
        x=np.arange(len(DATA))+(j-1)*.16
        groups=[acc[ds,"mixed","all",method] for ds in DATA]
        b.scatter(x,groups, marker=marker,s=24,facecolors=color if j==1 else "white",
                  edgecolors=color,linewidths=1.05,zorder=3)
    for ax,title in ((a,"KMNIST at each blur width"),(b,"Accuracy across mixed widths")):
        ax.set_title(title,loc="left",fontweight="bold",pad=4)
        ax.grid(axis="y",color="#d8dddf",linewidth=.55)
        ax.tick_params(length=3,pad=2.5,width=.6)
    a.set_xlabel("Blur width / image side")
    a.set_xticks(WIDTHS,[f"{w}%" for w in WIDTHS])
    a.set_ylabel("Accuracy (%)")
    a.set_ylim(0,102)
    a.set_yticks([0,25,50,75,100])
    b.set_xticks(range(len(DATA)),[x.upper() for x in DATA])
    b.set_xlim(-.45,2.45)
    fig.legend(*a.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.52,.995),ncol=3,
               frameon=False,handlelength=2.1,columnspacing=1.4,handletextpad=.45)
    fig.savefig(path,metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def report(output, datasets):
    output = Path(output)
    all_rows = [[],[],[],[]]
    for dataset in datasets:
        tables = inspect(dataset,output/f"stage2_{dataset}.npz")
        for target,table in zip(all_rows,tables):
            target.extend(table)
    accuracy, purity, contrasts, seeds = all_rows
    for name, table in zip(("accuracy", "neighbor_purity", "contrasts", "per_seed"), all_rows):
        write_csv(output/f"stage2_{name}.csv",table)
    acc = {(r["dataset"],r["condition"],r["relative_width"],r["method"]):r["accuracy_pct"]
           for r in accuracy if r["seed"]=="mean"}
    pu = {(r["dataset"],r["condition"],r["relative_width"]):r["same_width_fraction"] for r in purity}
    lines = ["# Focus-conditioned calibration", "",
             "| Dataset | Raw | Global 512 | Fixed 64 | Local 64 | Known width | Local - global (pp) | Same-width neighbors (%) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for ds in datasets:
        scores = [acc[ds,"mixed","all",key] for key in METHODS["mixed"]]
        vals = [*scores,scores[3]-scores[1],100*pu[ds,"mixed","all"]]
        lines.append("| "+ds.upper()+" | "+" | ".join(f"{v:.2f}" for v in vals)+" |")
    lines.extend(["", "All accuracies are percentages averaged over the three frozen CNNs. "
                  "The known-width reference receives the true condition of calibration and evaluation images. "
                  "Neighbor purity is the proportion of selected calibration images sharing the query width."])
    for row in contrasts:
        if row["inference"]=="primary":
            result = "met" if row["lower_95_pp"]>2 else "not met"
            lines.extend(["",f"KMNIST prospective effect: {row['contrast_pp']:+.2f} pp, "
                          f"95% paired bootstrap interval [{row['lower_95_pp']:.2f}, {row['upper_95_pp']:.2f}]. "
                          f"The prespecified two-point lower-bound criterion was {result}."])
    (output/"stage2_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines))
    if set(datasets)==set(DATA):
        make_figure(output/"stage2_focus.pdf",acc)
