"""Build the supplementary tables from the published score files."""
import argparse
import csv
from pathlib import Path


def load(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    dest = Path(__file__).resolve().parent / "tables"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=dest.parents[1])
    root = parser.parse_args().study
    dest.mkdir(parents=True, exist_ok=True)
    def write(name, rows):
        text = "\n".join(r if isinstance(r, str) else " & ".join(map(str,r))+r"\\" for r in rows)
        (dest/(name+".tex")).write_text(text+"\n", encoding="utf-8")

    stage1 = {(r["dataset"],r["boundary"],round(100*float(r["relative_width"])),r["precision"],r["method"]):
              float(r["accuracy_pct"]) for r in load(root/"analysis/results/accuracy.csv") if r["seed"]=="mean"}
    def a(d,b,w,q,m):
        return f"{stage1[d,b,w,q,m]:.2f}"
    rows = []
    for d in ("mnist","usps"):
        for q, label in (("f32","Float"),("q8","8-bit"),("q4","4-bit")):
            if rows:
                rows.append(r"\midrule" if q=="f32" else r"\addlinespace[2pt]")
            for w in (0,5,10,15,20):
                fields = [d.upper() if q=="f32" and not w else "",label if not w else "",f"{w/100:.2f}"]
                rows.append(fields+[a(d,"reflect",w,q,m) for m in
                        ("raw","pixel","fft","fft_noise","dct","dct_noise","known","pooled","matched")])
    write("grid",rows)
    rows=[r"\begin{center}\small\begin{tabular}{lrrrrrrrrr}\toprule",
          r"Periodic, $r=.15$, Q8 & Raw & Pixel & FFT & FFT+ & DCT & DCT+ & Known & Pooled & Matched\\\midrule"]
    methods=("raw","pixel","fft","fft_noise","dct","dct_noise","known","pooled","matched")
    for d in ("mnist","usps"):
        rows.append([d.upper()]+[a(d,"periodic",15,"q8",m) for m in methods])
    rows.extend([r"\bottomrule\end{tabular}\end{center}",
          r"\begin{center}\small\begin{tabular}{lrrrrrr}\toprule",
          r"Reflected, $r=.15$, Q8 & Same 32 & Same 128 & Same 512 & Mixed 512 & Logistic raw & Logistic DCT+\\\midrule"])
    for d in ("mnist","usps"):
        rows.append([d.upper()]+[a(d,"reflect",15,"q8",m) for m in
                    ("dct_n32","dct_n128","dct_noise","dct_mixed","log_raw","log_dct_noise")])
    rows.append(r"\bottomrule\end{tabular}\end{center}")
    write("additional",rows)
    local_dir=root/"extension/results"
    scores={(r["dataset"],r["condition"],r["relative_width"],r["method"]): (float(r["accuracy_pct"]),r["n_evaluation"])
            for r in load(local_dir/"stage2_accuracy.csv") if r["seed"]=="mean"}
    purity={(r["dataset"],r["relative_width"]):100*float(r["same_width_fraction"])
            for r in load(local_dir/"stage2_neighbor_purity.csv") if r["condition"]=="mixed"}
    rows=[]
    for d in ("mnist","usps","kmnist"):
        if rows:
            rows.append(r"\midrule")
        for w in ("0.00","0.05","0.10","0.15","0.20","all"):
            key=(d,"mixed",w)
            cells=[d.upper() if w=="0.00" else "",w.capitalize(),scores[key+("raw",)][1]]
            cells += [f"{scores[key+(m,)][0]:.2f}" for m in ("raw","global512","fixed64","local64","oracle")]
            rows.append(cells+[f"{purity[d,w]:.2f}"])
    write("local",rows)
    rows=[]
    for r in load(root/"analysis/results/primary_seeds.csv"):
        rows.append([r["dataset"].upper(),r["seed"],r["raw_correct"],r["calibrated_correct"],
                     r["fixed"],r["lost"],f"{float(r['delta_pp']):.2f}"])
    rows.append(r"\midrule")
    for r in load(local_dir/"stage2_per_seed.csv"):
        if r["condition"]=="mixed" and r["dataset"]=="kmnist":
            rows.append(["KMNIST",r["seed"],r["global_correct"],r["local_correct"],r["fixed"],r["lost"],
                         f"{float(r['delta_pp']):.2f}"])
    write("seeds",rows)
    write("homogeneous", ["At $r=.15$, the global and local accuracies were "+
          ", ".join(f"{scores[d,'homogeneous','all','global512'][0]:.2f}\\% and "
                    f"{scores[d,'homogeneous','all','local64'][0]:.2f}\\% on {d.upper()}"
                    for d in ("mnist","usps","kmnist")) + ", respectively."])
    upstream={(round(100*float(r["relative_width"])),r["stage"],r["method"]):float(r["accuracy_pct"])
              for r in load(root/"upstream/results/summary.csv")}
    write("upstream",[[f"{w/100:.2f}"]+
         [f"{upstream[w,s,m]:.2f}" for s in ("before_pool","after_pool")
          for m in ("raw","pixel_rms","dct_rms","dct_noise_compensated")] for w in (0,5,10,15,20)])
    noise={(r["dataset"],int(r["bits"]),r["band"]):float(r["ratio_to_nominal"])
           for r in load(root/"noise_diagnostic/noise_power.csv")}
    restore={(r["dataset"],int(r["bits"]),r["method"]):float(r["pixel_rmse"])
             for r in load(root/"noise_diagnostic/restoration.csv")}
    write("noise",[[d.upper(),q]+[f"{noise[d,q,b]:.3f}" for b in ("low","mid","high")]+
           [f"{restore[d,q,m]:.3f}" for m in ("raw","plain_dct","noise_dct","known_wiener")]
           for d in ("mnist","usps") for q in (8,4)])


if __name__ == "__main__":
    main()
