"""Pass published primary-endpoint values to the pinned ARIS deterministic evidence checker."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, data):
    (DIR/name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checker", type=Path, required=True, help="Path to the ARIS tools/evidence_check.py")
    args = parser.parse_args()
    evidence = {}
    for r in rows(ROOT/"analysis/results/contrasts.csv"):
        if r["status"] == "primary":
            evidence[r["dataset"]] = {k: r[v] for k,v in {
                "baseline":"reference_accuracy_pct","corrected":"method_accuracy_pct",
                "gain":"delta_pp","lower":"lower_95_pp","upper":"upper_95_pp"}.items()}
    ext = ROOT/"extension/results"
    c = next(r for r in rows(ext/"stage2_contrasts.csv") if r["inference"] == "primary")
    means = {r["method"]:r["accuracy_pct"] for r in rows(ext/"stage2_accuracy.csv")
             if (r["dataset"],r["seed"],r["condition"],r["relative_width"]) == ("kmnist","mean","mixed","all")}
    evidence["kmnist"] = dict(baseline=means["global512"],corrected=means["local64"],
                             gain=c["contrast_pp"],lower=c["lower_95_pp"],upper=c["upper_95_pp"])
    assert set(evidence) == {"mnist","usps","kmnist"}
    save("primary_evidence.json",evidence)
    claims = [{"id":f"{dataset}-{key}","value":value,"source":"workflow/primary_evidence.json"}
              for dataset,endpoint in evidence.items() for key,value in endpoint.items()]
    save("claims.json",claims)
    proc = subprocess.run([sys.executable,str(args.checker.resolve()),".","--batch","workflow/claims.json"],
                          cwd=ROOT,text=True,stdout=subprocess.PIPE,check=True)
    result = json.loads(proc.stdout)
    if result["summary"] != {"verified":15}:
        raise ValueError(result["summary"])
    save("evidence_precheck.json",result)
    print(result["summary"])


if __name__ == "__main__":
    main()
