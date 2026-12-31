"""Check the exported tables against the numerical rows in the revised SI."""

from pathlib import Path
import argparse
import csv
import re

import numpy as np

from collect import audit


def values(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check(out, data=None):
    out.mkdir(parents=True, exist_ok=False)
    if data is None:
        data = Path(__file__).resolve().parents[3] / "data"
    if not (data / "COMPLETE").is_file():
        raise ValueError("Incomplete station-v2 export")
    si = (data / "printed_rows.tex").read_text()
    version = "station-v2"
    revised = r"\multicolumn{2}{c}" in si.split("%<*gaussianMatrix>")[1].split("%</gaussianMatrix>")[0]
    scores_label, matrix_label = ("S8", "S9") if revised else ("S9", "S10")
    block = si.split("%<*scoresTable>")[1].split("%</scoresTable>")[0]
    old = []
    for line in block.splitlines():
        if "&" in line and re.search(r"-?\d+\.\d+", line) and len(line.split("&")) == 7:
            old.append([float(re.search(r"-?\d+\.\d+", v)[0]) for v in line.split("&")[2:]])
    scores = {(r["case"], r["method"]): r for r in values(data / "table_s9.csv")}
    cases = [fam + "_" + r[0] for fam in ("gaussian", "square") for r in audit.CASES] + ["mean"]
    fields = ["NSE", "KGE", "RMSE_x1000", "amplitude_accuracy", "location_S9_m"]
    new = [[float(scores[case, m][f]) for f in fields] for case in cases for m in audit.METHODS]
    if len(old) != 36 or not np.all(abs(np.array(old) - new) <= [0.0005, 0.0005, 0.0005, 0.0005, 0.05]):
        raise ValueError(f"Table {scores_label} mismatch")
    block = si.split("%<*gaussianMatrix>")[1].split("%</gaussianMatrix>")[0]
    rows = values(data / "table_s10.csv")
    checked = 0
    for line in block.splitlines():
        if re.match(r"^\s*0\.\d+\s*&", line):
            nums = np.array(list(map(float, re.findall(r"\d+\.\d+", line))))
            group = sorted(
                (r for r in rows if float(r["amplitude"]) == nums[0]), key=lambda r: float(r["sigma_m"])
            )
            calc = [float(r[k]) for k in ("first_max_m", "width_ratio") for r in group]
            metrics = nums[1:].reshape((4, 2)).T.ravel() if revised else nums[1:]
            if len(calc) != 8 or not np.all(abs(metrics - calc) <= [0.05] * 4 + [0.005] * 4):
                raise ValueError(f"Table {matrix_label} mismatch")
            checked += len(calc)
    if checked != 32:
        raise ValueError(f"Table {matrix_label} incomplete")
    report = f"{version} {scores_label} 180/180 and {matrix_label} 32/32 match at printed precision"
    (out / "printed_check.txt").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    check(args.new_directory, args.data)
