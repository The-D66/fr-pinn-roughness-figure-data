"""Render WRR numeric table bodies into a new staging directory after checking the old edition."""

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from collect import HERE, SI, U2, audit


def rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def decimal(x, digits=3):
    x = float(x)
    if not np.isfinite(x):
        raise ValueError("Non-finite table value")
    text = f"{x:.{digits}f}"
    return text.lstrip("-") if float(text) == 0 else text


def sci(x):
    m, e = f"{float(x):.2e}".split("e")
    return "$" + m + r"\times10^{" + str(int(e)) + "}$"


def sign(x):
    value = decimal(x)
    return "$" + value + "$" if value.startswith("-") else value


def tv_scores(data):
    results = {}
    if data:
        for row in rows(data / "profile_metrics.csv"):
            if row["method"] == "4D-Var":
                results[row["id"]] = (float(row["gated_nse"]), float(row["gated_first_max_m"]))
    else:
        for shape in ("gaussian", "square"):
            for case, a, sd in audit.CASES:
                if case not in ("sharp", "extreme"):
                    continue
                truth = audit.reference(4200, a, sd, shape)
                for lam in (5, 10, 20):
                    name = f"{shape[0]}_{case}_s42" + (f"_lam{lam}" if lam != 10 else "")
                    profile = audit.smooth_if_needed(audit.profile(SI / f"sib_{name}_npred.npy"))
                    results["var_" + name] = (
                        audit.nse(truth, profile),
                        abs(audit.X[np.argmax(profile)] - 4200),
                    )
    return results


def render(data=None, *, grouped=False):
    if data is not None and not (data / "COMPLETE").is_file():
        raise ValueError("A complete results export is required")
    tables = data or HERE / "archived"
    windows = json.loads(
        (
            data / "forward_windows.json" if data else HERE.parent / "wrr_figs/out/table3_recompute.json"
        ).read_text()
    )["windows"]
    output = {}
    out = output["forwardMetricsTable"] = []
    for var in ("h", "Q"):
        for key in ("full", "pm3sigma"):
            r = windows[key][var]
            units = r"~m" if var == "h" else r"~m$^3$~s$^{-1}$"
            out.append(
                [decimal(r[k], 4 if var == "h" else 3) + units for k in ("rmse", "mae")]
                + [sign(r[k]) for k in ("nse", "kge")]
            )
    out = output["windowTable"] = []
    for key in ("full", "pm3sigma", "pm5sigma", "fixed_3000_6000"):
        vals = []
        for var in ("h", "Q"):
            r = windows[key][var]
            vals.extend([sci(r["rmse"]), sci(r["mae"]), sign(r["nse"]), sign(r["kge"])])
        out.append(vals)
    (baseline,) = rows(tables / "table3_standard_gaussian.csv")
    output["baselineTable"] = [
        [
            sci(baseline["RMSE"]),
            sci(baseline["MAE"]),
            sign(baseline["NSE"]),
            sign(baseline["KGE"]),
            decimal(baseline["first_max_m"], 1),
            sci(baseline["peak_abs"]),
        ]
    ]
    fr = rows(data / "fr_sensitivity_s42.csv" if data else U2 / "si/tables/fr_sensitivity_s42.csv")
    index = {(v["parameter"], v["case"], float(v["value"])): v for v in fr}
    if len(index) != 60 or len(fr) != 60:
        raise ValueError("Duplicate or missing FR sensitivities")
    output["frSensitivityRows"] = []
    output["costToleranceRows"] = []
    for p, cases, values in [
        ("kernel", ("g_standard", "s_standard"), (1, 5, 10, 20)),
        ("alpha", ("g_sharp", "s_sharp"), (0, 0.15, 0.25, 0.35)),
        ("smoothing", ("g_flat", "s_flat"), (200, 300, 400)),
        ("tv", ("g_standard", "g_flat"), (0, 0.005, 0.05)),
        (
            "delta_pct",
            [f"{family}_{case}" for family in ("g", "s") for case, _, _ in audit.CASES],
            (0, 5, 10, 20),
        ),
    ]:
        for case in cases:
            vals = []
            for value in values:
                r = index[p, case, value]
                if grouped:
                    vals.extend([sign(r["nse"]), decimal(r["peak_error"])])
                else:
                    vals.append(sign(r["nse"]) + " / " + decimal(r["peak_error"]))
            output["costToleranceRows" if p == "delta_pct" else "frSensitivityRows"].append(vals)
    tv = tv_scores(data)
    out = output["tvTableRows"] = []
    for fam in ("g", "s"):
        for case in ("sharp", "extreme"):
            base = f"var_{fam}_{case}_s42"
            scores = [tv[base + suffix] for suffix in ("_lam5", "", "_lam20")]
            out.append([sign(r[0]) for r in scores] + [decimal(r[1], 0) for r in scores])
    scores = {(r["case"], r["method"]): r for r in rows(tables / "table_s9.csv")}
    out = output["scoresTable"] = []
    fields = ("NSE", "KGE", "RMSE_x1000", "amplitude_accuracy", "location_S9_m")
    for name in [f"{fam}_{case}" for fam in ("gaussian", "square") for case, _, _ in audit.CASES] + [
        "mean"
    ]:
        values = np.array([[float(scores[name, m][field]) for field in fields] for m in audit.METHODS])
        best = (values * np.array([1, 1, -1, 1, -1])).max(axis=0) * np.array([1, 1, -1, 1, -1])
        for row in values:
            vals = []
            for i, x in enumerate(row):
                v = decimal(x, 1 if i == 4 else 3)
                if name != "mean" and x == best[i]:
                    v = r"\mathbf{" + v + "}"
                vals.append("$" + v + "$")
            out.append(vals)
    grid = {(float(r["amplitude"]), float(r["sigma_m"])): r for r in rows(tables / "table_s10.csv")}
    output["gaussianMatrix"] = [
        [
            decimal(grid[a, sd][k], digits)
            for k, digits in (("first_max_m", 1), ("width_ratio", 2))
            for sd in (20, 100, 300, 1000)
        ]
        for a in (0.02, 0.05, 0.08, 0.12)
    ]
    if grouped:
        # Each parameter value spans two outcomes in the revised SI.
        for key in ("tvTableRows", "gaussianMatrix"):
            for row in output[key]:
                n = len(row) // 2
                row[:] = [cell for pair in zip(row[:n], row[n:]) for cell in pair]
    return output


def replace_rows(text, tag, old, new, changes):
    start, end = "%<*" + tag + ">", "%</" + tag + ">"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError("Missing unique table tag " + tag)
    before, middle = text.split(start)
    middle, after = middle.split(end)
    lines = middle.split("\n")
    row = 0
    for n, line in enumerate(lines):
        if "&" not in line or r"\\" not in line:
            continue
        cells, rest = line.rsplit(r"\\", 1)
        parts = cells.split("&")
        if tag in ("frSensitivityRows", "costToleranceRows", "tvTableRows", "gaussianMatrix") and r"\multicolumn" in cells:
            continue
        if not any(re.search(r"\d+\.\d+", v) for v in parts[1:]):
            continue
        if row >= len(old):
            raise ValueError("Unexpected row " + line)
        first = 2 if tag in ("scoresTable", "forwardMetricsTable") else 1
        vals = old[row]
        for j, (previous, updated) in enumerate(zip(vals, new[row], strict=True)):
            idx = first + j
            cell = parts[idx]
            if cell.strip() != previous:
                raise ValueError(
                    f"{tag} row {row + 1} field {j + 1}, found {cell.strip()!r}, expected {previous!r}"
                )
            changes.append([tag, row + 1, j + 1, previous, updated])
            parts[idx] = cell.replace(previous, updated, 1)
        lines[n] = "&".join(parts) + r"\\" + rest
        row += 1
    if row != len(old) or row != len(new):
        raise ValueError((tag, row, len(old), len(new)))
    return before + start + "\n".join(lines) + end + after


def stage(paper, out, data=None, previous=None):
    files = {name: (paper / name).read_text() for name in ("main.tex", "main_marked.tex", "SI.tex")}
    grouped = r"\multicolumn{2}{c}" in files["SI.tex"].split("%<*gaussianMatrix>")[1].split("%</gaussianMatrix>")[0]
    old = render(previous, grouped=grouped)
    new = render(data, grouped=grouped) if data else old
    changes = []
    for tag in old:
        names = (
            ("main.tex", "main_marked.tex")
            if tag in ("forwardMetricsTable", "baselineTable")
            else ("SI.tex",)
        )
        for name in names:
            files[name] = replace_rows(
                files[name], tag, old[tag], new[tag], changes if name != "main_marked.tex" else []
            )
    count = sum(2 if " / " in r[3] else 1 for r in changes)
    if count != 410:
        raise ValueError(count)
    out.mkdir(parents=True, exist_ok=False)
    for name, text in files.items():
        (out / name).write_text(text)
    with (out / "table_changes.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["tag", "row", "column", "before", "after"])
        writer.writerows(changes)
    print(len(old), "tables,", count, "numbers,", sum(r[3] != r[4] for r in changes), "cells changed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paper", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--previous", type=Path, help="Verify the source against this export before replacing table cells")
    args = ap.parse_args()
    stage(args.paper, args.out, args.data, args.previous)
