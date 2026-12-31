"""Verify each schedule's training endpoints, selection rule and downstream operations."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

import workflow as w
from wrr_gn import concentration


def selected_step(rows):
    """Recover the first strict minimum among the recorded Step B candidates."""
    if len(rows) != 120:
        raise ValueError("Expected 40 checkpoints per cycle")
    best, selected = np.inf, None
    for i, row in enumerate(rows):
        cycle = 1 + i // 40
        step = cycle * 8000 - 1999 + 50 * (i % 40)
        value = float(row["proxy"])
        if (
            int(row["cycle"]) != cycle
            or int(row["step_1based"]) != step
            or not np.isfinite(value)
            or value != float(row["pde"]) + float(row["observation"])
            or int(row["new_best"]) != int(value < best)
        ):
            raise ValueError(f"Inconsistent checkpoint evidence at step {step}")
        if value < best:
            best, selected = value, step
    return selected, best


def training_schedule(data, key, meta):
    joint = key == "fr_u2b_b_a001_g_std_s42"
    ends = (6000,) if joint else (8000, 16000, 24000)
    cycles = [(v["cycle"], v["epoch"]) for v in meta["cycles_timing"]]
    if (meta["config"]["cross_training"] != (not joint) or meta["epochs"] != ends[-1]
            or cycles != list(enumerate(ends, start=1))):
        raise ValueError("Training schedule mismatch for " + key)
    history = data / "selection_history.csv"
    if joint:
        # This historical ablation optimizes both heads for one steady cycle.
        if (meta["selected_step"] is not None or meta["proxy_min"] is not None
                or history.exists() or meta["config"]["epochs_per_step_A"] != 6000):
            raise ValueError("Unexpected Step B selection in the joint-training variant")
        with (data / "inverse_loss_history.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 6000 or any(
                row["step"] != "Joint" or int(row["epoch"]) != i
                or not np.isfinite(float(row["total"])) for i, row in enumerate(rows)):
            raise ValueError("Invalid joint-training history")
        return ends, None, None
    with history.open() as stream:
        step, proxy = selected_step(list(csv.DictReader(stream)))
    if (step, proxy) != (meta["selected_step"], meta["proxy_min"]):
        raise ValueError(f"Selected checkpoint changed for {key}")
    return ends, step, proxy


def audit_one(root, key):
    job = root / key
    result = w.load_result(root, key)
    run = job / result["run"]
    post = job / result["post"]
    meta = w.verify(run)
    cfg = meta["config"]
    if cfg.get("proxy_tv_lam", 0) or cfg.get("joint_epochs", 0) or cfg["time_split"] != 1:
        raise ValueError(f"Unexpected selection protocol for {key}")
    data = run / "data"
    ends, step, proxy = training_schedule(data, key, meta)
    m = w.read(job / "post_manifest.json")
    if (
        m != w.read(post / "post_manifest.json")
        or m["training_sha256"] != w.digest(run / "artifacts.json")
        or m["files"]["metrics.json"] != w.digest(post / "metrics.json")
        or m["files"]["profiles.csv"] != w.digest(post / "profiles.csv")
        or w.read(post / "post_status.json")["status"] != "complete"
    ):
        raise ValueError(f"Postprocessing provenance mismatch for {key}")

    scores = w.read(post / "metrics.json")
    profiles = np.genfromtxt(post / "profiles.csv", delimiter=",", names=True)
    truth = profiles["truth"]
    if truth.shape != (500,) or not np.isfinite(truth).all():
        raise ValueError("Invalid truth")
    with np.load(data / "anchor.npz") as a:
        np.testing.assert_array_equal(truth, a["reference"].ravel())
    curves = {}
    for epoch in ends:
        curves[f"step_{epoch}"] = np.load(data / f"n_pred_epoch_{epoch}.npy").ravel()
    for stage in ("pre_gn", "target", "gn", "base", "final"):
        curves[stage] = profiles[stage]
    pre, raw = curves["pre_gn"], curves["gn"]
    np.testing.assert_array_equal(pre, np.load(data / "n_pred_pre_gn.npy").ravel())
    if step is None:
        np.testing.assert_array_equal(pre, curves["step_6000"])
    np.testing.assert_array_equal(raw, np.load(job / "raw.npy").ravel())
    np.testing.assert_array_equal(curves["final"], np.load(job / "n_pred.npy").ravel())
    if bool(m["active"]) != (m["alpha"] > 0 and concentration(pre) >= m["threshold"]):
        raise ValueError("GN gate mismatch")
    if not m["active"]:
        np.testing.assert_array_equal(curves["target"], pre)
        np.testing.assert_array_equal(raw, pre)
    expected = raw
    if m["fit"]:
        gated = concentration(raw) < m["gate_thr"]
        if m["gated"] != gated:
            raise ValueError("Smoothing gate mismatch")
        if gated:
            expected = gaussian_filter1d(raw, m["smoothing"] / 20.0, mode="nearest")
        bound = min(cost for _, cost in m["grid"]) * (1 if gated else 1 + m["delta"])
        scale = next(s for s, cost in m["grid"] if cost <= bound)
        if scale != m["s"]:
            raise ValueError("Amplitude grid selection mismatch")
        final = np.clip(0.03 + scale * (expected - 0.03), 0.0301, 0.2499)
    else:
        final = raw
    np.testing.assert_allclose(curves["base"], expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(curves["final"], final, atol=1e-14, rtol=0)
    row = dict(id=key, step=step, proxy=proxy, candidates=0 if step is None else 120,
               epochs=ends[-1], concentration=m["conc_pre"], gn=m["active"],
               smoothing=m.get("gated", False), fit=m["fit"], scale=m.get("s"),
               nse_step_6000=None, nse_step_8000=None, nse_step_16000=None, nse_step_24000=None)
    for name, y in curves.items():
        if y.shape != (500,) or not np.isfinite(y).all():
            raise ValueError("Invalid profile " + name)
        score = 1 - np.sum((y - truth) ** 2) / np.sum((truth - truth.mean()) ** 2)
        if name in scores:
            np.testing.assert_allclose(score, scores[name]["nse"], rtol=0, atol=1e-10)
        row["nse_" + name] = score
    return row


def audit(root, output, partial):
    tasks, _ = w.plan()
    rows = []
    for key, t in tasks.items():
        if t["method"] != "FR-PINN" or t["action"] != "repeat":
            continue
        status = root / key / "job_status.json"
        if partial and (not status.is_file() or w.read(status)["status"] != "complete"):
            continue
        rows.append(audit_one(root, key))
    if not rows or (not partial and len(rows) != 174):
        raise ValueError("Unexpected number of FR runs")
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "profiles,", sum(row["candidates"] for row in rows),
          "checkpoint candidates checked,", sum(row["step"] is None for row in rows),
          "joint-training endpoints")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    audit(args.results.resolve(), args.output, args.partial)
