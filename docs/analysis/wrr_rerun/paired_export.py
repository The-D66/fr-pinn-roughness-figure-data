"""Verify station-v2 NSGA-II journals and controls, then build a new figure-data tree.

Run without --out to audit only jobs already complete. The legacy data directory
is immutable. Export is blocked until every benchmark and control passes.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import spearmanr

from collect import HERE, METRICS, X, audit, digest, publish, table
from paper_tables import rows
from replay_inputs import replay

CASES = {family + "_" + case: (family, a, sd)
         for family in ("gaussian", "square") for case, a, sd in audit.CASES}
SEEDS = tuple(audit.SEEDS)


def read(path):
    return json.loads(path.read_text())


def verify_run(folder):
    report = read(folder / "result.json")
    for file, sha in (report.get("files") or report["sha256"]).items():
        assert digest(folder / file) == sha, (folder, file)
    return report, read(folder / "settings.json")


def knee(front):
    """Independent check of the perpendicular chord distance on a normalized front."""
    spans = np.ptp(front, axis=0)
    scaled = (front - front.min(axis=0)) / np.maximum(spans, 1e-6)
    sums = scaled.sum(axis=1)
    if len(front) < 3 or min(spans) < 1e-6:
        return int(np.argmin(sums))
    # The extreme points of a nondegenerate two-objective front are (0,1),(1,0).
    distance = np.abs(sums - 1.) / np.sqrt(2.)
    if distance.max() <= 1e-12:
        return int(np.argmin(sums))
    tied = np.flatnonzero(distance >= distance.max() - 1e-12)
    return int(tied[np.argmin(sums[tied])])


def audit_search(root, name, task):
    folder = root / "results" / name
    release = root / "release"
    report, cfg = verify_run(folder)
    path = release / "inputs" / (name + ".npz")
    assert cfg["id"] == report["id"] == name
    assert cfg["seed"] == task["seed"] and cfg["protocol"] == "station-v2"
    assert cfg["truth_sha256"] == task["truth_sha256"]
    assert digest(path) == task["sha256"] == cfg["observations_sha256"] == report["observations_sha256"]
    for file, sha in cfg["sources"].items():
        assert digest(release / file) == sha, file
    assert cfg["bc"] == "boundary_station" and cfg["boundary_obs"] and cfg["initial"] == "background_oi"
    assert (cfg["nx"], cfg["nt"], cfg["controls"]) == (2000, 721, 201)
    assert (cfg["sigma_h"], cfg["sigma_u"]) == (.003, .01)
    assert cfg["pop"] == cfg["generations"] == report["gen"] == 100 and report["n_fwd"] == 10000
    assert len(list(folder.glob("g???.npz"))) == 100
    with np.load(folder / "pareto.npz") as f:
        saved = dict(f)
    xx, ff = saved["front_X"], saved["front_F"]
    j = knee(ff)
    assert j == int(saved["knee_idx"]) == report["knee_idx"]
    assert len(ff) == saved["sizes"][-1] and len(saved["sizes"]) == 100
    np.testing.assert_array_equal(ff[j], report["knee_f"])
    np.testing.assert_array_equal(saved["knee_f"][-1], ff[j])
    np.testing.assert_array_equal(saved["knee_n"][-1], xx[j])
    np.testing.assert_array_equal(saved["x_ctrl"], np.linspace(0, 10000, 201))
    y = np.load(folder / "n_pred.npy")
    np.testing.assert_allclose(y, np.interp(X, saved["x_ctrl"], xx[j]), atol=1e-14, rtol=0)
    with np.load(path) as obs, np.load(folder / "knee_hydraulics.npz") as sim:
        np.testing.assert_array_equal(sim["locs"], np.r_[0., obs["obs_x"], 10000.])
        np.testing.assert_array_equal(sim["t"], obs["obs_t"])
        for col, var in enumerate(("h", "u")):
            bc = obs["bc_" + var].astype(float)
            values = np.column_stack((bc[:, 0], obs["obs_" + var].T, bc[:, 1]))
            assert values.shape == sim[var].shape == (721, 11)
            rmse = np.mean((sim[var] - values)**2)**.5 / cfg["sigma_" + var]
            np.testing.assert_allclose(rmse, ff[j, col], rtol=1e-12, atol=1e-12)
    # Reconstruct the retained front until the population limit can cause truncation.
    archive = {}
    complete = True
    for g in range(100):
        file = f"g{g+1:03d}.npz"
        assert file in report["files"]
        with np.load(folder / file) as z:
            x, f = z["X"], z["F"]
        assert x.shape == (100, 201) and ((x >= .03) & (x <= .25)).all()
        assert f.shape == (100, 2) and (f > 0).all() and np.isfinite(f).all()
        for vector, pair in zip(x, f):
            archive[tuple(pair)] = vector
        if complete:
            low = np.inf
            kept = {}
            for point in sorted(archive):
                if point[1] < low:
                    kept[point] = archive[point]
                    low = point[1]
            complete = len(kept) <= 100
            if complete:
                archive = kept
                assert len(archive) == saved["sizes"][g], (name, g, len(archive), saved["sizes"][g])
                np.testing.assert_array_equal(np.min(list(kept), axis=0), saved["min_f"][g])
                points = np.array(list(kept))
                if len(points) > 2 and np.ptp(points, axis=0).min() >= 1e-6:
                    np.testing.assert_array_equal(points[knee(points)], saved["knee_f"][g])
        np.testing.assert_array_equal(archive[tuple(saved["knee_f"][g])], saved["knee_n"][g])
    assert (np.diff(ff[ff[:, 0].argsort(), 1]) < 0).all()
    for point, vector in zip(ff, xx):
        np.testing.assert_array_equal(archive[tuple(point)], vector)
    family, a, sd = CASES[task["case"]]
    truth = audit.reference(4200, a, sd, family)
    row = dict(case=task["case"], method="NSGA-II", seed=task["seed"])
    row.update(zip(METRICS, audit.metric_row(truth, y, a, sd == 1000)))
    meta = dict(id=name, **task, evaluations=10000, knee_idx=j, depth_score=ff[j, 0],
                velocity_score=ff[j, 1], settings_sha256=digest(folder / "settings.json"),
                result_sha256=digest(folder / "result.json"))
    return row, y, meta, saved


def classify(y):
    assert y.shape == (500,) and np.isfinite(y).all()
    peaks, _ = find_peaks(y - .03, height=.025, prominence=.005, width=1.5)
    return dict(max_increment=float(y.max() - .03), alarm=int(len(peaks) > 0),
                peaks=len(peaks), in_window=int(any(abs(X[peaks] - 4200) <= 1000)))


def audit_null(root, seed, standard):
    folder = root / "null" / f"null_s{seed}"
    report, cfg = verify_run(folder)
    assert seed == cfg["seed"] == cfg["noise_seed"] == report["seed"]
    assert cfg["noise_protocol"] == "station-v2" and report["epochs"] == 24000
    assert cfg["physics_bumps"] == [[0., 4200., 300.]]
    with np.load(folder / "observations.npz") as obs:
        meta = json.loads(str(obs["meta"]))
        assert meta["seed"] == seed and meta["noise_protocol"] == "station-v2"
        assert meta["truth_sha256"] == "2347eeb1c10985ddd89c8edc9019ced4f98496621908f123b18bb7cfe8e98625"
        assert meta["sigma_h"] == .003 and meta["sigma_u"] == .01
        with np.load(root / "release/inputs" / f"nsga_gaussian_standard_s{seed}.npz") as pos:
            for k in ("obs_x", "obs_t", "bc_t"):
                np.testing.assert_array_equal(obs[k], pos[k])
    # Regenerate the same 22 independent error sequences on the two different truth fields.
    for filename, source in [
            ("truth.npy", folder / "observations.npz"),
            ("standard.npy", root / "release/inputs" / f"nsga_gaussian_standard_s{seed}.npz")]:
        with np.load(source) as z:
            sha = json.loads(str(z["meta"]))["truth_sha256"]
        replay(folder, seed, root / "null-truth" / filename, sha, observations=source)
    data = np.genfromtxt(folder / "profiles.csv", names=True, delimiter=",")
    np.testing.assert_allclose(data["x_m"], X, atol=.002, rtol=0)
    np.testing.assert_allclose(data["truth"], .03, atol=1e-8, rtol=0)
    scores = classify(data["final"])
    metrics = report["metrics"]["final"]
    assert scores["alarm"] == metrics["alarm"]
    np.testing.assert_allclose(scores["max_increment"], metrics["peak_increment"], atol=1e-10)
    flags = [dict(case="constant", seed=seed, **scores),
             dict(case="gaussian_standard", seed=seed, **classify(standard))]
    return flags, {f"null_s{seed}_{key}": data[key] for key in data.dtype.names}

def position_summary(out):
    grouped = {}
    for r in rows(out / "profile_metrics.csv"):
        if r["paper"] == "Fig7_8c1" or r["id"] == "fr_g_standard_s" + r["seed"]:
            grouped.setdefault(float(r["mu"]), {})[int(r["seed"])] = (
                float(r["nse"]), float(r["location_m"]))
    x = np.array(sorted(grouped))
    assert len(x) == 18 and all(set(series) == set(SEEDS) for series in grouped.values())
    y = np.array([[grouped[q][s] for s in SEEDS] for q in x]).mean(axis=1)
    gauge = np.abs(x[:, None] - np.arange(1000, 10000, 1000)).min(axis=1)
    rbf = np.abs(x[:, None] - np.linspace(0., 10000., 200)).min(axis=1)
    table(out / "position_means.csv", [
        dict(center_m=xx, gauge_distance_m=gg, rbf_offset_m=rr, NSE=yy[0], abs_error_m=yy[1])
        for xx, gg, rr, yy in zip(x, gauge, rbf, y)])
    positions = (x >= 1000.) & (x <= 9000.)
    between = positions & (x % 1000. != 0.)
    assert between.sum() == 11 and positions.sum() == 15
    tests = []
    for key, coord, mask in (
            ("center_m", x, np.ones(18, bool)), ("gauge_distance_m", gauge, np.ones(18, bool)),
            ("rbf_offset_m", rbf, np.ones(18, bool)), ("upstream_m_between", x % 1000., between),
            ("upstream_m_including_gauges", x % 1000., positions)):
        for i, metric in enumerate(("NSE", "abs_error_m")):
            # Remove floating-point artifacts at geometrically tied offsets.
            rho, p = spearmanr(coord[mask].round(8), y[mask, i].round(8 if i else 12))
            tests.append(dict(predictor=key, metric=metric, n=mask.sum(), rho=rho, p_two_sided=p))
    table(out / "position_spearman.csv", tests)


def export(root, previous, out):
    tasks = read(root / "release/inputs.json")
    assert set(tasks) == {f"nsga_{case}_s{s}" for case in CASES for s in SEEDS}
    assert len({t["sha256"] for t in tasks.values()}) == 40
    for line in (previous / "SHA256SUMS").read_text().splitlines():
        sha, file = line.split(maxsplit=1)
        assert digest(previous / file) == sha, file
    main = []
    for r in rows(previous / "figure6_s5_by_seed.csv"):
        if r["method"] != "NSGA-II":
            main.append(dict(case=r["case"], method=r["method"], seed=int(r["seed"]),
                             **{k: float(r[k]) for k in METRICS}))
    assert len(main) == 120
    matrix = [{k: int(v) if k == "seed" else float(v) for k, v in r.items()}
              for r in rows(previous / "s10_by_seed.csv")]
    with np.load(previous / "profiles.npz") as z:
        curves = {k: z[k] for k in z if not k.startswith("nsga_")}
        assert len(z) - len(curves) == 24
    trials, histories = [], {}
    for name, task in tasks.items():
        if (root / "results" / name / "result.json").exists():
            row, curves[name], run, saved = audit_search(root, name, task)
            trials.append(run)
            main.append(row)
            histories.update({name + "_" + k: v for k, v in saved.items()})
    controls, profiles = [], {}
    for seed in SEEDS:
        if (root / "null" / f"null_s{seed}" / "result.json").exists():
            flags, series = audit_null(root, seed, curves[f"fr_g_standard_s{seed}"])
            controls.extend(flags)
            profiles.update(series)
    print(f"Audited {len(trials)}/40 searches and {len(controls)//2}/5 control pairs.")
    if controls:
        print("Negative alarms", sum(r["alarm"] for r in controls[::2]),
              "positive hits", sum(r["in_window"] for r in controls[1::2]),
              "maximum null increment", max(r["max_increment"] for r in controls[::2]))
    if out is None:
        return
    if len(trials) != 40 or len(controls) != 10:
        raise ValueError("No partial export allowed")
    assert {(r["case"], r["method"], r["seed"]) for r in main} == {
        (c, m, s) for c in CASES for m in audit.METHODS for s in SEEDS}
    values = np.stack([histories[k + "_knee_f"] for k in tasks])
    medians = np.median(values[:, [9, 99]], axis=0)
    print("Median scaled RMSE at 1,000 and 10,000 evaluations", medians)
    shutil.copytree(previous, out, ignore=shutil.ignore_patterns(
        "SHA256SUMS", "COMPLETE", "profiles.npz", ".DS_Store"))
    shutil.copy2(HERE.parent / "wrr_figs/forward_reference.npz", out)
    np.savez_compressed(out / "profiles.npz", **curves)
    np.savez_compressed(out / "nsga_history.npz", **histories)
    np.savez_compressed(out / "controls.npz", **profiles)
    table(out / "paired_nsga.csv", trials)
    table(out / "controls.csv", controls)
    sensitivity = HERE.parent / "noise_sweep/nsga2_baseline/param_sensitivity.csv"
    table(out / "nsga_sensitivity.csv", [
        {k: r[k] for k in ("param", "value", "arm", "nse", "knee_f1", "knee_f2", "n_fwd", "status")}
        for r in rows(sensitivity)])
    publish(out, main, matrix, paired=True)
    position_summary(out)
    for key in ("s10_by_seed.csv", "table_s10.csv"):
        assert rows(out / key) == rows(previous / key), key
    (out / "README.md").write_text("""# Revised figure and table data

For Figure 3, forward_reference.npz supplies the FVM cross sections with
and without an anomaly at 0.5, 1 and 1.5 hours, as well as the gauge locations.
Use Q = 15 h u to convert depth and velocity to discharge in cubic metres per second.

Figure 7 and Section S4.3 use the 18 five-run means in position_means.csv.
position_spearman.csv reports two-sided Spearman tests with average ranks for
ties. The last four entries concern the distinct upstream-gauge analysis.

Each of eight benchmarks has five matched observation sets for four methods.
Use figure6_s5_by_seed.csv for Figure 6, Figure S5 and Table S8. The corresponding
profile keys in profiles.npz use fr, var, es and nsga prefixes and suffixes s42,
s43, s44, s48 and s49. Use the _smoothed entries for the two assimilation methods.
The x_m array gives the 500-point plotting grid in metres. File names retain the
original table numbers. table_s9.csv is now Table S8 and table_s10.csv is Table S9.
The latter is the separate three-seed amplitude and width experiment.

paired_nsga.csv records the input hashes and selected solutions. For Figure S4,
nsga_history.npz supplies each retained front (front_X, front_F), zero-based
knee_idx and 100 generations of selected profiles (knee_n) and scaled depth and
velocity RMSE (knee_f). Each generation represents 100 new evaluations.
nsga_sensitivity.csv is the earlier separate one-seed parameter sweep for Figure S3.
It is excluded from the four-method performance scores.

controls.csv pairs the constant-background control with the Standard Gaussian.
Use controls.npz for the negative profiles (null_s{seed}_final) and profiles.npz
for the positives (fr_g_standard_s{seed}). An alarm requires a local peak above
background with height at least 0.025, prominence at least 0.005 and width at
half prominence at least 1.5 grid intervals. in_window tests proximity to 4.2 km
within 1 km and applies to localization of the positive control only.
""")
    (out / "COMPLETE").write_text(
        "station-v2 paired benchmarks, 160 profiles, 40 NSGA-II searches, 5 constant-background controls\n"
        "The main campaign, additional ES-MDA sensitivity results and device controls are unchanged.\n")
    (out / "SHA256SUMS").write_text("".join(
        f"{digest(p)}  ./{p.name}\n" for p in sorted(out.iterdir()) if p.is_file()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    export(args.root, args.previous, args.out)
