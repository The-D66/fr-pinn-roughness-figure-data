"""Detached Gauss-Newton postprocessing for a completed WRR run.
Usage: python wrr_gn.py RUN --alpha .25 --workers 4 [--fit]
        python wrr_gn.py RUN --alpha 0 --fit
"""

import argparse
import json
import os
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import expit, logit
from scipy.ndimage import gaussian_filter1d

from wrr_archive import digest, stage, write_json


def concentration(n):
    d = np.abs(np.diff(n))
    return float(np.sort(d)[-max(1, len(d) // 10) :].sum() / d.sum()) if d.sum() else 0.0


def solve(H, h, U, u, M, sh, su, ridge, nj, iterations=5):
    """β is dimensionless, so the downstream term Mβ is already whitened."""
    H, U = np.asarray(H, float) / sh, np.asarray(U, float) / su
    h, u = np.asarray(h, float) / sh, np.asarray(u, float) / su
    nb = M.shape[1]
    n = len(nj)
    Ah = np.column_stack([H, M])
    Au = np.column_stack([U, np.zeros((len(u), nb))])
    reg = np.column_stack([np.zeros((nb, n)), np.sqrt(ridge) * np.eye(nb)])
    bounds = (np.r_[0.03 - nj, np.full(nb, -np.inf)], np.r_[0.25 - nj, np.full(nb, np.inf)])
    w = np.ones(len(h))
    for _ in range(iterations):
        rw = np.sqrt(w)
        A = np.vstack([rw[:, None] * Ah, Au, reg])
        b = np.r_[rw * h, u, np.zeros(nb)]
        sol = lsq_linear(A, b, bounds=bounds, max_iter=200)
        if not sol.success:
            raise RuntimeError(sol.message)
        resid = Ah @ sol.x - h
        w = 1.0 / np.maximum(1.0, np.abs(resid))
    return sol.x[:n], sol.x[n:], resid, w


def project(x, target, centers, sigmas, base, rcond=1.0e-4):
    """Project in logit space with float64 truncated SVD, never mutate the net."""
    B = np.hstack([np.exp(-0.5 * ((x[:, None] - centers[None, :]) / s) ** 2) for s in sigmas])
    z = logit(np.clip((target - 0.03) / 0.22, 1.0e-4, 1.0 - 1.0e-4)) - base
    w, _, rank, svals = np.linalg.lstsq(B, z, rcond=rcond)
    y = 0.03 + 0.22 * expit(base + B @ w)
    if not np.isfinite(y).all() or not np.isfinite(w).all():
        raise FloatingPointError("non-finite projection")
    return y, dict(
        weights=w.reshape(len(sigmas), -1),
        centers_m=centers,
        sigmas_m=sigmas,
        raw_base=base,
        rank=rank,
        singular_values=svals,
        rcond=rcond,
    )


def build_kernel(anchor, obs, cfg, workers):
    import torch
    from kernel_term import build_numerical_kernel_term

    if not {"q_t", "q_est", "obs_x_norm", "obs_h", "obs_u"} <= obs.keys():
        raise ValueError("GN needs full station observations and estimated inflow")
    ns, nt = obs["obs_h"].shape
    if len(obs["q_t"]) != nt:
        raise ValueError("Incompatible time windows")
    xn = np.repeat(obs["obs_x_norm"], nt)
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32).reshape(-1, 1)
    centers = anchor["centers_buffer"].ravel() * 10000.0
    th, tu, diag = build_numerical_kernel_term(
        None,
        tensor(obs["obs_h"]),
        tensor(obs["obs_u"]),
        ns,
        obs["q_est"],
        obs["q_t"],
        tensor(xn),
        sigma_eff=cfg.get("kernel_sigma_eff", 0.01),
        sigma_u_eff=cfg.get("kernel_sigma_u_eff", 0.025),
        num_cells=cfg.get("kernel_num_cells", 2000),
        n_windows=3,
        workers=workers,
        nuisance="ds2",
        n_ref_override=(anchor["x"], anchor["n"]),
        centers_m=centers,
        ds2_sigma=cfg.get("kernel_ds2_sigma", 0.03),
        grid=cfg.get("kernel_num_grid", "uniform"),
    )
    return dict(
        H=th.K.numpy(),
        h=th.r.numpy(),
        U=tu.K.numpy(),
        u=tu.r.numpy(),
        M=th._M_np,
        sh=th.sigma,
        su=tu.sigma,
        ridge=th._ridge_lam,
        xj=np.array(diag["xj"]),
        delta=diag["delta"],
        width=diag["basis_sigma_m"],
    )


def fit_costs(x, base, z, cfg, folder):
    """Archived same-input SI protocol. Three time windows, two channels, 15 scales."""
    import importlib.util
    from tempfile import TemporaryDirectory

    solver = (
        Path(__file__).resolve().parents[1]
        / "docs/analysis/noise_sweep/u2/si/patch/pyclaw_solver.py"
    )
    shutil.copy2(solver, folder / "si_solver.py")
    spec = importlib.util.spec_from_file_location("si_solver", folder / "si_solver.py")
    si = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(si)
    T, stations = z["obs_t"], z["obs_x"]
    edges = np.linspace(T[0], T[-1] + 1.0e-6, 4) - 1.0e-6

    def bc(t):
        return tuple(
            float(np.interp(t, z["bc_t"], z[k][:, i])) for i in (0, 1) for k in ("bc_h", "bc_u")
        )

    grid = []
    for scale in np.arange(0.8, 1.5001, 0.05):
        profile = np.clip(0.03 + scale * (base - 0.03), 0.0301, 0.2499)
        with TemporaryDirectory(dir=folder) as tmp:
            sol = si.run_simulation(
                manning_profile=lambda pts: np.interp(pts, x, profile),
                bc_state_func=bc,
                ic_field=(z["ic_h"], z["ic_hu"]),
                main_tfinal=7200.0,
                t_shift=0.0,
                main_num_output_times=48,
                num_cells=2000,
                write_output=False,
                output_dir=tmp,
                solution_path=None,
                ic_path=None,
            )
        t = np.asarray(sol["t"])
        costs = []
        for var in ("h", "u"):
            sd = cfg["noise_sigma_" + var]
            if sd <= 0:
                raise ValueError("SI fitting requires positive measurement noise")
            for lo, hi in zip(edges, edges[1:]):
                obs = z["obs_" + var].astype(float)[:, (T >= lo) & (T < hi)].mean(1)
                pred = np.array(
                    [
                        np.interp(stations, sol["x"], v)
                        for v in np.asarray(sol[var])[(t >= lo) & (t < hi)]
                    ]
                ).mean(0)
                a = abs(pred - obs) / sd
                costs.append(np.where(a <= 1.0, 0.5 * a * a, a - 0.5))
        grid.append([float(scale), float(np.mean(costs))])
        print("SI scale, cost:", *grid[-1])
    if not np.isfinite(grid).all():
        raise ValueError("Invalid SI cost")
    return grid


def post_dir(root, label):
    for i in range(10000):
        p = root / "post" / (label if i == 0 else f"{label}-{i:04d}")
        try:
            p.mkdir(parents=True)
            return p
        except FileExistsError:
            continue
    raise FileExistsError(label)


def cached_kernel(root, folder, record, anchor, z, workers):
    import hashlib

    src = Path(__file__).resolve().parent
    identity = [
        record["anchor_sha256"],
        record["observations_sha256"],
        record["config"],
        *[
            digest(src / f)
            for f in ("wrr_gn.py", "kernel_term.py", "pyclaw_solver.py", "config.py", "q_estimator.py")
        ],
    ]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = root / "post" / ("kernel_" + key + ".npz")
    hashfile = path.with_suffix(".sha256")
    if path.exists() and hashfile.exists() and digest(path) == hashfile.read_text():
        print("Reusing verified kernel", path)
    else:
        kernel = build_kernel(anchor, z, record["config"], workers)
        tmp = folder / "kernel.tmp.npz"
        np.savez(tmp, **kernel)
        sha = digest(tmp)
        tmp.replace(path)
        hashfile.write_text(sha)
    with np.load(path) as f:
        return dict(f), dict(file=path.name, sha256=digest(path))


def read_published_profile(root):
    """Verify the three numerical inputs needed for the standalone correction."""
    expected = json.loads((root/"artifacts.json").read_text())
    for key in ("data/anchor.npz","data/observations.npz","data/config.json"):
        if digest(root/key)!=expected[key]:
            raise ValueError(f"Changed profile input: {key}")
    return {"anchor_sha256":expected["data/anchor.npz"],
            "observations_sha256":expected["data/observations.npz"],
            "config":json.loads((root/"data/config.json").read_text())}


def process(
    run,
    alpha=0.25,
    threshold=0.775,
    workers=4,
    *,
    fit=False,
    published_profile=False,
    smoothing=300.0,
    delta=0.10,
    projection="tsvd",
    rcond=1.0e-4,
):
    from wrr_archive import verify, profile_metrics

    if not (0 <= alpha <= 1 and 0 <= delta and 0 < smoothing and 0 < rcond < 1 and workers > 0):
        raise ValueError("Invalid postprocessing parameters")
    root = Path(run).resolve(strict=True)
    folder = post_dir(root, f"a{alpha:g}_{'fit' if fit else 'raw'}")
    initial = Path.cwd()
    with stage(folder, "post"):
        try:
            os.chdir(folder)
            record = read_published_profile(root) if published_profile else verify(root)
            if not np.isfinite(alpha) or not np.isfinite(delta) or not np.isfinite(smoothing):
                raise ValueError("Postprocessing parameters must be finite")
            if threshold is not None and not 0 <= threshold <= 1:
                raise ValueError("Invalid concentration threshold")
            cfg = record["config"]
            if cfg.get("forward_truth"):
                raise ValueError("Forward verification has no inverted profile")
            with np.load(root / "data/anchor.npz") as a, np.load(root / "data/observations.npz") as obs:
                anchor, z = dict(a), dict(obs)
            n = anchor["n"].astype(float)
            x = anchor["x"].astype(float)
            conc = concentration(n)
            active = alpha > 0 and (threshold is None or conc >= threshold)
            info = dict(
                alpha=alpha,
                threshold=threshold,
                conc_pre=conc,
                active=active,
                fit=fit,
                smoothing=smoothing,
                delta=delta,
                projection=projection,
                rcond=rcond,
                anchor_sha256=record["anchor_sha256"],
                observations_sha256=record["observations_sha256"],
                training_sha256=digest(root / "artifacts.json"),
                source_sha256=digest(__file__),
            )
            print("GN", info)
            for filename in (
                "wrr_gn.py",
                "wrr_archive.py",
                "kernel_term.py",
                "pyclaw_solver.py",
                "q_estimator.py",
                "config.py",
                "noise_metrics.py",
            ):
                shutil.copy2(Path(__file__).with_name(filename), folder / filename)
            target = raw = n
            if active:
                if not {"centers_buffer", "sigmas", "raw_base"} <= anchor.keys():
                    raise ValueError("WRR GN requires an RBF-MS anchor")
                if cfg.get("n_bound_min") != 0.03 or cfg.get("n_bound_max", 0.25) != 0.25:
                    raise ValueError("Expected WRR bounds [0.03,0.25]")
                k, info["kernel"] = cached_kernel(root, folder, record, anchor, z, workers)
                xj = k["xj"]
                c, b, r, w = solve(
                    **{v: k[v] for v in ("H", "h", "U", "u", "M", "sh", "su", "ridge")},
                    nj=np.interp(xj, x, n),
                )
                bump = np.exp(-0.5 * ((x[:, None] - xj) / k["width"]) ** 2)
                target = np.clip(n + alpha * (bump @ c), 0.0301, 0.2499)
                raw = target
                np.savez(folder / "gn_solution.npz", xj=xj, c=c, beta=b, residual=r, weights=w)
                if projection == "tsvd":
                    raw, params = project(
                        x,
                        target,
                        anchor["centers_buffer"].ravel().astype(float) * 1e4,
                        anchor["sigmas"].ravel().astype(float) * 1e4,
                        float(anchor["raw_base"]),
                        rcond,
                    )
                    np.savez(folder / "gn_projection.npz", **params)
                    info.update(
                        rank=int(params["rank"]),
                        max_weight=float(abs(params["weights"]).max()),
                        projection_error=float(abs(raw - target).max()),
                    )
                elif projection != "direct":
                    raise ValueError(projection)
            np.save(folder / "n_pred_gn_target.npy", target)
            np.save(folder / "n_pred_gn.npy", raw)
            final = base = raw
            if fit:
                gated = concentration(raw) < 0.73
                if gated:
                    base = gaussian_filter1d(raw, smoothing / 20.0, mode="nearest")
                grid = fit_costs(x, base, z, cfg, folder)
                low = min(v for _, v in grid)
                scale = next(s for s, v in grid if v <= low * (1 if gated else 1 + delta))
                final = np.clip(0.03 + scale * (base - 0.03), 0.0301, 0.2499)
                info.update(
                    gated=gated,
                    gate_thr=0.73,
                    conc=concentration(raw),
                    s=scale,
                    grid=grid,
                    rule="argmin(flat)" if gated else f"disc-d{100 * delta:g}",
                )
            np.save(folder / "n_pred.npy", final)
            curves = dict(pre_gn=n, target=target, gn=raw, base=base, final=final)
            scores = {k: profile_metrics(v, anchor, cfg) for k, v in curves.items()}
            write_json(folder / "metrics.json", scores)
            if "reference" in anchor:
                curves["truth"] = anchor["reference"]
            np.savetxt(
                folder / "profiles.csv",
                np.column_stack([x, *curves.values()]),
                delimiter=",",
                header=",".join(["x_m", *curves]),
                comments="",
            )
            from matplotlib.figure import Figure

            fig = Figure(figsize=(7, 3.5), layout="constrained")
            ax = fig.subplots()
            for name in ("truth", "pre_gn", "gn", "final"):
                if name in curves and (name != "gn" or active) and (name != "final" or fit):
                    ax.plot(x / 1000, curves[name], label=name, ls="--" if name == "pre_gn" else "-")
            ax.set(xlabel="Distance (km)", ylabel="Manning’s n")
            ax.legend(frameon=False)
            fig.savefig(folder / "profiles.png", dpi=180)
            info["files"] = {
                p.name: digest(p)
                for p in folder.iterdir()
                if p.suffix in (".npy", ".npz", ".py", ".png", ".csv") or p.name == "metrics.json"
            }
            write_json(folder / "post_manifest.json", info)
            print("Final metrics", scores["final"])
        finally:
            os.chdir(initial)
    return folder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--alpha", type=float, nargs="+", default=[0.25])
    p.add_argument("--threshold", type=float, default=0.775)
    p.add_argument("--force-gn", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--smoothing", type=float, default=300.0)
    p.add_argument("--delta", type=float, default=0.10)
    p.add_argument("--projection", choices=("tsvd", "direct"), default="tsvd")
    p.add_argument("--rcond", type=float, default=1.0e-4)
    args = p.parse_args()
    for alpha in args.alpha:
        process(
            args.run,
            alpha,
            None if args.force_gn else args.threshold,
            args.workers,
            fit=args.fit,
            smoothing=args.smoothing,
            delta=args.delta,
            projection=args.projection,
            rcond=args.rcond,
        )


if __name__ == "__main__":
    main()
