"""Legacy diagnostic only. Not used in the WRR training or GN pipeline."""

import os
import config


def run(self):
    """闭式牛顿步诊断:以已保存 run 的 n_pred 为 n_ref
    重建数值核系统,scipy lsq_linear 有界 IRLS(Huber)直接解,GN 外环 3 迭代。
    与 Adam 训练解对比峰高——判 Adam 欠收敛 vs 线性系统上限。"""
    import numpy as np
    from scipy.optimize import lsq_linear
    from kernel_term import build_numerical_kernel_term
    from noise_metrics import evaluate_profile

    n_cur = np.load(self.exp_config["diag_newton"]).ravel().astype(float)
    xg = np.linspace(0.0, config.X_MAX, len(n_cur))
    bumps = self.exp_config.get("physics_bumps") or [[0.08, 4200.0, 100.0]]
    A_t = float(bumps[0][0])
    nt = A_t * np.exp(-((xg - 4200.0) ** 2) / (2 * 100.0**2)) + 0.03
    x500 = np.linspace(0.0, 10000.0, 500)
    _pn0 = self.model.param_net  # G3 hat 基用 edges 作为核扰动参考点
    _src0 = getattr(_pn0, "centers_buffer", None)
    if _src0 is None and hasattr(_pn0, "edges"):
        _src0 = _pn0.edges.view(1, -1)
    x_p_m = _src0.detach().cpu().numpy().flatten() * config.X_MAX
    # U1 S1:扰动点单一事实源(同 wrr_gn;uniform=站距域)
    from kernel_term import perturbation_points

    _kg = self.exp_config.get("kernel_num_grid", "zone")
    _st0 = self.x_obs.detach().cpu().numpy().reshape(self.n_sensors, -1)[:, 0] * config.X_MAX
    _zn = (float(_st0.min()), float(_st0.max())) if _kg == "uniform" else (2500.0, 6500.0)
    pts = perturbation_points(_zn, 100.0, 500.0, grid=_kg)
    idxs = np.unique(np.array([int(np.argmin(np.abs(x_p_m - p))) for p in pts]))
    xj = x_p_m[idxs]
    sig_b = 100.0
    outdir = os.path.join("outs", "newton_diag")
    os.makedirs(outdir, exist_ok=True)
    for gi in range(3):
        term_h, term_u, kd = build_numerical_kernel_term(
            self.model,
            self.h_obs,
            self.u_obs,
            self.n_sensors,
            self.q_est,
            self.q_times_s,
            self.x_obs,
            sigma_eff=self.kernel_sigma_eff,
            sigma_u_eff=self.kernel_sigma_u_eff,
            num_cells=self.kernel_num_cells,
            n_windows=3,
            spacing_m=100.0,
            zone=_zn,
            workers=10,
            nuisance="ds2",
            n_ref_override=(xg, n_cur),
            grid=_kg,
        )
        Kh = term_h.K.cpu().numpy()
        rh = term_h.r.cpu().numpy()
        sh = term_h.sigma
        Ku = term_u.K.cpu().numpy()
        ru = term_u.r.cpu().numpy()
        su = term_u.sigma
        M = term_h._M_np if term_h._M is not None else np.zeros((len(rh), 0))
        lam = float(getattr(term_h, "_ridge_lam", 0.0))
        nrj = np.interp(xj, xg, n_cur)
        lo = 0.03 - nrj
        hi = 0.25 - nrj
        nb = M.shape[1]
        W = np.ones(len(rh))
        c = np.zeros(len(xj))
        for irls in range(5):
            sqW = np.sqrt(W)[:, None]
            rows_A, rows_b = [], []
            rows_A.append(np.hstack([Kh / sh * sqW, M * sqW]))
            rows_b.append(rh / sh * np.sqrt(W))
            rows_A.append(np.hstack([Ku / su, np.zeros((len(ru), nb))]))
            rows_b.append(ru / su)
            if nb and lam > 0:
                rows_A.append(np.hstack([np.zeros((nb, len(xj))), np.sqrt(lam) * np.eye(nb)]))
                rows_b.append(np.zeros(nb))
            A = np.vstack(rows_A)
            b = np.concatenate(rows_b)
            blo = np.concatenate([lo, np.full(nb, -np.inf)])
            bhi = np.concatenate([hi, np.full(nb, np.inf)])
            sol = lsq_linear(A, b, bounds=(blo, bhi), max_iter=200)
            c = sol.x[: len(xj)]
            resid = (Kh @ c - rh) / sh + (M @ sol.x[len(xj) :] if nb else 0)
            W = np.minimum(1.0, 1.0 / np.maximum(np.abs(resid), 1e-6))
        n_new = n_cur + np.sum(
            c[None, :] * np.exp(-((xg[:, None] - xj[None, :]) ** 2) / (2 * sig_b**2)), axis=1
        )
        n500 = np.interp(x500, xg, n_new)
        nt500 = np.interp(x500, xg, nt)
        r = evaluate_profile(n500, nt500, x500, amplitude=A_t)
        nse = 1 - np.sum((n500 - nt500) ** 2) / np.sum((nt500 - nt500.mean()) ** 2)
        print(
            f"[NewtonDiag] GN iter {gi + 1}: NSE={nse:.4f} pk_win={r['pk_win']:.4f} "
            f"loc={r['dx_center_abs_m']:.1f}m peak={n500.max():.4f} "
            f"(trained n_ref peak={max(n_cur.max(), 0):.4f})",
            flush=True,
        )
        np.save(os.path.join(outdir, f"n_newton_g{gi + 1}.npy"), n500)
        n_cur = n_new
    print("[NewtonDiag] done", flush=True)
