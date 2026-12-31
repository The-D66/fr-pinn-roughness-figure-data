"""导出 DA/ES 同规则臂的全部输入（IC/BC/obs 全部按 FR 同一规则）。

在 FR 代码目录（src_u1）内运行，直接调用 FR 训练（U2 冻结配置：--level L1
--ic-mode background_oi --bc-mode boundary_station --q-storage-corr）所用的同一
实现，把一个 (真值, seed) 的三类输入导出成一个 npz：

  obs_*  9 个内部站的含噪观测：dataset.get_internal_sensors + obs_noise.apply_pinnoise
         （Trainer._prepare_data 第 1 步的同一调用；L1 档 σh=0.003 m、σu=0.01 m/s，
         denoise=False）。obs_x 是 FR 实际使用的站坐标（真值格最近点）。
  bc_*   两端边界站序列：dataset.build_boundary_station_bc 的底层全序列
         （真值边界列 + draw_station_noise(2, n_t, seed, σh, σu)）。导出时断言它与
         该函数返回的 500 个随机时刻采样点逐点一致。
  ic_*   背景场 OI 初值场：Q_est（estimate_q_in 蓄量修正版，Trainer 第 1.5 步的
         同一调用）→ run_background_spinup(n≡n_b, Q_est, 2000 格) 取 obs t=0 帧
         → oi_correction（L=500 m）。场给在 2000 格节点上——FR 是在 N_IC 个随机点
         上取同一场的插值加同一订正，二者等价。hu = h·u。
  q_*    上述 Q_est 及其时刻（留档）。

不含任何超出 FR 的信息：噪声流、站坐标、Q_est 估计、背景 spin-up、OI 订正全部
是 FR 训练用过的那几步，没有额外随机源，也不读真值状态的其它部分
（边界列与站序列是 FR 自己读的）。

用法（服务器）:
  cd . && python <本脚本> --truth <npy> --seed 42 --out <npz>
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--truth', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fr-src', default=str(Path(__file__).resolve().parents[5]/'src'))
    ap.add_argument('--n-sensors', type=int, default=9)
    ap.add_argument('--sigma-h', type=float, default=0.003)
    ap.add_argument('--sigma-u', type=float, default=0.01)
    ap.add_argument('--noise-protocol', choices=('legacy','station-v2'),default='station-v2')
    args = ap.parse_args()
    # 在临时目录里跑：pyclaw 会在 cwd 写日志，不污染 FR 代码目录
    args.out = os.path.abspath(args.out)
    args.truth = os.path.abspath(args.truth)
    args.fr_src = os.path.abspath(args.fr_src)
    tmp = tempfile.TemporaryDirectory(prefix='si_export_')
    before = os.getcwd()
    os.chdir(tmp.name)
    try:
        _export(args)
    finally:
        os.chdir(before)
        tmp.cleanup()


def _export(args):
    # FR 模块按 --fr-src（默认服务器 src_u1）加入 sys.path 后再导入
    sys.path.insert(0, args.fr_src)

    import numpy as np
    import torch
    import config as proj_config
    from dataset import get_internal_sensors, build_boundary_station_bc
    from obs_noise import apply_pinnoise, draw_station_noise
    from q_estimator import estimate_q_in, make_solver_qin_func, obs_times_from_t_obs
    from train_curriculum import run_background_spinup, oi_correction
    import logging
    logging.getLogger('pyclaw').setLevel(logging.WARNING)
    logging.getLogger('CLAW').setLevel(logging.WARNING)

    truth_path = os.path.abspath(args.truth)
    seed = int(args.seed)
    n_sensors = int(args.n_sensors)
    sigma_h = float(args.sigma_h)
    sigma_u = float(args.sigma_u)
    assert os.path.exists(truth_path), truth_path

    # Trainer._prepare_data 所用的 exp_config 键（run_noise_sweep 构造的那几项）
    exp = dict(n_sensors=n_sensors, layout='uniform', time_subsample=None,
               data_path=truth_path,
               noise_sigma_h=sigma_h, noise_sigma_u=sigma_u, noise_seed=seed, noise_protocol=args.noise_protocol,
               denoise=False, seed=seed,
               ic_mode='background_oi', bc_mode='boundary_station',
               q_storage_corr=True, bg_num_cells=2000, bg_oi_length_m=500.0)
    device = torch.device('cpu')

    # ---- 1) 观测：与 Trainer._prepare_data 第 1 步同一调用 ----
    x_obs, t_obs, h_obs, u_obs = get_internal_sensors(
        n_sensors, layout='uniform', time_subsample=None, source_file=truth_path)
    h_obs, u_obs, info = apply_pinnoise(h_obs, u_obs, n_sensors, exp, device)
    assert info['filter_sigma'] == 0, info
    n_t = h_obs.numel() // n_sensors
    h9 = h_obs.detach().cpu().numpy().reshape(n_sensors, n_t).astype(np.float32)
    u9 = u_obs.detach().cpu().numpy().reshape(n_sensors, n_t).astype(np.float32)
    obs_x = (x_obs.detach().cpu().numpy().reshape(n_sensors, n_t)[:, 0]
             * proj_config.X_MAX).astype(np.float32)
    obs_t = (t_obs.detach().cpu().numpy().reshape(n_sensors, n_t)[0]
             * proj_config.T_MAX).astype(np.float64)

    # ---- 2) Q_est：与 Trainer 第 1.5 步同一调用 ----
    q_est = estimate_q_in(
        h_obs, u_obs, n_sensors, B=proj_config.WIDTH,
        station_x_m=(x_obs.detach().cpu().numpy().reshape(n_sensors, n_t)[:, 0]
                     * proj_config.X_MAX),
        dt_s=10.0, storage_correct=True, smooth_sigma_s=210.0)
    q_times_s = obs_times_from_t_obs(t_obs, n_sensors, proj_config.T_MAX)

    # ---- 3) 初值场：与 Trainer._build_background_oi_ic 同一调用 ----
    q_func = make_solver_qin_func(q_times_s, q_est)
    bg = run_background_spinup(q_func, num_cells=int(exp['bg_num_cells']))
    station_x = (x_obs.detach().cpu().numpy().reshape(n_sensors, n_t)[:, 0]
                 * proj_config.X_MAX)
    h0_obs = h_obs.detach().cpu().numpy().reshape(n_sensors, n_t)[:, 0]
    u0_obs = u_obs.detach().cpu().numpy().reshape(n_sensors, n_t)[:, 0]
    bg_h_s = np.interp(station_x, bg['x'], bg['h0'])
    bg_u_s = np.interp(station_x, bg['x'], bg['u0'])
    L_oi = float(exp['bg_oi_length_m'])
    ic_h = bg['h0'] + oi_correction(bg['x'], station_x, h0_obs - bg_h_s, L_oi)
    ic_u = bg['u0'] + oi_correction(bg['x'], station_x, u0_obs - bg_u_s, L_oi)
    ic_hu = ic_h * ic_u

    # ---- 4) 边界站序列：build_boundary_station_bc 的底层全序列 ----
    truth = np.load(truth_path, allow_pickle=True).item()
    x = np.asarray(truth['x'], float)
    t = np.asarray(truth['t'], float)
    H = np.asarray(truth['h'], float)
    U = np.asarray(truth['u'], float)
    i0 = int(np.argmin(np.abs(x)))
    iL = int(np.argmin(np.abs(x - x[-1])))
    nh, nu = draw_station_noise(2, len(t), seed, sigma_h, sigma_u, protocol=args.noise_protocol)
    hb = H[:, [i0, iL]] + (0 if nh is None else nh.T)          # (n_t, 2) 含噪边界序列
    ub = U[:, [i0, iL]] + (0 if nu is None else nu.T)
    # FR 实际拿到的 BC 张量（500 个随机时刻）必须与该全序列一致
    xs_b, ts_b, hs_b, us_b, mh_b, mu_b = build_boundary_station_bc(
        truth, proj_config.N_BC, seed, sigma_h, sigma_u, t_max=proj_config.T_MAX, protocol=args.noise_protocol)
    # FR 的张量把时刻以 float32 归一化存放，往返后有 ~1e-4 s 的舍入，故按容差比对
    # （1e-4 s × 序列时间导数 远小于 1e-5 m；若真用了别的序列，偏差会是噪声量级 1e-3）
    bc_chk = {}
    for k, side in enumerate(('up', 'dn')):
        m = (xs_b[:, 0].numpy() == (0.0 if k == 0 else 1.0))
        tt = ts_b[m, 0].numpy().astype(np.float64) * proj_config.T_MAX
        d_h = np.abs(np.interp(tt, t, hb[:, k]) - hs_b[m, 0].numpy().astype(np.float64))
        d_u = np.abs(np.interp(tt, t, ub[:, k]) - us_b[m, 0].numpy().astype(np.float64))
        assert d_h.max() < 1e-6 and d_u.max() < 1e-6, (side, d_h.max(), d_u.max())
        bc_chk[side] = dict(n=int(m.sum()), max_dh=float(d_h.max()), max_du=float(d_u.max()))

    out = args.out
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    np.savez(out,
             obs_t=obs_t, obs_x=obs_x, obs_h=h9, obs_u=u9,
             bc_t=t.astype(np.float64), bc_h=hb, bc_u=ub,
             ic_x=np.asarray(bg['x'], float), ic_h=ic_h, ic_u=ic_u, ic_hu=ic_hu,
             q_est=np.asarray(q_est, float), q_t=np.asarray(q_times_s, float),
             meta=np.array(json.dumps(dict(
                 truth=truth_path, seed=seed, noise_protocol=args.noise_protocol, sigma_h=sigma_h, sigma_u=sigma_u,
                 n_sensors=n_sensors, bg_num_cells=int(exp['bg_num_cells']),
                 L_oi=L_oi, fr_src=os.path.realpath(args.fr_src),
                 ic_mode='background_oi', bc_mode='boundary_station'))))
    print(json.dumps(dict(
        out=out, seed=seed, n_t=int(n_t), obs_x=[float(v) for v in obs_x],
        q_mean=float(np.mean(q_est)),
        ic_h_range=[float(ic_h.min()), float(ic_h.max())],
        bc_h_mean=[float(hb[:, 0].mean()), float(hb[:, 1].mean())],
        bc_u_mean=[float(ub[:, 0].mean()), float(ub[:, 1].mean())],
        bc_check=bc_chk, obs_filter_sigma=int(info['filter_sigma']),
    )))
    print('SI-EXPORT-OK', flush=True)


if __name__ == '__main__':
    main()
