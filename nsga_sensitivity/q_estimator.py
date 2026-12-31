"""Operational inflow estimation from noisy station observations.

统一信息协议：入流过程 Q_in(t) 不再作为先验真值提供给
任何一方，而是由 9 个内部站的含噪 h/u 观测估计。FR-PINN（bg-OI IC spin-up /
station_extrap BC）与 DA（前向 PyClaw twin）共用同一估计，保证两侧信息口径一致。

噪声实现说明（审计校准）：Q_est 本身与 PINN 站点观测是**同一噪声实现**
（obs_noise.draw_station_noise 同 seed/形状，实测两侧 Q_est 逐位一致）；v3.4 起 DA
同化向量 y_obs 经 time_idx 从同一数组取值（共享实现）；legacy 独立实现保留
于 time_idx=None 路径，仅向后兼容。
"""
import numpy as np

X_MAX = 10000.0
T_MAX = 7200.0
T_SHIFT = 3600.0  # 求解器主循环时钟相对观测窗的平移


def estimate_q_in(h_obs, u_obs, n_sensors, B=15.0, station_x_m=None,
                  dt_s=10.0, storage_correct=False, smooth_sigma_s=210.0):
    """Q_est(t) = mean_s [B·h(x_s,t)·u(x_s,t)]，多站平均抑制单站噪声。

    storage_correct=True 时做蓄量修正（审计，v3.3）：
        Q_in(t) ≈ B·h_s·u_s(t) + B·∫_0^{x_s} ∂h/∂t dx
    站点 B·h·u 是河段内部流量而非边界入流——蓄水释放使下游站系统性偏高
    （实测 bias +2.44 m³/s、逐站沿程单调上升）。修正后（含噪观测 +
    210s 时间平滑）RMSE 从 3.45 降到 ~0.46 m³/s。差分前必须时间平滑：
    裸差分把 σ_h=3mm 放大到 RMSE ~6.5。

    Args:
        h_obs, u_obs: (n_sensors*n_time, 1) sensor-major 张量/数组（含噪），
                      也接受已 reshape 成 (n_sensors, n_time) 的二维数组。
        station_x_m: (n_sensors,) 站位物理坐标 [m]（蓄量修正必需）。
        dt_s: 时间步 [s]（默认 10s，与观测网格一致）。
        smooth_sigma_s: 蓄量修正的时间平滑尺度 [s]（默认 210s，预设）。

    Returns:
        (n_time,) float64 数组。
    """
    try:
        import torch
        if isinstance(h_obs, torch.Tensor):
            h_obs = h_obs.detach().cpu().numpy()
        if isinstance(u_obs, torch.Tensor):
            u_obs = u_obs.detach().cpu().numpy()
    except ImportError:
        pass
    h = np.asarray(h_obs, dtype=np.float64).reshape(n_sensors, -1)
    u = np.asarray(u_obs, dtype=np.float64).reshape(n_sensors, -1)
    q_s = B * h * u

    if storage_correct and station_x_m is not None:
        from scipy.ndimage import gaussian_filter1d
        sig = max(1.0, float(smooth_sigma_s) / float(dt_s))
        h_sm = gaussian_filter1d(h, sig, axis=1)
        dhdt = np.gradient(h_sm, float(dt_s), axis=1)          # (S, T)
        # ∫_0^{x_s} ∂h/∂t dx：站位梯形积分；[0, x_1] 段无观测，用首站值延拓
        xs = np.concatenate([[0.0], np.asarray(station_x_m, dtype=float)])
        dhdt_edges = np.vstack([dhdt[:1], dhdt])               # (S+1, T)
        seg = 0.5 * (dhdt_edges[:-1] + dhdt_edges[1:]) * np.diff(xs)[:, None]
        storage = np.vstack([np.zeros((1, h.shape[1])),
                             np.cumsum(seg, axis=0)])[1:]       # 各站 (S, T)
        return (q_s + B * storage).mean(axis=0)

    return q_s.mean(axis=0)


def obs_times_from_t_obs(t_obs, n_sensors, t_max=T_MAX):
    """(n_sensors*n_time, 1) 归一化 t → (n_time,) 物理秒。"""
    try:
        import torch
        if isinstance(t_obs, torch.Tensor):
            t_obs = t_obs.detach().cpu().numpy()
    except ImportError:
        pass
    t = np.asarray(t_obs, dtype=np.float64).reshape(n_sensors, -1)[0]
    return t * t_max


def make_solver_qin_func(obs_times_s, q_est):
    """把观测窗上的 Q_est 包装成求解器时钟的入流函数。

    求解器主循环时钟 0→10800 s；观测窗 [0, 7200] s 对应 solver_t = obs_t + 3600。
    观测窗外（solver_t < 3600）取 Q_est 首值；warm-up 段不走此函数（固定 Q=20）。
    """
    obs_times_s = np.asarray(obs_times_s, dtype=float)
    q_est = np.asarray(q_est, dtype=float)

    def q_in(solver_t):
        return float(np.interp(float(solver_t) - T_SHIFT, obs_times_s, q_est))

    return q_in
