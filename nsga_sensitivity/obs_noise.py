"""Shared observation-noise utilities for PINN trainers and DA baselines.

统一的观测噪声注入：绝对物理单位 (sigma_h [m], sigma_u [m/s]) + 专用 seed。
- sigma=0 时严格 no-op（保证无噪路径与历史结果 bit 级一致）；
- 噪声用独立 np.random.default_rng 流（seed, seed+1），不污染全局 RNG；
- 旧的相对噪声键 noise_level 保持原实现不动（见 trainer/train_curriculum
  中的 legacy 分支），本模块只服务绝对单位键 noise_sigma_h / noise_sigma_u。
"""
import numpy as np

try:
    import torch
except ImportError:  # 允许纯 numpy 端（DA）使用本模块
    torch = None


def draw_station_noise(n_sensors, n_time, seed, sigma_h, sigma_u):
    """规范化的站点噪声实现，布局 (n_sensors, n_time)。

    h 与 u 使用独立随机流 (seed, seed+1)，同一 (seed, sigma) 下可精确复现，
    且不同形状的抽样互不影响。
    """
    noise_h = noise_u = None
    if sigma_h is not None and float(sigma_h) > 0.0:
        noise_h = np.random.default_rng(int(seed)).normal(
            0.0, float(sigma_h), (n_sensors, n_time)
        ).astype(np.float32)
    if sigma_u is not None and float(sigma_u) > 0.0:
        noise_u = np.random.default_rng(int(seed) + 1).normal(
            0.0, float(sigma_u), (n_sensors, n_time)
        ).astype(np.float32)
    return noise_h, noise_u


def _denoise_window(exp_config, rel_noise):
    denoise = exp_config.get('denoise', 'auto')
    if denoise == 'auto':
        return max(2, int(rel_noise * 50)) if rel_noise > 0.005 else 0
    if not denoise:
        return 0
    explicit = exp_config.get('noise_filter_sigma')
    if explicit:
        return int(explicit)
    return max(2, int(rel_noise * 50)) if rel_noise > 0 else 0


def apply_pinnoise(h_obs, u_obs, n_sensors, exp_config, device):
    """对 PINN 站点序列 (n_sensors*n_time, 1) 注入绝对单位高斯噪声。

    返回 (h_obs, u_obs, info)；sigmas 均为 0 时原样返回。
    预滤波（时间维高斯平滑）默认 auto：相对噪声 >0.5% 才启用，
    窗口 = max(2, int(rel*50))，与旧相对噪声实现的经验一致。
    """
    sigma_h = float(exp_config.get('noise_sigma_h', 0.0) or 0.0)
    sigma_u = float(exp_config.get('noise_sigma_u', 0.0) or 0.0)
    if sigma_h <= 0.0 and sigma_u <= 0.0:
        return h_obs, u_obs, {'sigma_h': 0.0, 'sigma_u': 0.0, 'filter_sigma': 0}

    n_time = h_obs.numel() // n_sensors
    seed = int(exp_config.get('noise_seed', exp_config.get('seed', 42)))
    noise_h, noise_u = draw_station_noise(
        n_sensors, n_time, seed, sigma_h, sigma_u
    )

    h_np = h_obs.detach().cpu().numpy().reshape(n_sensors, n_time).astype(np.float32)
    u_np = u_obs.detach().cpu().numpy().reshape(n_sensors, n_time).astype(np.float32)
    if noise_h is not None:
        h_np = h_np + noise_h
    if noise_u is not None:
        u_np = u_np + noise_u

    rel = max(
        sigma_h / max(float(h_obs.std()), 1e-12),
        sigma_u / max(float(u_obs.std()), 1e-12),
    )
    filter_sigma = _denoise_window(exp_config, rel)
    if filter_sigma > 0:
        from scipy.ndimage import gaussian_filter1d
        for arr in (h_np, u_np):
            for s in range(arr.shape[0]):
                arr[s] = gaussian_filter1d(arr[s], sigma=filter_sigma)

    h_out = torch.tensor(h_np.reshape(-1, 1), dtype=torch.float32).to(device)
    u_out = torch.tensor(u_np.reshape(-1, 1), dtype=torch.float32).to(device)
    info = {
        'sigma_h': sigma_h,
        'sigma_u': sigma_u,
        'noise_seed': seed,
        'filter_sigma': filter_sigma,
    }
    print(
        f"   Noise injected: sigma_h={sigma_h} m, sigma_u={sigma_u} m/s, "
        f"seed={seed}, prefilter_sigma={filter_sigma}"
    )
    return h_out, u_out, info


def perturb_ic_bc(h_t, u_t, exp_config, stream_offset_h, stream_offset_u):
    """对 IC 或 BC 目标张量 (N,1) 注入绝对单位噪声；独立随机流 seed+offset。"""
    import torch
    sigma_h = float(exp_config.get('noise_sigma_h', 0.0) or 0.0)
    sigma_u = float(exp_config.get('noise_sigma_u', 0.0) or 0.0)
    if sigma_h <= 0.0 and sigma_u <= 0.0:
        return h_t, u_t
    seed = int(exp_config.get('noise_seed', exp_config.get('seed', 42)))
    device = h_t.device
    h_np = h_t.detach().cpu().numpy()
    u_np = u_t.detach().cpu().numpy()
    if sigma_h > 0.0:
        h_np = h_np + np.random.default_rng(seed + stream_offset_h).normal(
            0.0, sigma_h, h_np.shape
        ).astype(np.float32)
    if sigma_u > 0.0:
        u_np = u_np + np.random.default_rng(seed + stream_offset_u).normal(
            0.0, sigma_u, u_np.shape
        ).astype(np.float32)
    return (
        torch.tensor(h_np, dtype=torch.float32).to(device),
        torch.tensor(u_np, dtype=torch.float32).to(device),
    )


def noisy_boundary_q(exp_config):
    """加噪后的边界 q 列（x=0 与 x=L）：q=(h+ε_h)(u+ε_u)，ε 流 seed+6/7、seed+8/9。

    与 get_full_sensor_data 同源读取 cwd 的 pyclaw_solution.npy；返回
    (q0, qL) 两个 (n_time, 1) float32 张量（CPU）。sigma=0 时返回干净值。
    """
    import torch
    sigma_h = float(exp_config.get('noise_sigma_h', 0.0) or 0.0)
    sigma_u = float(exp_config.get('noise_sigma_u', 0.0) or 0.0)
    data = np.load('pyclaw_solution.npy', allow_pickle=True).item()
    seed = int(exp_config.get('noise_seed', exp_config.get('seed', 42)))
    out = []
    for k, (oh, ou) in enumerate(((6, 7), (8, 9))):
        h = data['h'][:, 0 if k == 0 else -1].astype(np.float32)
        u = data['u'][:, 0 if k == 0 else -1].astype(np.float32)
        if sigma_h > 0.0:
            h = h + np.random.default_rng(seed + oh).normal(
                0.0, sigma_h, h.shape
            ).astype(np.float32)
        if sigma_u > 0.0:
            u = u + np.random.default_rng(seed + ou).normal(
                0.0, sigma_u, u.shape
            ).astype(np.float32)
        out.append(torch.tensor((h * u).reshape(-1, 1), dtype=torch.float32))
    return out[0], out[1]
def corrupt_da_observations(y_obs, n_h, obs_mode, config, time_idx=None,
                            n_sensors=9, n_time_full=721):
    """对打包后的 DA 观测向量注入绝对单位噪声（原地不修改，返回新数组）。

    v3.4（公平性审计）：time_idx 给出 y 中各时刻在共享
    (n_sensors, n_time_full) 噪声数组中的列索引时，**与 PINN 使用同一噪声
    实现**（draw_station_noise 同 seed/形状 → 逐元素一致），此前为独立实现
    （样本数不同），README 已披露；v3.4 起终局对比必须用共享模式。
    time_idx=None = legacy 独立实现（向后兼容，v3.4 对比不得使用）。
    y 布局（h+u）：[h.ravel(), u.ravel()]，各段 time-major (n_time*n_sensors)。
    sigma=0 时原样返回。
    """
    sigma_h = float(config.get('noise_sigma_h', 0.0) or 0.0)
    sigma_u = float(config.get('noise_sigma_u', 0.0) or 0.0)
    if sigma_h <= 0.0 and sigma_u <= 0.0:
        return y_obs
    seed = int(config.get('noise_seed', config.get('seed', 42)))
    y = np.asarray(y_obs, dtype=float).copy()

    if time_idx is not None:
        # 共享实现：从 PINN 同一 (n_sensors, n_time_full) 数组按时刻取列
        arr_h, arr_u = draw_station_noise(
            n_sensors, int(n_time_full), seed, sigma_h, sigma_u
        )
        ti = np.asarray(time_idx)
        nh = arr_h[:, ti].T.ravel() if arr_h is not None else None
        nu = arr_u[:, ti].T.ravel() if arr_u is not None else None
        if obs_mode in ('h+u', 'h+noise_u'):
            if nh is not None:
                y[:n_h] += nh
            if nu is not None:
                y[n_h:] += nu
        elif obs_mode == 'h-only':
            if nh is not None:
                y += nh
        else:
            if nu is not None:
                y += nu
        print(f"   [DA] obs noise injected (SHARED realization with PINN): "
              f"sigma_h={sigma_h} m, sigma_u={sigma_u} m/s, seed={seed}")
        return y

    # legacy 独立实现
    if obs_mode in ('h+u', 'h+noise_u'):
        if sigma_h > 0.0:
            y[:n_h] += np.random.default_rng(seed).normal(
                0.0, sigma_h, n_h
            )
        if sigma_u > 0.0:
            y[n_h:] += np.random.default_rng(seed + 1).normal(
                0.0, sigma_u, y.size - n_h
            )
    elif obs_mode == 'h-only':
        if sigma_h > 0.0:
            y += np.random.default_rng(seed).normal(0.0, sigma_h, y.size)
    else:
        if sigma_u > 0.0:
            y += np.random.default_rng(seed + 1).normal(0.0, sigma_u, y.size)
    print(
        f"   [DA] obs noise injected: sigma_h={sigma_h} m, "
        f"sigma_u={sigma_u} m/s, seed={seed}"
    )
    return y
