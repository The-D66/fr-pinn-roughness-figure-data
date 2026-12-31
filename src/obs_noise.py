"""Shared observation-noise utilities for PINN trainers and DA baselines.

统一的观测噪声注入：绝对物理单位 (sigma_h [m], sigma_u [m/s]) + 专用 seed。
- sigma=0 时严格 no-op（保证无噪路径与历史结果 bit 级一致）；
- 噪声用独立的重复、测站、变量子流，不污染全局 RNG；
- 旧的相对噪声键 noise_level 保持原实现不动（见 trainer/train_curriculum
  中的 legacy 分支），本模块只服务绝对单位键 noise_sigma_h / noise_sigma_u。
"""
import numpy as np

try:
    import torch
except ImportError:  # 允许纯 numpy 端（DA）使用本模块
    torch = None


PROTOCOL = "station-v2"


def stream(seed, *key):
    return np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(2, *key)))


def draw_station_noise(n_sensors, n_time, seed, sigma_h, sigma_u, *,
                       layout="auto", protocol=PROTOCOL):
    """WRR: 9 内站、2 端点与 11 站整组抽样逐元素一致。其他布局可显式指定。
    两端点的流编号固定为 0 和 1。内站按上游到下游依次编号 2,3,...。
    legacy 仅供按原始设置复核已存档数据。
    """
    if layout == "auto":
        layout = {2: "boundary", 11: "full"}.get(n_sensors, "interior")
    if layout == "boundary" and n_sensors == 2:
        ids = [0, 1]
    elif layout == "full" and n_sensors >= 2:
        ids = [0, *range(2, n_sensors), 1]
    elif layout == "interior":
        ids = list(range(2, n_sensors+2))
    else:
        raise ValueError(f"Invalid station layout {layout!r}, count={n_sensors}")
    if protocol not in (PROTOCOL, "legacy"):
        raise ValueError(f"Unknown observation protocol {protocol}")

    def draw(channel, sigma):
        if sigma is None or sigma == 0:
            return None
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("Noise scale must be finite and nonnegative")
        if protocol == "legacy":
            return np.random.default_rng(int(seed)+channel).normal(
                0., sigma, (n_sensors, n_time)).astype(np.float32)
        return np.array([stream(seed, 0, i, channel).normal(0., sigma, n_time)
                         for i in ids], dtype=np.float32).reshape(n_sensors, n_time)
    return draw(0, sigma_h), draw(1, sigma_u)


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
        n_sensors, n_time, seed, sigma_h, sigma_u, layout="interior",
        protocol=exp_config.get("noise_protocol", PROTOCOL)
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
    """对 IC 或 BC 目标张量 (N,1) 注入绝对单位噪声；独立子流。"""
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
        h_np = h_np + stream(seed, 1, stream_offset_h).normal(
            0.0, sigma_h, h_np.shape
        ).astype(np.float32)
    if sigma_u > 0.0:
        u_np = u_np + stream(seed, 1, stream_offset_u).normal(
            0.0, sigma_u, u_np.shape
        ).astype(np.float32)
    return (
        torch.tensor(h_np, dtype=torch.float32).to(device),
        torch.tensor(u_np, dtype=torch.float32).to(device),
    )


def noisy_boundary_q(exp_config):
    """加噪后的边界 q 列（x=0 与 x=L）：q=(h+ε_h)(u+ε_u)，ε 使用独立子流。

    与 get_full_sensor_data 同源读取 cwd 的 pyclaw_solution.npy；返回
    (q0, qL) 两个 (n_time, 1) float32 张量（CPU）。sigma=0 时返回干净值。
    """
    import torch
    sigma_h = float(exp_config.get('noise_sigma_h', 0.0) or 0.0)
    sigma_u = float(exp_config.get('noise_sigma_u', 0.0) or 0.0)
    data = np.load(exp_config.get('data_path', 'pyclaw_solution.npy'), allow_pickle=True).item()
    seed = int(exp_config.get('noise_seed', exp_config.get('seed', 42)))
    out = []
    for k, (oh, ou) in enumerate(((6, 7), (8, 9))):
        h = data['h'][:, 0 if k == 0 else -1].astype(np.float32)
        u = data['u'][:, 0 if k == 0 else -1].astype(np.float32)
        if sigma_h > 0.0:
            h = h + stream(seed, 2, oh).normal(
                0.0, sigma_h, h.shape
            ).astype(np.float32)
        if sigma_u > 0.0:
            u = u + stream(seed, 2, ou).normal(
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
            n_sensors, int(n_time_full), seed, sigma_h, sigma_u,
            protocol=config.get("noise_protocol", PROTOCOL)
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
            y[:n_h] += stream(seed, 3, 0).normal(
                0.0, sigma_h, n_h
            )
        if sigma_u > 0.0:
            y[n_h:] += stream(seed, 3, 1).normal(
                0.0, sigma_u, y.size - n_h
            )
    elif obs_mode == 'h-only':
        if sigma_h > 0.0:
            y += stream(seed, 3, 0).normal(0.0, sigma_h, y.size)
    else:
        if sigma_u > 0.0:
            y += stream(seed, 3, 1).normal(0.0, sigma_u, y.size)
    print(
        f"   [DA] obs noise injected: sigma_h={sigma_h} m, "
        f"sigma_u={sigma_u} m/s, seed={seed}"
    )
    return y
