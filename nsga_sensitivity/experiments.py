"""Gauge utilities for the single-seed sensitivity experiment in Figure S3."""
import numpy as np
import torch
import config as proj_config

def get_sensor_locations(n_sensors, layout, domain_len=10000.0):
    if isinstance(layout, (list, np.ndarray, torch.Tensor)):
        return np.array(layout, dtype=np.float32)
    elif layout == 'random':
        # Reproducible random placement
        return np.sort(np.random.uniform(0.0, domain_len, n_sensors))
    elif layout == 'root_decay':
        k_vals = np.arange(1, n_sensors + 1)
        return domain_len * (1.0 - np.sqrt(1.0 - k_vals / (n_sensors + 1)))
    else: # uniform
        full_linspace = np.linspace(0, domain_len, n_sensors + 2)
        return full_linspace[1:-1]

def _load_da_dynamic_observations(data, sensor_locs, config):
    """Load station h/u series for the DA baselines (v3.4: exact station coords).

    此前取 500 格网最近点（x=4000m 实际取到 4008m，差 1.7σ_h，审计）。
    返回 (times, h_series, u_series, h_downstream, selected_time_idx)；
    selected_time_idx 供 v3.4 共享噪声实现按列取值（与 PINN 同一 realization）。
    """
    times = np.asarray(data['t'], dtype=float)
    valid = np.isfinite(times) & (times >= 0.0) & (times <= proj_config.T_MAX)
    if not np.any(valid):
        raise ValueError("pyclaw_solution.npy contains no observations in the 2-hour window")

    valid_indices = np.flatnonzero(valid)
    n_time = config.get('da_time_points', 4 if config.get('fast_mode', False) else 60)
    if n_time is None:
        selected = valid_indices
    else:
        n_time = max(1, min(int(n_time), len(valid_indices)))
        selected = valid_indices[np.linspace(0, len(valid_indices) - 1, n_time).round().astype(int)]

    sensor_locs = np.asarray(sensor_locs, dtype=float)
    h_interp = np.asarray([
        np.interp(sensor_locs, data['x'], frame)
        for frame in np.asarray(data['h'])[selected]
    ])
    u_interp = np.asarray([
        np.interp(sensor_locs, data['x'], frame)
        for frame in np.asarray(data['u'])[selected]
    ])
    return (
        times[selected],
        h_interp,
        u_interp,
        float(h_interp[-1, -1]),
        selected,
    )

def _pack_da_observations(h_values, u_values, obs_mode):
    if obs_mode == 'h-only':
        return h_values.ravel()
    if obs_mode == 'u-only':
        return u_values.ravel()
    return np.concatenate([h_values.ravel(), u_values.ravel()])
