import torch
import numpy as np
import random
from scipy.stats import qmc  # Quasi-Monte Carlo for Sobol
import config
import os
from scipy.interpolate import RegularGridInterpolator


def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(getattr(config, 'RANDOM_SEED', 42))


# Wrapper for cleaner dynamic sampling
def sample_collocation_points(n_points, mode='random'):
  if mode == 'sobol':
    # Create a Sobol sampler for 2 dimensions (x and t)
    # Using scramble=True for better quasi-random properties, and seed for reproducibility
    sampler = qmc.Sobol(d=2, scramble=True, seed=getattr(config, 'RANDOM_SEED', 42))

    # Generate n_points samples in [0, 1) range
    sobol_samples = sampler.random(n_points)

    x = torch.tensor(sobol_samples[:, 0], dtype=torch.float32).unsqueeze(1)
    t = torch.tensor(sobol_samples[:, 1], dtype=torch.float32).unsqueeze(1)
    return x, t
  else:
    x = torch.tensor(np.random.rand(n_points, 1).astype(np.float32))
    t = torch.tensor(np.random.rand(n_points, 1).astype(np.float32))
    return x, t


def get_ic_points(n_points, ic_mode='full_field', smooth_window=13):
  # t = 0, x in [0, 1]
  # UPDATED: Load IC from pyclaw_solution.npy (t=0 frame) to ensure consistency
  # with the observation window (which starts at physical t=3600).
  # ic_mode:
  #   'full_field'      历史行为，全场随机 n_points 点
  #   'stations'        仅内部站点位置的 t=0 值（station-based IC）
  #   'stations_smooth' 站点 IC + 短时窗去噪：前 smooth_window 帧（dt=10s）的
  #                     站点均值，赋值到窗口中点时刻——白噪声降 √K，均值偏差
  #                     为二阶小量（避免单侧窗的 dh/dt 一阶偏差）
  try:
    if os.path.exists('pyclaw_solution.npy'):
      data = np.load('pyclaw_solution.npy', allow_pickle=True).item()

      # Extract t=0 snapshot (first frame of the sliced data)
      x_grid = data['x']
      h_at_0 = data['h'][0, :] # Shape (Nx,)
      u_at_0 = data['u'][0, :] # Shape (Nx,)
      t_ic = 0.0

      if ic_mode in ('stations', 'stations_smooth'):
        n_sensors = config.N_SENSORS_IC if hasattr(config, 'N_SENSORS_IC') else 9
        station_x = np.linspace(0, config.X_MAX, n_sensors + 2)[1:-1]
        idx = [np.argmin(np.abs(x_grid - sx)) for sx in station_x]
        x_val = x_grid[idx]
        if ic_mode == 'stations_smooth':
          K = max(1, int(smooth_window))
          h_val = data['h'][0:K, :][:, idx].mean(axis=0)
          u_val = data['u'][0:K, :][:, idx].mean(axis=0)
          t_ic = float(np.asarray(data['t'][0:K]).mean())
        else:
          h_val = h_at_0[idx]
          u_val = u_at_0[idx]
        n_points = len(idx)
      else:
        # Randomly sample points from this snapshot
        indices = np.random.choice(len(x_grid), n_points)
        x_val = x_grid[indices]
        h_val = h_at_0[indices]
        u_val = u_at_0[indices]

      x_norm = x_val / config.X_MAX

      x = torch.tensor(x_norm, dtype=torch.float32).unsqueeze(1)
      t = torch.full((n_points, 1), t_ic / config.T_MAX, dtype=torch.float32)
      h = torch.tensor(h_val, dtype=torch.float32).unsqueeze(1)
      u = torch.tensor(u_val, dtype=torch.float32).unsqueeze(1)
      return x, t, h, u
  except Exception as e:
    print(f"Warning: Could not load IC from pyclaw_solution.npy: {e}.")

  # Fallback
  x = torch.tensor(np.random.rand(n_points, 1).astype(np.float32))
  t = torch.zeros((n_points, 1), dtype=torch.float32)
  h = torch.ones((n_points, 1)) * 1.5
  u = torch.ones((n_points, 1)) * (20.0 / (15.0 * 1.5))
  return x, t, h, u


def get_bc_points(n_points, t_norm_max=1.0):
  """真值 BC（历史行为）：边界列直接读 truth 解。

  t_norm_max<1 时把采样时间限制在 [0, t_norm_max]（LOO 时间划分下只用
  训练时间段的 BC 目标；插值本身在范围内取值等价于截断 t_grid）。
  """
  t_hi = float(min(max(t_norm_max, 0.0), 1.0))
  n_half = n_points // 2
  t0 = torch.tensor((np.random.rand(n_half, 1) * t_hi).astype(np.float32))
  x0 = torch.zeros((n_half, 1), dtype=torch.float32)
  x1 = torch.ones((n_points - n_half, 1), dtype=torch.float32)
  t1 = torch.tensor((np.random.rand(n_points - n_half, 1) * t_hi).astype(np.float32))

  try:
    source_file = 'pyclaw_solution.npy'
    if os.path.exists(source_file):
      data = np.load(source_file, allow_pickle=True).item()
      t_grid = data['t']
      h_in_trace = data['h'][:, 0]
      u_in_trace = data['u'][:, 0]
      h_out_trace = data['h'][:, -1]
      u_out_trace = data['u'][:, -1]

      t0_phys = t0.numpy().flatten() * config.T_MAX
      h0_val_np = np.interp(t0_phys, t_grid, h_in_trace)
      u0_val_np = np.interp(t0_phys, t_grid, u_in_trace)

      h0_val = torch.tensor(h0_val_np, dtype=torch.float32).unsqueeze(1)
      u0_val = torch.tensor(u0_val_np, dtype=torch.float32).unsqueeze(1)

      t1_phys = t1.numpy().flatten() * config.T_MAX
      h1_val_np = np.interp(t1_phys, t_grid, h_out_trace)
      u1_val_np = np.interp(t1_phys, t_grid, u_out_trace)

      h1_val = torch.tensor(h1_val_np, dtype=torch.float32).unsqueeze(1)
      u1_val = torch.tensor(u1_val_np, dtype=torch.float32).unsqueeze(1)

      x = torch.cat([x0, x1], dim=0)
      t = torch.cat([t0, t1], dim=0)
      h = torch.cat([h0_val, h1_val], dim=0)
      u = torch.cat([u0_val, u1_val], dim=0)

      mask_h = torch.ones_like(h)
      # mask_u = torch.cat(
      #     [torch.ones_like(u0_val),
      #      torch.zeros_like(u1_val)], dim=0
      # )
      mask_u = torch.ones_like(u)

      return x, t, h, u, mask_h, mask_u

  except Exception as e:
    print(f"Warning: Could not load BC data: {e}.")

  x = torch.cat([x0, x1], dim=0)
  t = torch.cat([t0, t1], dim=0)
  zeros = torch.zeros_like(x)
  ones = torch.ones_like(x)
  return x, t, zeros, zeros, ones, ones


def build_boundary_station_bc(truth, n_points, seed, sigma_h, sigma_u,
                              t_max=7200.0, *, protocol="station-v2", series=None):
  """boundary_station BC：边界处视为测站。

  x=0 与 x=L 各视为一个"虚拟测站"：h/u 直接取真值解在边界列的时间序列，
  加与内部站同规格的观测噪声（draw_station_noise，同 σh/σu 实现）——
  替代 station_extrap 的"最近站含噪序列 + 站≈边界外推假设"。两边界
  h、u 双分量均约束（真实测量两分量互相一致，v3.4 的 Q_est 出口过约束
  问题不适用——那针对的是派生值 u=Q_est/(B·h)）。

  信息结构披露：相比 station_extrap，这等于在 x=0/L 新增 2 个观测点
  （仅作 BC 输入，不进 data loss 站集合）。
  """
  from obs_noise import draw_station_noise
  x = np.asarray(truth['x'], float)
  t = np.asarray(truth['t'], float)
  H = np.asarray(truth['h'], float)   # (n_t, n_x)
  U = np.asarray(truth['u'], float)
  i0 = int(np.argmin(np.abs(x)))
  iL = int(np.argmin(np.abs(x - x[-1])))
  nh, nu = draw_station_noise(2, len(t), seed, sigma_h, sigma_u, layout="boundary", protocol=protocol)
  hb = H[:, [i0, iL]] + (nh.T if nh is not None else 0.)
  ub = U[:, [i0, iL]] + (nu.T if nu is not None else 0.)
  if series is not None:
    series.update(bc_t=t.copy(), bc_h=hb, bc_u=ub)

  n_half = n_points // 2
  t_hi = float(t[-1])
  t0 = np.random.uniform(0.0, t_hi, n_half)
  t1 = np.random.uniform(0.0, t_hi, n_points - n_half)
  h0 = np.interp(t0, t, hb[:, 0]); u0 = np.interp(t0, t, ub[:, 0])
  h1 = np.interp(t1, t, hb[:, 1]); u1 = np.interp(t1, t, ub[:, 1])
  xs = torch.cat([torch.zeros((n_half, 1)), torch.ones((n_points - n_half, 1))], dim=0)
  ts = torch.tensor(np.concatenate([t0, t1]) / t_max, dtype=torch.float32).unsqueeze(1)
  hs = torch.tensor(np.concatenate([h0, h1]), dtype=torch.float32).unsqueeze(1)
  us = torch.tensor(np.concatenate([u0, u1]), dtype=torch.float32).unsqueeze(1)
  return xs, ts, hs, us, torch.ones_like(hs), torch.ones_like(us)


def build_station_extrap_bc(n_points, h_obs, u_obs, t_obs, n_sensors, q_est,
                            q_times_s, B=15.0, t_max=7200.0):
  """station_extrap BC（统一信息协议）：边界条件全部来自观测。

  - 上游 x=0：h ← 最近站（首个内部站）含噪 h 序列；u ← Q_est/(B·h)
  - 下游 x=L：h ← 最近站（末个内部站）含噪 h 序列；u ← Q_est/(B·h)
  （u 用 Q_est/(B·h) 而非 Q_est/B——后者是单宽流量 m²/s，速度需要除以深度）
  时间在（可能是训练子窗的）序列覆盖范围内均匀采样；mask 全 1。
  传入的 h_obs/u_obs/t_obs 为 sensor-major (n_sensors*n_time, 1) 张量。
  """
  h2 = h_obs.detach().cpu().numpy().reshape(n_sensors, -1)
  t2 = t_obs.detach().cpu().numpy().reshape(n_sensors, -1)[0]
  t_phys = t2 * t_max
  t_hi = float(t_phys[-1])

  n_half = n_points // 2
  t0 = np.random.uniform(0.0, t_hi, n_half)
  t1 = np.random.uniform(0.0, t_hi, n_points - n_half)

  h0 = np.interp(t0, t_phys, h2[0])
  h1 = np.interp(t1, t_phys, h2[-1])
  q0 = np.interp(t0, q_times_s, q_est)
  q1 = np.interp(t1, q_times_s, q_est)
  u0 = q0 / (B * np.maximum(h0, 0.1))
  u1 = q1 / (B * np.maximum(h1, 0.1))

  x = torch.cat([torch.zeros((n_half, 1)), torch.ones((n_points - n_half, 1))], dim=0)
  t = torch.tensor(np.concatenate([t0, t1]) / t_max, dtype=torch.float32).unsqueeze(1)
  h = torch.tensor(np.concatenate([h0, h1]), dtype=torch.float32).unsqueeze(1)
  u = torch.tensor(np.concatenate([u0, u1]), dtype=torch.float32).unsqueeze(1)
  # v3.4：下游出口只约束 h（stage-only）——亚临界流下同时强加
  # h 和 u=Q_est/(B·h) 是过约束，且把 Q_est 偏差直接灌进出口的 h；DA 的出口
  # 是 extrap。上游仍双分量（入流物理上两个都已知识化：Q_est + 外推 h）。
  mask_u = torch.cat([torch.ones((n_half, 1)), torch.zeros((n_points - n_half, 1))], dim=0)
  return x, t, h, u, torch.ones_like(h), mask_u


def get_interior_data_points(n_points_ignored, num_sensors=None):
  """
    UPDATED: Load FULL TIME-SERIES data from specific spatial sensors.
    Sensors at x = [2000, 4000, 6000, 8000] meters.
    Ignores 'n_points_ignored' - we return ALL time steps for the sensors.
    """
  if not os.path.exists('pyclaw_solution.npy'):
    print("Error: pyclaw_solution.npy not found for data supervision.")
    return None, None, None, None

  # N=0 Case: Return None immediately
  if num_sensors is not None and num_sensors == 0:
    return None, None, None, None

  # Load Full Solution
  data = np.load('pyclaw_solution.npy', allow_pickle=True).item()
  X_grid = data['x']  # (Nx,)
  T_grid = data['t']  # (Nt,)
  H_grid = data['h']  # (Nt, Nx)
  U_grid = data['u']  # (Nt, Nx)

  # 1. Define Sensor Locations
  # Default 4 sensors
  all_sensor_locs = [2000.0, 4000.0, 6000.0, 8000.0]

  # Filter if num_sensors is specified
  if num_sensors is not None:
    if num_sensors > len(all_sensor_locs):
      print(
          f"Warning: Requested {num_sensors} sensors, but only {len(all_sensor_locs)} available. Using all."
      )
      sensor_locs = all_sensor_locs
    else:
      sensor_locs = all_sensor_locs[:num_sensors]
  else:
    sensor_locs = all_sensor_locs

  sensor_indices = []

  # Find closest grid index for each sensor
  for loc in sensor_locs:
    idx = np.argmin(np.abs(X_grid - loc))
    sensor_indices.append(idx)

  # 2. Extract FULL Time Series at these indices
  x_list, t_list, h_list, u_list = [], [], [], []

  # We take ALL available time points
  time_indices = np.arange(len(T_grid))

  for i, x_idx in enumerate(sensor_indices):
    x_val = X_grid[x_idx]

    # Get full time series for this sensor
    t_vals = T_grid[time_indices]
    h_vals = H_grid[time_indices, x_idx]
    u_vals = U_grid[time_indices, x_idx]

    # Create x array (constant for this sensor)
    x_vals = np.full_like(t_vals, x_val)

    x_list.append(x_vals)
    t_list.append(t_vals)
    h_list.append(h_vals)
    u_list.append(u_vals)

  # 3. Concatenate and Convert
  x_concat = np.concatenate(x_list)
  t_concat = np.concatenate(t_list)
  h_concat = np.concatenate(h_list)
  u_concat = np.concatenate(u_list)

  # Normalize inputs
  x_norm = x_concat / config.X_MAX
  t_norm = t_concat / config.T_MAX

  x_out = torch.tensor(x_norm, dtype=torch.float32).unsqueeze(1)
  t_out = torch.tensor(t_norm, dtype=torch.float32).unsqueeze(1)
  h_out = torch.tensor(h_concat, dtype=torch.float32).unsqueeze(1)
  u_out = torch.tensor(u_concat, dtype=torch.float32).unsqueeze(1)

  return x_out, t_out, h_out, u_out


def get_1km_sensor_data():
  """
    Extracts sensor data at 1km intervals: x = [0, 1000, 2000, ..., 10000] (11 stations).
    Returns full time-series for these locations.
    """
  if not os.path.exists('pyclaw_solution.npy'):
    print("Error: pyclaw_solution.npy not found.")
    return None, None, None, None

  data = np.load('pyclaw_solution.npy', allow_pickle=True).item()
  X_grid = data['x']
  T_grid = data['t']
  H_grid = data['h']
  U_grid = data['u']

  # 1. Define Sensor Locations (0 to 10000 step 1000)
  sensor_locs = np.linspace(0, 10000, 11)

  sensor_indices = []
  for loc in sensor_locs:
    idx = np.argmin(np.abs(X_grid - loc))
    sensor_indices.append(idx)

  # 2. Extract Data
  x_list, t_list, h_list, u_list = [], [], [], []
  time_indices = np.arange(len(T_grid))

  for x_idx in sensor_indices:
    x_val = X_grid[x_idx]
    t_vals = T_grid[time_indices]
    h_vals = H_grid[time_indices, x_idx]
    u_vals = U_grid[time_indices, x_idx]

    x_vals = np.full_like(t_vals, x_val)

    x_list.append(x_vals)
    t_list.append(t_vals)
    h_list.append(h_vals)
    u_list.append(u_vals)

  x_concat = np.concatenate(x_list)
  t_concat = np.concatenate(t_list)
  h_concat = np.concatenate(h_list)
  u_concat = np.concatenate(u_list)

  x_norm = x_concat / config.X_MAX
  t_norm = t_concat / config.T_MAX

  return (
      torch.tensor(x_norm, dtype=torch.float32).unsqueeze(1),
      torch.tensor(t_norm, dtype=torch.float32).unsqueeze(1),
      torch.tensor(h_concat, dtype=torch.float32).unsqueeze(1),
      torch.tensor(u_concat, dtype=torch.float32).unsqueeze(1)
  )


def get_global_sobol_data(n_points=2000):
  """
    Samples observation points freely from the entire spatiotemporal domain
    using a global Sobol sequence.
    """
  if not os.path.exists('pyclaw_solution.npy'):
    print("Error: pyclaw_solution.npy not found.")
    return None, None, None, None

  data = np.load('pyclaw_solution.npy', allow_pickle=True).item()
  X_grid = data['x']  # (Nx,)
  T_grid = data['t']  # (Nt,)
  H_grid = data['h']  # (Nt, Nx)
  U_grid = data['u']  # (Nt, Nx)

  # Create meshgrid
  T_mesh, X_mesh = np.meshgrid(T_grid, X_grid, indexing='ij')

  # Flatten
  t_flat = T_mesh.flatten()
  x_flat = X_mesh.flatten()
  h_flat = H_grid.flatten()
  u_flat = U_grid.flatten()

  total_points = len(t_flat)

  # Sobol indices
  # Using scipy qmc for consistency if torch SobolEngine is problematic with dimensions or seed?
  # User asked for SobolEngine previously.
  sobol = torch.quasirandom.SobolEngine(
      dimension=1, scramble=True, seed=config.RANDOM_SEED
  )
  samples = sobol.draw(n_points)

  indices = (samples.flatten() * total_points).long().numpy()

  x_sel = x_flat[indices]
  t_sel = t_flat[indices]
  h_sel = h_flat[indices]
  u_sel = u_flat[indices]

  x_norm = x_sel / config.X_MAX
  t_norm = t_sel / config.T_MAX

  return (
      torch.tensor(x_norm, dtype=torch.float32).unsqueeze(1),
      torch.tensor(t_norm, dtype=torch.float32).unsqueeze(1),
      torch.tensor(h_sel, dtype=torch.float32).unsqueeze(1),
      torch.tensor(u_sel, dtype=torch.float32).unsqueeze(1)
  )


def get_global_sobol_data(n_points=2000):
  """
    Samples observation points freely from the entire spatiotemporal domain
    using a global Sobol sequence.
    """
  if not os.path.exists('pyclaw_solution.npy'):
    print("Error: pyclaw_solution.npy not found.")
    return None, None, None, None

  data = np.load('pyclaw_solution.npy', allow_pickle=True).item()
  X_grid = data['x']  # (Nx,)
  T_grid = data['t']  # (Nt,)
  H_grid = data['h']  # (Nt, Nx)
  U_grid = data['u']  # (Nt, Nx)

  # Create meshgrid to associate every h, u value with its (t, x) coordinate
  # Note: meshgrid default is usually 'xy' (Cartesian), so T corresponds to axis 0, X to axis 1?
  # numpy indexing is H_grid[t_idx, x_idx].
  # So we want T_mesh[i, j] = T_grid[i] and X_mesh[i, j] = X_grid[j]
  T_mesh, X_mesh = np.meshgrid(T_grid, X_grid, indexing='ij')

  # Flatten everything
  t_flat = T_mesh.flatten()
  x_flat = X_mesh.flatten()
  h_flat = H_grid.flatten()
  u_flat = U_grid.flatten()

  total_points = len(t_flat)

  # Use Sobol to pick INDICES
  # Ideally Sobol generates floats in [0, 1). We map these to indices [0, total_points-1].
  sobol = torch.quasirandom.SobolEngine(
      dimension=1, scramble=True, seed=config.RANDOM_SEED
  )
  samples = sobol.draw(n_points)  # (n_points, 1) in [0, 1)

  # Map to indices
  indices = (samples.flatten() * total_points).long().numpy()

  # Extract data
  x_sel = x_flat[indices]
  t_sel = t_flat[indices]
  h_sel = h_flat[indices]
  u_sel = u_flat[indices]

  return (
      torch.tensor(x_norm, dtype=torch.float32).unsqueeze(1),
      torch.tensor(t_norm, dtype=torch.float32).unsqueeze(1),
      torch.tensor(h_sel, dtype=torch.float32).unsqueeze(1),
      torch.tensor(u_sel, dtype=torch.float32).unsqueeze(1)
  )


def get_internal_sensors(
    n_internal_sensors,
    domain_len=config.X_MAX,
    layout='uniform',
    time_subsample=None,
    source_file='pyclaw_solution.npy',
):
  """

    Generates n_internal_sensors locations EXCLUDING boundaries (0 and domain_len).
    Supports 'uniform' (linspace) or 'root_decay' (user specified formula).

    Extracts time-series for these locations.

    Args:
        time_subsample: int or None. 若设置，则每隔 time_subsample 秒取一个时间点
                        (默认 None = 使用全部时间点)

    """
  if not os.path.exists(source_file):
    print(f"Error: {source_file} not found.")
    return None, None, None, None

  data = np.load(source_file, allow_pickle=True).item()
  X_grid = data['x']
  T_grid = data['t']
  H_grid = data['h']
  U_grid = data['u']
  if n_internal_sensors == 0:
    # Return empty tensors

    return (
        torch.tensor([]), torch.tensor([]), torch.tensor([]), torch.tensor([])
    )

  if n_internal_sensors < 0:

    print("Error: n_internal_sensors must be non-negative.")

    return None, None, None, None

  # Generate sensor locations based on layout
  if isinstance(layout, (list, np.ndarray, torch.Tensor)):
      sensor_locs = np.array(layout, dtype=np.float32)
      n_internal_sensors = len(sensor_locs)
  elif layout == 'random':
      sensor_locs = np.sort(np.random.uniform(0.0, domain_len, n_internal_sensors))
  elif layout == 'root_decay':
      # Formula: x_k = L * [1 - sqrt(1 - k/(N+1))]
      # k = 1..N
      k_vals = np.arange(1, n_internal_sensors + 1)
      sensor_locs = domain_len * (1.0 - np.sqrt(1.0 - k_vals / (n_internal_sensors + 1)))
      # Sort just in case, though the formula is monotonic
      sensor_locs = np.sort(sensor_locs)
  else:
      # Default: Uniform
      # Generate n_internal_sensors + 2 points including boundaries, then slice off boundaries
      full_linspace = np.linspace(0, domain_len, n_internal_sensors + 2)
      sensor_locs = full_linspace[1:-1]  # Take only the internal points

  sensor_indices = []

  for loc in sensor_locs:

    idx = np.argmin(np.abs(X_grid - loc))

    sensor_indices.append(idx)

  # 2. Extract Data — 支持时间降采样

  x_list, t_list, h_list, u_list = [], [], [], []

  if time_subsample is not None and time_subsample > 0:
    dt = T_grid[1] - T_grid[0] if len(T_grid) > 1 else 10.0
    step = max(1, int(time_subsample / dt))
    time_indices = np.arange(0, len(T_grid), step)
    print(f"   Time subsample: every {time_subsample}s → {len(time_indices)}/{len(T_grid)} points (step={step})")
  else:
    time_indices = np.arange(len(T_grid))

  for x_idx in sensor_indices:

    x_val = X_grid[x_idx]

    t_vals = T_grid[time_indices]

    h_vals = H_grid[time_indices, x_idx]

    u_vals = U_grid[time_indices, x_idx]

    x_vals = np.full_like(t_vals, x_val)

    x_list.append(x_vals)

    t_list.append(t_vals)

    h_list.append(h_vals)

    u_list.append(u_vals)

  x_concat = np.concatenate(x_list)

  t_concat = np.concatenate(t_list)

  h_concat = np.concatenate(h_list)

  u_concat = np.concatenate(u_list)

  x_norm = x_concat / config.X_MAX

  t_norm = t_concat / config.T_MAX

  return (
      torch.tensor(x_norm, dtype=torch.float32).unsqueeze(1),
      torch.tensor(t_norm, dtype=torch.float32).unsqueeze(1),
      torch.tensor(h_concat, dtype=torch.float32).unsqueeze(1),
      torch.tensor(u_concat, dtype=torch.float32).unsqueeze(1)
  )
