import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import shutil
import json
import hashlib
import platform
import subprocess
import config
from scipy.stats import wasserstein_distance
from models import InversePINN
from dataset import sample_collocation_points, get_internal_sensors, get_ic_points, get_bc_points
from obs_noise import apply_pinnoise
from utils.logger import setup_output_dir, save_plot_data
from evaluate_inverse import evaluate_inverse

# --- Helper Functions ---


def get_full_sensor_data(n_internal_sensors):
  if not os.path.exists('pyclaw_solution.npy'):
    return None, None, None, None

  data = np.load('pyclaw_solution.npy', allow_pickle=True).item()
  X_grid = data['x']
  T_grid = data['t']
  H_grid = data['h']
  U_grid = data['u']

  if n_internal_sensors > 0:
    internal_locs = np.linspace(0, config.X_MAX, n_internal_sensors + 2)[1:-1]
    locs = np.concatenate([[0.0], internal_locs, [config.X_MAX]])
  else:
    locs = np.array([0.0, config.X_MAX])

  indices = []
  for loc in locs:
    idx = np.argmin(np.abs(X_grid - loc))
    indices.append(idx)

  h_list = []
  q_list = []
  t_norm = torch.tensor(T_grid / config.T_MAX, dtype=torch.float32).unsqueeze(1)

  for idx in indices:
    h = H_grid[:, idx]
    u = U_grid[:, idx]
    q = h * u
    h_list.append(torch.tensor(h, dtype=torch.float32).unsqueeze(1))
    q_list.append(torch.tensor(q, dtype=torch.float32).unsqueeze(1))

  return (
      torch.tensor(locs / config.X_MAX, dtype=torch.float32),
      torch.stack(q_list), torch.stack(h_list), t_norm
  )


def compute_time_derivative_obs(h_obs, t_obs_norm, dt_phys=10.0):
  total = h_obs.shape[0]
  Nt = 721
  if total % Nt != 0:
    return torch.zeros_like(h_obs)

  num_sensors = total // Nt
  h_reshaped = h_obs.view(num_sensors, Nt)

  d_dt = torch.zeros_like(h_reshaped)
  d_dt[:, 1:-1] = (h_reshaped[:, 2:] - h_reshaped[:, :-2]) / (2 * dt_phys)
  d_dt[:, 0] = (h_reshaped[:, 1] - h_reshaped[:, 0]) / dt_phys
  d_dt[:, -1] = (h_reshaped[:, -1] - h_reshaped[:, -2]) / dt_phys

  return d_dt.view(-1, 1)


def compute_grad_norm(loss, params):
  grads = torch.autograd.grad(
      loss, params, retain_graph=True, allow_unused=True
  )
  grad_vec = []
  for g in grads:
    if g is not None:
      grad_vec.append(g.view(-1))
  if not grad_vec:
    return 0.0
  return torch.cat(grad_vec).norm().item()


def get_volume_loss(model, sensor_locs_norm, batch_t_norm, q_data_full):
  loss_vol = 0.0
  device = batch_t_norm.device
  num_intervals = len(sensor_locs_norm) - 1

  t_phys = batch_t_norm * config.T_MAX
  idx_float = t_phys / 10.0
  idx_floor = idx_float.floor().long().clamp(0, 720)
  idx_ceil = (idx_floor + 1).clamp(0, 720)
  alpha = (idx_float - idx_floor).view(-1, 1, 1)

  q_data_T = q_data_full.permute(1, 0, 2).to(device)

  q_floor = q_data_T[idx_floor.flatten()]
  q_ceil = q_data_T[idx_ceil.flatten()]
  q_interp = q_floor + alpha * (q_ceil - q_floor)

  for i in range(num_intervals):
    x_L = sensor_locs_norm[i]
    x_R = sensor_locs_norm[i + 1]
    n_int = 30
    x_pts = torch.linspace(x_L, x_R, n_int, device=device).view(1, -1)

    x_batch = x_pts.repeat(batch_t_norm.shape[0], 1)
    t_batch = batch_t_norm.repeat(1, n_int)

    x_flat = x_batch.reshape(-1, 1).requires_grad_(True)
    t_flat = t_batch.reshape(-1, 1).requires_grad_(True)

    h, _, _, _ = model(x_flat, t_flat)

    grads_h = torch.autograd.grad(
        h, t_flat, grad_outputs=torch.ones_like(h), create_graph=True
    )[0]
    h_t_phys = grads_h * (1.0 / config.T_MAX)

    h_t_matrix = h_t_phys.view(batch_t_norm.shape[0], n_int)
    integral = torch.trapezoid(h_t_matrix, x=x_batch, dim=1) * config.X_MAX

    q_R = q_interp[:, i + 1, 0]
    q_L = q_interp[:, i, 0]
    delta_q = q_R - q_L

    residual = integral + delta_q
    loss_vol += torch.mean(residual**2)

  return loss_vol / num_intervals


def get_inverse_loss(
    model,
    x_obs,
    t_obs,
    h_obs,
    u_obs,
    h_t_obs_phys,
    x_pde,
    t_pde,
    x_ic,
    t_ic,
    h_ic,
    u_ic,
    x_bc,
    t_bc,
    h_bc,
    u_bc,
    mask_h_bc,
    mask_u_bc,
    sensor_locs_norm=None,
    q_full_data=None,
    use_viscosity=False,
    use_ic=True
):

  # 1. Data Loss
  loss_data = torch.tensor(0.0, device=x_pde.device)
  loss_grad_time = torch.tensor(0.0, device=x_pde.device)

  if x_obs.numel() > 0:
    h_pred, u_pred, _ = model.forward_state(x_obs, t_obs)
    loss_data_h = torch.mean((h_pred - h_obs)**2)
    loss_data_u = torch.mean((u_pred - u_obs)**2)
    loss_data = loss_data_h + loss_data_u

  if h_t_obs_phys is not None and x_obs.numel() > 0:
    if not t_obs.requires_grad:
      t_obs.requires_grad = True
    h_pred_g, _, _ = model.forward_state(x_obs, t_obs)
    grads_h = torch.autograd.grad(
        h_pred_g,
        t_obs,
        grad_outputs=torch.ones_like(h_pred_g),
        create_graph=True
    )[0]
    h_t_pred_phys = grads_h * (1.0 / config.T_MAX)
    loss_grad_time = torch.mean((h_t_pred_phys - h_t_obs_phys)**2)

  loss_ic = torch.tensor(0.0, device=x_pde.device)
  if use_ic and x_ic is not None and x_ic.numel() > 0:
    h_ic_pred, u_ic_pred, _ = model.forward_state(x_ic, t_ic)
    loss_ic = torch.mean((h_ic_pred - h_ic)**2 + (u_ic_pred - u_ic)**2)

  h_bc_pred, u_bc_pred, _ = model.forward_state(x_bc, t_bc)
  err_h_bc = (h_bc_pred - h_bc) * mask_h_bc
  err_u_bc = (u_bc_pred - u_bc) * mask_u_bc
  loss_bc = torch.mean(err_h_bc**2 + err_u_bc**2)

  # 2. PDE Loss
  if not x_pde.requires_grad:
    x_pde.requires_grad = True
  if not t_pde.requires_grad:
    t_pde.requires_grad = True

  h, u, q, n_val = model(x_pde, t_pde)
  inv_L = 1.0 / config.X_MAX
  inv_T = 1.0 / config.T_MAX

  grads_h = torch.autograd.grad(
      h, [x_pde, t_pde], grad_outputs=torch.ones_like(h), create_graph=True
  )
  h_x = grads_h[0] * inv_L
  h_t = grads_h[1] * inv_T
  q_x = torch.autograd.grad(
      q, x_pde, grad_outputs=torch.ones_like(q), create_graph=True
  )[0] * inv_L
  grads_u = torch.autograd.grad(
      u, [x_pde, t_pde], grad_outputs=torch.ones_like(u), create_graph=True
  )
  u_x = grads_u[0] * inv_L
  u_t = grads_u[1] * inv_T

  viscosity_term = 0.0

  # Check for viscosity override in model/config context if possible, or pass it in.
  # Since get_inverse_loss is static-like, we need to pass it or rely on config.
  # Best way: Pass viscosity_val as argument.
  # Updating signature first... Wait, I can't easily change signature in replace.
  # Let's rely on the passed `use_viscosity` flag actually being the value if it's float?
  # Or better: The trainer calls this. Trainer has exp_config.

  # For now, let's use the global config.VISCOSITY unless overridden.
  # But we need to support per-experiment viscosity.
  # Let's assume the trainer sets config.VISCOSITY before calling this? No, that's thread-unsafe.

  # Re-reading: The caller is Trainer.train loop.
  # I will just use the value passed in `use_viscosity` if it is a float, else config.VISCOSITY.

  # Actually, `use_viscosity` is boolean in current code.
  # Let's change the logic:

  visc_val = config.VISCOSITY
  if isinstance(use_viscosity, float):
      visc_val = use_viscosity

  if (use_viscosity is True or isinstance(use_viscosity, float)) and visc_val > 0:
    u_xx_phys = torch.autograd.grad(
        u_x, x_pde, grad_outputs=torch.ones_like(u_x), create_graph=True
    )[0] * inv_L
    viscosity_term = (visc_val * u_xx_phys) / config.GRAVITY

  r_cont = h_t + q_x
  epsilon = 1e-6
  h_denom = torch.pow(h**2 + epsilon, 2.0 / 3.0)
  Sf = (n_val**2) * u * torch.abs(u) / h_denom
  Source = config.GRAVITY * h * (config.SLOPE - Sf + viscosity_term)
  F_x = (u**2 + config.GRAVITY * h) * h_x + (2 * h * u) * u_x
  q_t = h_t * u + h * u_t
  r_mom = q_t + F_x - Source

  loss_mass = torch.mean(r_cont**2)
  loss_mom = torch.mean(r_mom**2)
  loss_pde = loss_mass + loss_mom

  # 3. Volume Loss
  loss_vol = torch.tensor(0.0, device=x_pde.device)
  if sensor_locs_norm is not None and q_full_data is not None:
    t_vol_check = torch.tensor(np.random.rand(32, 1).astype(np.float32)).to(x_pde.device)
    loss_vol = get_volume_loss(
        model, sensor_locs_norm, t_vol_check, q_full_data
    )

  # 4. Anchor Loss
  x_anchor = torch.tensor([[0.0], [1.0]], device=x_pde.device)
  n_anchor = model.forward_param(x_anchor)
  loss_anchor = torch.mean((n_anchor - 0.03)**2)

  # 5. TV Loss（Huber TV）
  # 对大梯度（阶跃边缘）退化为 L1，对小梯度用 L2，ε 由调用方传入
  # 默认 ε=0.05，约为方形波阶跃幅度（~0.02）的 2.5 倍，背景噪声梯度远小于此
  dn_dx = torch.autograd.grad(
      n_val, x_pde, grad_outputs=torch.ones_like(n_val), create_graph=True
  )[0]
  _tv_eps = getattr(get_inverse_loss, '_huber_eps', 0.05)
  loss_tv = torch.mean(torch.sqrt(dn_dx ** 2 + _tv_eps ** 2) - _tv_eps)

  # 6. TV Loss (State)
  loss_tv_state = torch.mean(torch.abs(h_x)) + torch.mean(torch.abs(u_x))

  return loss_data, loss_ic, loss_bc, loss_pde, loss_anchor, loss_grad_time, loss_vol, loss_tv, loss_tv_state


def adaptive_resampling(model, n_candidates, top_k, device):
  # 候选点规模降至 20000，降低单次 RAR 开销（原 50000）
  x_cand = torch.tensor(np.random.rand(n_candidates, 1).astype(np.float32)).to(device)
  t_cand = torch.tensor(np.random.rand(n_candidates, 1).astype(np.float32)).to(device)
  x_cand.requires_grad = True
  t_cand.requires_grad = True

  h, u, q, n_val = model(x_cand, t_cand)
  inv_L = 1.0 / config.X_MAX
  inv_T = 1.0 / config.T_MAX

  grads_h = torch.autograd.grad(
      h, [x_cand, t_cand], grad_outputs=torch.ones_like(h), create_graph=True
  )
  h_x = grads_h[0] * inv_L
  h_t = grads_h[1] * inv_T
  q_x = torch.autograd.grad(
      q, x_cand, grad_outputs=torch.ones_like(q), create_graph=True
  )[0] * inv_L
  grads_u = torch.autograd.grad(
      u, [x_cand, t_cand], grad_outputs=torch.ones_like(u), create_graph=True
  )
  u_x = grads_u[0] * inv_L
  u_t = grads_u[1] * inv_T

  r_cont = h_t + q_x
  epsilon = 1e-6
  h_denom = torch.pow(h**2 + epsilon, 2.0 / 3.0)
  Sf = (n_val**2) * u * torch.abs(u) / h_denom
  Source = config.GRAVITY * h * (config.SLOPE - Sf)
  F_x = (u**2 + config.GRAVITY * h) * h_x + (2 * h * u) * u_x
  q_t = h_t * u + h * u_t
  r_mom = q_t + F_x - Source

  residuals = (r_cont**2 + r_mom**2).detach().flatten()
  vals, indices = torch.topk(residuals, top_k)
  print(f"RAR: Max Residual Found = {vals[0].item():.4f}")
  return x_cand[indices].detach(), t_cand[indices].detach()


def save_intermediate_plots(model, dirs, loss_history, epoch, step_config=None, preferred_metric=None, exp_config=None):


  evaluate_inverse(model, dirs, loss_history, step_config, preferred_metric, exp_config)


  files = ["inverse_loss_history_step_A.png", "inverse_loss_history_step_B.png", "inverse_results_annotated.png", "inverse_state_comparison.png"]
  for fname in files:
    src = os.path.join(dirs['figures'], fname)
    if os.path.exists(src):
      dst = os.path.join(
          dirs['figures'], fname.replace(".png", f"_epoch_{epoch}.png")
      )
      shutil.copy(src, dst)
      print(f"Saved intermediate plot: {dst}")


class Trainer:
  def __init__(self, exp_config):
    self.exp_config = exp_config
    self.seed = exp_config.get('seed', None)
    if self.seed is not None:
      np.random.seed(self.seed)
      torch.manual_seed(self.seed)
      if torch.cuda.is_available():
        torch.cuda.manual_seed_all(self.seed)
    self.name = exp_config['name']
    self.n_sensors = exp_config.get('n_sensors', 9)
    self.cross_training = exp_config.get('cross_training', True)
    self.use_vol_loss = exp_config.get('loss_vol', True)
    self.use_grad_loss = exp_config.get('loss_grad_time', True)
    self.adaptive_weights = exp_config.get('adaptive_weights', True)
    self.use_fourier = exp_config.get('fourier', True)
    self.state_input_mode = exp_config.get(
        'state_input_mode', 'fourier' if self.use_fourier else 'raw'
    )
    self.param_net_type = exp_config.get('param_net', 'RBF')
    self.use_viscosity = exp_config.get('viscosity', False)
    # If viscosity is a float in config, use it. Else use default from config.py if True.
    if isinstance(self.use_viscosity, float):
        self.viscosity_val = self.use_viscosity
    elif self.use_viscosity:
        self.viscosity_val = config.VISCOSITY
    else:
        self.viscosity_val = 0.0

    self.use_rar = exp_config.get('rar', True)
    self.use_ic = exp_config.get('ic', True)
    self.preferred_metric = exp_config.get('preferred_metric', None)

    if torch.cuda.is_available():
        self.device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        self.device = torch.device("mps")
    else:
        self.device = torch.device("cpu")
    self.dirs = setup_output_dir(self.name)
    self._write_mechanism_metadata()

    self._prepare_data()
    self._init_model()
    self._init_training_params()
    self.activation_trace_rows = []

  def _prepare_data(self):
    layout = self.exp_config.get('layout', 'uniform')
    print(f"   Data Source: {self.n_sensors} Internal Sensors (Layout: {layout})")
    # 1. Standard Sensors
    self.x_obs, self.t_obs, self.h_obs, self.u_obs = get_internal_sensors(
        self.n_sensors,
        layout=layout,
        source_file=self.exp_config.get('data_path', 'pyclaw_solution.npy'),
    )
    self.x_obs, self.t_obs = self.x_obs.to(self.device), self.t_obs.to(
        self.device
    )
    self.h_obs, self.u_obs = self.h_obs.to(self.device), self.u_obs.to(
        self.device
    )

    # 噪声注入：绝对单位键 noise_sigma_h/noise_sigma_u（新，见 obs_noise.py）；
    # 旧相对键 noise_level 原样保留，两者互斥、新键优先
    sigma_h_cfg = float(self.exp_config.get('noise_sigma_h', 0.0) or 0.0)
    sigma_u_cfg = float(self.exp_config.get('noise_sigma_u', 0.0) or 0.0)
    noise_level = self.exp_config.get('noise_level', 0.0)
    if sigma_h_cfg > 0.0 or sigma_u_cfg > 0.0:
      self.h_obs, self.u_obs, _ = apply_pinnoise(
          self.h_obs, self.u_obs, self.n_sensors, self.exp_config, self.device
      )
      self._noise_applied = True
    elif noise_level > 0.0:
      # 暂时保存随机状态，确保只在加噪声时固定种子（否则会污染后续 B 矩阵的随机初始化）
      rng_state = torch.get_rng_state()
      torch.manual_seed(42)  # 可复现噪声
      h_std = self.h_obs.std()
      u_std = self.u_obs.std()
      self.h_obs = self.h_obs + noise_level * h_std * torch.tensor(np.random.randn(*self.h_obs.shape).astype(np.float32)).to(self.device)
      self.u_obs = self.u_obs + noise_level * u_std * torch.tensor(np.random.randn(*self.u_obs.shape).astype(np.float32)).to(self.device)
      torch.set_rng_state(rng_state)
      print(f"   Noise injected: level={noise_level:.1%}, h_std={h_std:.4f}, u_std={u_std:.4f}")

      # 方案2：观测信号预滤波（时间维度高斯平滑）
      denoise = self.exp_config.get('denoise', True)
      if denoise:
        from scipy.ndimage import gaussian_filter1d
        sigma_filter = max(2, int(noise_level * 50))  # 噪声越大，滤波窗口越宽
        # h_obs/u_obs shape: (n_sensors * n_time, 1)
        n_sensors = self.n_sensors
        n_time = len(self.h_obs) // n_sensors
        h_np = self.h_obs.cpu().numpy().reshape(n_sensors, n_time)
        u_np = self.u_obs.cpu().numpy().reshape(n_sensors, n_time)
        for s in range(n_sensors):
          h_np[s] = gaussian_filter1d(h_np[s], sigma=sigma_filter)
          u_np[s] = gaussian_filter1d(u_np[s], sigma=sigma_filter)
        self.h_obs = torch.tensor(h_np.reshape(-1, 1), dtype=torch.float32).to(self.device)
        self.u_obs = torch.tensor(u_np.reshape(-1, 1), dtype=torch.float32).to(self.device)
        print(f"   Pre-filtering applied: sigma={sigma_filter} (denoise=True)")

    # 2. Time Deriv（可选 grad_time_smooth_window：Savitzky-Golay 预平滑后再差分，
    # 用于噪声档下抑制差分噪声放大；默认 0 = 不平滑，行为与历史一致）
    if self.use_grad_loss:
      h_for_grad = self.h_obs
      sg_window = int(self.exp_config.get('grad_time_smooth_window', 0) or 0)
      if sg_window >= 5 and sg_window % 2 == 1:
        from scipy.signal import savgol_filter
        n_sg = len(h_for_grad) // self.n_sensors
        arr = h_for_grad.detach().cpu().numpy().reshape(self.n_sensors, n_sg)
        for s in range(arr.shape[0]):
          arr[s] = savgol_filter(arr[s], sg_window, 2)
        h_for_grad = torch.tensor(arr.reshape(-1, 1), dtype=torch.float32).to(self.device)
        print(f"   grad_time target pre-smoothed: Savitzky-Golay window={sg_window}")
      self.h_t_obs_phys = compute_time_derivative_obs(
          h_for_grad, self.t_obs, dt_phys=10.0
      ).to(self.device)
    else:
      self.h_t_obs_phys = None

    # 3. Volume
    self.locs_norm, self.q_full = None, None
    if self.use_vol_loss:
      self.locs_norm, self.q_full, _, _ = get_full_sensor_data(self.n_sensors)
      if self.locs_norm is not None:
        self.locs_norm = self.locs_norm.to(self.device)
        self.q_full = self.q_full.to(self.device)
        # 噪声协议一致性：内部站的 q 改用加噪后的 h*u（与观测同源）；
        # 边界两列为给定边界条件，不属于观测，保持干净
        if getattr(self, '_noise_applied', False):
          n_t = self.h_obs.numel() // self.n_sensors
          h_np = self.h_obs.detach().cpu().numpy().reshape(self.n_sensors, n_t)
          u_np = self.u_obs.detach().cpu().numpy().reshape(self.n_sensors, n_t)
          q_noisy = torch.tensor(
              h_np * u_np, dtype=torch.float32
          ).unsqueeze(-1).to(self.device)
          self.q_full[1:-1, :, :] = q_noisy
          print("   Volume-loss internal-station q switched to noisy h*u")

    # 4. IC/BC
    if self.use_ic:
      self.x_ic, self.t_ic, self.h_ic, self.u_ic = get_ic_points(config.N_IC)
      self.x_ic, self.t_ic = self.x_ic.to(self.device), self.t_ic.to(
          self.device
      )
      self.h_ic, self.u_ic = self.h_ic.to(self.device), self.u_ic.to(
          self.device
      )
    else:
      self.x_ic, self.t_ic, self.h_ic, self.u_ic = None, None, None, None

    self.x_bc, self.t_bc, self.h_bc, self.u_bc, self.mask_h_bc, self.mask_u_bc = get_bc_points(
        config.N_BC
    )
    self.x_bc, self.t_bc = self.x_bc.to(self.device), self.t_bc.to(self.device)
    self.h_bc, self.u_bc = self.h_bc.to(self.device), self.u_bc.to(self.device)
    self.mask_h_bc, self.mask_u_bc = self.mask_h_bc.to(
        self.device
    ), self.mask_u_bc.to(self.device)

    # 5. Collocation
    n_collocation = self.exp_config.get('n_collocation', 20000)
    self.x_pde, self.t_pde = sample_collocation_points(n_collocation, mode='sobol')
    self.x_pde, self.t_pde = self.x_pde.to(self.device), self.t_pde.to(
        self.device
    )
    self.x_pde.requires_grad = True
    self.t_pde.requires_grad = True

    # 6. Validation Grid
    x_val_np = np.linspace(0, config.X_MAX, 200)
    n_true_val_np = np.full_like(x_val_np, config.MANNING_BASE)

    # FIX: Use experiment-specific bumps for validation metrics if available
    bumps_to_use = self.exp_config.get('physics_bumps', config.MANNING_BUMPS)

    for amp, mu, sigma in bumps_to_use:
      n_true_val_np += amp * np.exp(-((x_val_np - mu)**2) / (2 * sigma**2))

    self.x_val_np = x_val_np
    self.x_val_tensor = torch.tensor(
        x_val_np / config.X_MAX, dtype=torch.float32
    ).unsqueeze(1).to(self.device)
    self.n_true_val_np = n_true_val_np

  def _init_model(self):
    f_scale = self.exp_config.get('fourier_scale', None)
    n_rbf = self.exp_config.get('n_rbf_centers', 200)
    fourier_matrix = self.exp_config.get('fourier_matrix', None)
    if fourier_matrix is not None:
      fourier_matrix = np.asarray(fourier_matrix, dtype=np.float32)
    self.model = InversePINN(
        enable_fourier=self.use_fourier,
        state_input_mode=self.state_input_mode,
        param_net_type=self.param_net_type,
        fourier_scale=f_scale,
        n_rbf_centers=n_rbf,
        fourier_matrix=fourier_matrix,
        fourier_seed=self.exp_config.get('fourier_seed', self.seed),
        param_net_width=self.exp_config.get('param_net_width', 19),
        state_layers=self.exp_config.get('state_layers', 4),
        state_width=self.exp_config.get('state_width', 64)
    ).to(self.device)
    expected_hash = self.exp_config.get('fourier_matrix_hash')
    if expected_hash and getattr(self.model, 'state_embedding', None) is not None:
      actual_hash = hashlib.sha256(
          self.model.state_embedding.B.detach().cpu().numpy().astype(np.float32).tobytes()
      ).hexdigest()
      if actual_hash != expected_hash:
        raise RuntimeError(
            f'Fourier matrix hash mismatch: expected {expected_hash}, got {actual_hash}'
        )
    with torch.no_grad():
      if hasattr(self.model.param_net, 'weights'):
        self.model.param_net.weights.fill_(0.0)

  def _write_mechanism_metadata(self):
    matrix = self.exp_config.get('fourier_matrix')
    matrix_hash = None
    if matrix is not None:
      matrix = np.asarray(matrix, dtype=np.float32)
      matrix_hash = hashlib.sha256(matrix.tobytes()).hexdigest()
      np.save(os.path.join(self.dirs['root'], 'fourier_matrix.npy'), matrix)
    self.exp_config['fourier_matrix_hash'] = matrix_hash
    environment = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'device': str(self.device),
    }
    try:
      environment['git_commit'] = subprocess.check_output(
          ['git', 'rev-parse', 'HEAD'], text=True
      ).strip()
    except Exception:
      environment['git_commit'] = None
    with open(os.path.join(self.dirs['root'], 'environment.json'), 'w') as handle:
      json.dump(environment, handle, indent=2, default=str)
    with open(os.path.join(self.dirs['root'], 'git_commit.txt'), 'w') as handle:
      handle.write(f"{environment['git_commit'] or 'unknown'}\n")
    hash_manifest = {
        'fourier_matrix_sha256': matrix_hash,
        'matrix_dtype': 'float32' if matrix is not None else None,
        'matrix_shape': list(matrix.shape) if matrix is not None else None,
    }
    with open(os.path.join(self.dirs['root'], 'hash_manifest.json'), 'w') as handle:
      json.dump(hash_manifest, handle, indent=2)
    with open(os.path.join(self.dirs['root'], 'config.json'), 'w') as handle:
      json.dump(self.exp_config, handle, indent=2, default=str)

  def _record_mechanism_snapshot(self):
    targets = set(self.exp_config.get('checkpoint_epochs', [8000, 16000, 24000]))
    if self.global_epoch not in targets:
      return
    row = {'epoch': int(self.global_epoch)}
    if getattr(self.model, 'state_embedding', None) is not None:
      B = self.model.state_embedding.B.detach().cpu().numpy()
      width = B.shape[1]
      W = self.model.state_net[0].weight.detach().cpu().numpy()
      energy = np.linalg.norm(W, axis=0)
      pair_energy = np.sqrt(energy[:width] ** 2 + energy[width:] ** 2)
      scale = np.linalg.norm(B, axis=0)
      total = max(float(pair_energy.sum()), 1e-12)
      row.update({
          'ffe_long_fraction': float(pair_energy[scale < 0.15].sum() / total),
          'ffe_medium_fraction': float(pair_energy[(scale >= 0.15) & (scale < 0.5)].sum() / total),
          'ffe_short_fraction': float(pair_energy[scale >= 0.5].sum() / total),
      })
    else:
      row.update({'ffe_long_fraction': np.nan, 'ffe_medium_fraction': np.nan, 'ffe_short_fraction': np.nan})
    net = self.model.param_net
    if hasattr(net, 'log_sigma') and hasattr(net, 'weights'):
      sigma = torch.exp(net.log_sigma).detach().cpu().numpy().ravel() * config.X_MAX
      weights = net.weights.detach().cpu().numpy().ravel()
      row.update({
          'rbf_sigma_median': float(np.median(sigma)),
          'rbf_sigma_p10': float(np.quantile(sigma, 0.10)),
          'rbf_sigma_p90': float(np.quantile(sigma, 0.90)),
          'rbf_positive_mass': float(np.maximum(weights, 0.0).sum()),
          'rbf_negative_mass': float(-np.minimum(weights, 0.0).sum()),
          'rbf_active_centers': int(np.count_nonzero(np.abs(weights) > 1e-5)),
      })
    else:
      row.update({key: np.nan for key in (
          'rbf_sigma_median', 'rbf_sigma_p10', 'rbf_sigma_p90',
          'rbf_positive_mass', 'rbf_negative_mass', 'rbf_active_centers')})
    self.activation_trace_rows.append(row)
    if self.activation_trace_rows:
      import csv
      path = os.path.join(self.dirs['root'], 'activation_trace.csv')
      with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=self.activation_trace_rows[0].keys())
        writer.writeheader()
        writer.writerows(self.activation_trace_rows)
    torch.save({
        'model_state_dict': self.model.state_dict(),
        'epoch': self.global_epoch,
        'config': self.exp_config,
    }, os.path.join(self.dirs['checkpoints'], f'model_epoch_{self.global_epoch}.pth'))

  def _init_training_params(self):
    self.W_DATA = 20.0
    self.W_IC = 500.0 if self.use_ic else 0.0
    self.W_BC = 100.0
    self.W_ANCHOR = 10.0
    self.W_PDE_START = 1.0
    self.W_PDE_END = 1000.0

    # Allow w_grad override
    if 'w_grad' in self.exp_config:
        self.W_GRAD = self.exp_config['w_grad']
    else:
        self.W_GRAD = 10.0 if self.use_grad_loss else 0.0

    self.W_VOL = 10.0 if self.use_vol_loss else 0.0
    # 方案1：TV 权重随噪声水平自适应增大
    noise_level = self.exp_config.get('noise_level', 0.0)
    if noise_level > 0.0 and self.exp_config.get('denoise', True):
      self.W_TV = 0.1 * (1.0 + noise_level * 100)  # 例：1%噪声→W_TV=0.2, 10%→W_TV=1.1
      print(f"   Adaptive TV weight: W_TV={self.W_TV:.2f} (noise_level={noise_level:.1%})")
    else:
      self.W_TV = 0.1
    self.W_TV_STATE = 0.0
    # Step A 里对状态网络使用更低的 TV 权重（默认 0），避免压制方形波响应
    # Step B 里仍用完整 W_TV
    self.W_TV_STEP_A = self.exp_config.get('w_tv_stepA', 0.0)

    # Huber TV 的 ε：控制 L1/L2 切换阈值
    # 建议取值：方形波 ~0.05，高斯波保持默认 0.05 也适用
    _huber_eps = self.exp_config.get('huber_tv_eps', 0.05)
    get_inverse_loss._huber_eps = _huber_eps
    print(f"   Huber TV eps={_huber_eps}, W_TV_STEP_A={self.W_TV_STEP_A}")

    self.loss_history = []
    self.global_epoch = 0

    # 方案3：异方差不确定性建模
    self.heteroscedastic = self.exp_config.get('heteroscedastic', False)
    if self.heteroscedastic:
      # 可学习的 log(σ) 参数，初始化为 log(0.01) ≈ -4.6
      self.log_sigma_h = torch.nn.Parameter(torch.tensor(-4.6, device=self.device))
      self.log_sigma_u = torch.nn.Parameter(torch.tensor(-4.6, device=self.device))
      print(f"   Heteroscedastic uncertainty enabled: learnable log_sigma_h, log_sigma_u")

    # Training Config
    self.DRY_RUN = os.environ.get('DRY_RUN', 'False').lower() == 'true'

    default_cycles = 5 if not self.DRY_RUN else 2
    default_epochs_A = 5000 if not self.DRY_RUN else 50
    default_epochs_B = 1000 if not self.DRY_RUN else 50

    self.cycles = self.exp_config.get('cycles', default_cycles)
    self.epochs_per_step_A = self.exp_config.get('epochs_per_step_A', default_epochs_A)
    self.epochs_per_step_B = self.exp_config.get('epochs_per_step_B', default_epochs_B)

    if not self.cross_training:
      self.cycles = 1
      # Joint training scaling
      base_total = (default_cycles * (default_epochs_A + default_epochs_B))
      self.epochs_per_step_A = self.exp_config.get('epochs_per_step_A', base_total)
      self.epochs_per_step_B = 0

    self.step_config = {
        'epochs_per_step_A': self.epochs_per_step_A,
        'epochs_per_step_B': self.epochs_per_step_B
    }

    state_params = list(self.model.state_net.parameters())
    joint_params = list(self.model.parameters())
    if self.heteroscedastic:
      state_params += [self.log_sigma_h, self.log_sigma_u]
      joint_params += [self.log_sigma_h, self.log_sigma_u]

    self.optimizer_state = optim.Adam(state_params, lr=1e-3)
    self.scheduler_state = optim.lr_scheduler.StepLR(self.optimizer_state, step_size=5000, gamma=0.9)

    self.optimizer_param = optim.Adam(
        self.model.param_net.parameters(), lr=1e-3
    )
    # CosineAnnealing：每个 Step B 内完成一个余弦周期，每次 cycle 重置
    # 相比 StepLR（step_size=2000），避免了 Step B 只有 1000 轮时调度器从未触发的问题
    self.scheduler_param = optim.lr_scheduler.CosineAnnealingLR(
        self.optimizer_param,
        T_max=max(1, self.epochs_per_step_B),
        eta_min=1e-5
    )

    self.optimizer_joint = optim.Adam(joint_params, lr=1e-3)
    self.scheduler_joint = optim.lr_scheduler.StepLR(self.optimizer_joint, step_size=5000, gamma=0.9)

  def train(self):
    print(f"\n==================================================")
    print(f"   Starting Training: {self.name}")
    display_config = dict(self.exp_config)
    if display_config.get('fourier_matrix') is not None:
      display_config['fourier_matrix'] = '<saved fourier_matrix.npy>'
    print(f"   Config: {display_config}")
    print(f"==================================================\n")

    total_epochs_estimated = self.cycles * (
        self.epochs_per_step_A + self.epochs_per_step_B
    )

    for cycle in range(self.cycles):
      print(f"\n=== Cycle {cycle+1}/{self.cycles} ===")

      # --- Step A ---
      if self.cross_training:
        print(">> Step A: Training State Network (Param Frozen)")
        for p in self.model.param_net.parameters():
          p.requires_grad = False
        for p in self.model.state_net.parameters():
          p.requires_grad = True
        optimizer = self.optimizer_state
        scheduler = self.scheduler_state
      else:
        print(">> Joint Training")
        for p in self.model.parameters():
          p.requires_grad = True
        optimizer = self.optimizer_joint
        scheduler = self.scheduler_joint

      for ep in range(self.epochs_per_step_A):
        optimizer.zero_grad()

        # RAR：触发频率从每 1000 步提升至每 500 步
        # 候选点降至 20000，top_k 降至 500，保持池子上限在 22000
        if self.use_rar and ep > 0 and ep % 500 == 0:
          x_rar, t_rar = adaptive_resampling(
              self.model, 20000, 500, self.device
          )
          self.x_pde = torch.cat([self.x_pde.detach(), x_rar], dim=0)
          self.t_pde = torch.cat([self.t_pde.detach(), t_rar], dim=0)
          if len(self.x_pde) > 22000:
            self.x_pde = self.x_pde[-22000:]
            self.t_pde = self.t_pde[-22000:]
          self.x_pde.requires_grad = True
          self.t_pde.requires_grad = True

        current_w_pde = self.W_PDE_START + (
            self.W_PDE_END - self.W_PDE_START
        ) * (self.global_epoch / total_epochs_estimated)

        ld, lic, lbc, lp, lanc, lgrad, lvol, ltv, ltv_state = get_inverse_loss(
            self.model, self.x_obs, self.t_obs, self.h_obs, self.u_obs,
            self.h_t_obs_phys, self.x_pde, self.t_pde, self.x_ic, self.t_ic,
            self.h_ic, self.u_ic, self.x_bc, self.t_bc, self.h_bc, self.u_bc,
            self.mask_h_bc, self.mask_u_bc, self.locs_norm, self.q_full,
            self.viscosity_val, self.use_ic
        )

        # 方案3：异方差不确定性加权
        if self.heteroscedastic:
          # clamp 防止 sigma 发散
          log_s_h = torch.clamp(self.log_sigma_h, -6.0, 2.0)
          log_s_u = torch.clamp(self.log_sigma_u, -6.0, 2.0)
          sigma_h = torch.exp(log_s_h)
          sigma_u = torch.exp(log_s_u)
          # 直接在计算图中获取 h/u 分量
          h_pred_d, u_pred_d, _ = self.model.forward_state(self.x_obs, self.t_obs)
          ld_h = torch.mean((h_pred_d - self.h_obs)**2)
          ld_u = torch.mean((u_pred_d - self.u_obs)**2)
          # L = 1/(2σ²)*MSE + log(σ)  (Kendall & Gal 2017)
          ld = ld_h / (2.0 * sigma_h**2) + log_s_h \
             + ld_u / (2.0 * sigma_u**2) + log_s_u

        if self.adaptive_weights:
          # Hybrid Strategy:
          # Only adapt between Data, BC, and PDE.
          # Keep IC, Grad, Vol, Anchor, TV as fixed constraints.

          # 1. Fixed Terms
          # Step A 里 TV 用 W_TV_STEP_A（默认 0），不惩罚方形波的水力响应梯度
          loss_fixed = (
              self.W_IC * lic + self.W_GRAD * lgrad + self.W_VOL * lvol +
              self.W_ANCHOR * lanc + self.W_TV_STEP_A * ltv + self.W_TV_STATE * ltv_state
          )

          # 2. Adaptive Terms
          losses_adapt = [ld, lbc, lp]
          # Normalize base weights for the adaptive set
          W_D, W_B, W_P = self.W_DATA, self.W_BC, current_w_pde
          sum_w = W_D + W_B + W_P
          if sum_w > 1e-9:
            base_weights_adapt = [W_D / sum_w, W_B / sum_w, W_P / sum_w]
          else:
            base_weights_adapt = [0.33, 0.33, 0.33]

          target_params = list(
              self.model.state_net.parameters()
          ) if self.cross_training else list(self.model.parameters())
          norms = []
          for l_item in losses_adapt:
            if l_item.requires_grad:
              norms.append(compute_grad_norm(l_item, target_params))
            else:
              norms.append(0.0)

          norms_t = torch.tensor(norms, device=self.device, dtype=torch.float32)
          mean_norm = torch.mean(norms_t)
          # Use a larger epsilon to prevent explosion if one norm is tiny
          raw_weights = mean_norm / (
              norms_t + 1e-2
          ) if mean_norm > 0 else torch.ones_like(norms_t)

          # Renormalize to sum to 1.0 (or target sum of base weights)
          scale = 1.0 / torch.sum(raw_weights
                                 ) if torch.sum(raw_weights) > 1e-9 else 1.0
          adapted_weights = raw_weights * scale

          loss_adapt_sum = (
              adapted_weights[0] * ld + adapted_weights[1] * lbc +
              adapted_weights[2] * lp
          )

          loss = loss_adapt_sum + loss_fixed

          # Scale up for backward to avoid float32 underflow
          loss_scaled = loss * 1000.0
        else:
          loss = self.W_DATA * ld + self.W_IC * lic + self.W_BC * lbc + current_w_pde * lp + self.W_GRAD * lgrad + self.W_VOL * lvol + self.W_ANCHOR * lanc + self.W_TV_STEP_A * ltv + self.W_TV_STATE * ltv_state
          loss_scaled = loss

        loss_scaled.backward()
        optimizer.step()
        scheduler.step()

        loss_record = {
            'step': 'Step A' if self.cross_training else 'Joint',
            'epoch': self.global_epoch,
            'total': loss.item(),
            'data': ld.item(), 'ic': lic.item(), 'bc': lbc.item(), 'pde': lp.item(),
            'grad': lgrad.item(), 'vol': lvol.item(), 'anchor': 0.0, 'tv': ltv.item(),
            'tv_state': ltv_state.item(),
            'n_wass': float('nan'), 'n_mae': float('nan'), 'n_rmse': float('nan'), 'n_nse': float('nan'),
            'w_data': float(self.W_DATA), 'w_ic': float(self.W_IC), 'w_bc': float(self.W_BC),
            'w_pde': float(current_w_pde), 'w_grad': float(self.W_GRAD), 'w_vol': float(self.W_VOL),
            'w_anchor': 0.0, 'w_tv': float(self.W_TV)
        }
        self.loss_history.append(loss_record)
        self.global_epoch += 1
        self._record_mechanism_snapshot()

        if ep % 1000 == 0:
          print(
              f"  [Ep {ep}]: Loss={loss.item():.2e} (Data={ld:.2e}, PDE={lp:.2e}, Vol={lvol:.2e}, Grad={lgrad:.2e}, TV={ltv:.2e})"
          )

      # --- Step B ---
      if self.cross_training and self.epochs_per_step_B > 0:
        print(">> Step B: Training Parameter Network (State Frozen)")
        for p in self.model.state_net.parameters():
          p.requires_grad = False
        for p in self.model.param_net.parameters():
          p.requires_grad = True
        optimizer = self.optimizer_param

        # 每个 cycle 重置 CosineAnnealing，使每次 Step B 都从 lr=1e-3 余弦衰减到 eta_min
        self.scheduler_param = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_param,
            T_max=max(1, self.epochs_per_step_B),
            eta_min=1e-5
        )
        scheduler = self.scheduler_param

        # Warmup：cycle>0 时用小学习率稳定参数网络，避免接手震荡中的状态网络后 loss 剧跳
        if cycle > 0:
          print("   [Warmup] 50 steps at lr=1e-5 to stabilize param_net...")
          for pg in self.optimizer_param.param_groups:
            pg['lr'] = 1e-5
          for _ in range(50):
            self.optimizer_param.zero_grad()
            _, _, _, lp_w, lanc_w, _, _, ltv_w, _ = get_inverse_loss(
                self.model, self.x_obs, self.t_obs, self.h_obs, self.u_obs,
                self.h_t_obs_phys, self.x_pde, self.t_pde, self.x_ic, self.t_ic,
                self.h_ic, self.u_ic, self.x_bc, self.t_bc, self.h_bc, self.u_bc,
                self.mask_h_bc, self.mask_u_bc, self.locs_norm, self.q_full,
                self.viscosity_val, self.use_ic
            )
            loss_warm = lp_w + self.W_ANCHOR * lanc_w
            loss_warm.backward()
            self.optimizer_param.step()
          # 恢复正常起始学习率，让 CosineAnnealing 从此处开始衰减
          for pg in self.optimizer_param.param_groups:
            pg['lr'] = 1e-3

        for ep in range(self.epochs_per_step_B):
          optimizer.zero_grad()
          current_w_pde = self.W_PDE_START + (
              self.W_PDE_END - self.W_PDE_START
          ) * (self.global_epoch / total_epochs_estimated)

          ld, lic, lbc, lp, lanc, lgrad, lvol, ltv, ltv_state = get_inverse_loss(
              self.model, self.x_obs, self.t_obs, self.h_obs, self.u_obs,
              self.h_t_obs_phys, self.x_pde, self.t_pde, self.x_ic, self.t_ic,
              self.h_ic, self.u_ic, self.x_bc, self.t_bc, self.h_bc, self.u_bc,
              self.mask_h_bc, self.mask_u_bc, self.locs_norm, self.q_full,
              self.viscosity_val, self.use_ic
          )

          loss = current_w_pde * lp + self.W_ANCHOR * lanc + self.W_TV * ltv
          loss.backward()
          optimizer.step()
          scheduler.step()

          # Metrics & Snapshot
          metrics = {
              'n_wass': float('nan'),
              'n_mae': float('nan'),
              'n_rmse': float('nan'),
              'n_nse': float('nan')
          }

          if ep % 50 == 0:
            with torch.no_grad():
              n_pred_val = self.model.forward_param(self.x_val_tensor).cpu(
              ).numpy().flatten()
              # Save latest prediction for immediate inspection
              np.save(
                  os.path.join(self.dirs['data'], "n_pred_latest.npy"),
                  n_pred_val
              )

              n_true = self.n_true_val_np

              # 1. Wasserstein (Distribution distance weighted by n)
              n_pred_w = np.maximum(n_pred_val, 1e-6)
              metrics['n_wass'] = wasserstein_distance(
                  self.x_val_np,
                  self.x_val_np,
                  u_weights=n_pred_w,
                  v_weights=n_true
              )

              # 2. MAE
              metrics['n_mae'] = np.mean(np.abs(n_pred_val - n_true))

              # 3. RMSE
              metrics['n_rmse'] = np.sqrt(np.mean((n_pred_val - n_true)**2))

              # 4. NSE
              denom = np.sum((n_true - np.mean(n_true))**2)
              if denom > 1e-9:
                metrics['n_nse'] = 1.0 - (
                    np.sum((n_true - n_pred_val)**2) / denom
                )
              else:
                metrics['n_nse'] = -1.0

          loss_record = {
              'step': 'Step B',
              'epoch': self.global_epoch,
              'total': loss.item(),
              'data': 0.0,
              'ic': 0.0,
              'bc': 0.0,
              'pde': lp.item(),
              'grad': 0.0,
              'vol': 0.0,
              'anchor': lanc.item(),
              'tv': ltv.item(),
              'tv_state': ltv_state.item(),
              'n_wass': metrics['n_wass'],
              'n_mae': metrics['n_mae'],
              'n_rmse': metrics['n_rmse'],
              'n_nse': metrics['n_nse'],
              'w_data': 0.0,
              'w_ic': 0.0,
              'w_bc': 0.0,
              'w_pde': float(current_w_pde),
              'w_grad': 0.0,
              'w_vol': 0.0,
              'w_anchor': float(self.W_ANCHOR),
              'w_tv': float(self.W_TV)
          }
          self.loss_history.append(loss_record)
          self.global_epoch += 1
          self._record_mechanism_snapshot()

          if ep % 500 == 0:
            print(
                f"  [Param] Ep {ep}: Loss={loss.item():.2e} (PDE={lp:.2e}, Anchor={lanc:.2e}, TV={ltv:.2e}) | RMSE={metrics['n_rmse']:.2e} | Wass={metrics['n_wass']:.2e}"
            )

      # Save at end of each cycle
      save_intermediate_plots(
          self.model, self.dirs, self.loss_history, self.global_epoch,
          self.step_config, self.preferred_metric, self.exp_config
      )

      x_norm_snap = torch.tensor(
          np.linspace(0, 10000, 500) / config.X_MAX, dtype=torch.float32
      ).unsqueeze(1).to(self.device)

      # Save snapshots for t=0, 3600, 7200
      state_snap = {}
      for t_val in [0.0, 3600.0, 7200.0]:
          t_norm_snap = torch.full_like(x_norm_snap, t_val / config.T_MAX)
          with torch.no_grad():
              h_p, u_p, _ = self.model.forward_state(x_norm_snap, t_norm_snap)
          state_snap[f'h_t{int(t_val)}'] = h_p.cpu().numpy().flatten()
          state_snap[f'u_t{int(t_val)}'] = u_p.cpu().numpy().flatten()

      with torch.no_grad():
        n_pred_snap = self.model.forward_param(x_norm_snap).cpu().numpy().flatten()

      np.save(
          os.path.join(self.dirs['data'], f"n_pred_epoch_{self.global_epoch}.npy"),
          n_pred_snap
      )
      np.save(
          os.path.join(self.dirs['data'], f"state_pred_epoch_{self.global_epoch}.npy"),
          state_snap
      )

      # Save Model Checkpoint
      torch.save(
        {
            'model_state_dict': self.model.state_dict(),
            'epoch': self.global_epoch,
            'config': self.exp_config
        },
        os.path.join(self.dirs['checkpoints'], f"model_epoch_{self.global_epoch}.pth")
      )

    # Final Save
    torch.save(
        {
            'model_state_dict': self.model.state_dict(),
            'loss_history': self.loss_history,
            'config': self.exp_config
        }, os.path.join(self.dirs['checkpoints'], "model_final.pth")
    )

    x_np = np.linspace(0, 10000, 500)
    x_norm = torch.tensor(
        x_np / config.X_MAX, dtype=torch.float32
    ).unsqueeze(1).to(self.device)
    with torch.no_grad():
      n_pred = self.model.forward_param(x_norm).cpu().numpy().flatten()
    np.save(os.path.join(self.dirs['data'], "n_pred.npy"), n_pred)
    evaluate_inverse(
        self.model, self.dirs, self.loss_history, self.step_config,
        self.preferred_metric, self.exp_config
    )
    print(f"Completed: {self.name}\n")
