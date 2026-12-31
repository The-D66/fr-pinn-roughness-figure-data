import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import shutil
import config
import time
import wrr_archive as archive
from contextlib import redirect_stdout, redirect_stderr
from scipy.stats import wasserstein_distance
from models import InversePINN
from dataset import (
    build_boundary_station_bc,sample_collocation_points, get_internal_sensors,
                     get_ic_points, get_bc_points, build_station_extrap_bc)
from q_estimator import estimate_q_in, obs_times_from_t_obs, make_solver_qin_func
from obs_noise import apply_pinnoise, perturb_ic_bc, noisy_boundary_q
from utils.logger import setup_output_dir, save_plot_data
from evaluate_inverse import evaluate_inverse

# --- Helper Functions ---


def run_background_spinup(q_in_func, num_cells=2000, output_dir=None):
  """统一信息协议 bg-OI IC 的背景场：已知 n_b=0.03 + 估计入流 Q_est 的 spin-up。

  与 DA 的 warm-up 类似——不含任何真值状态信息。粗网格（默认 2000 cells）
  足够平滑背水曲线。返回 obs t=0（solver t=3600，即输出第 0 帧）的场。
  """
  import tempfile
  import pyclaw_solver
  outdir = output_dir or tempfile.mkdtemp(prefix='bg_oi_')
  const_n = lambda x: np.full_like(np.asarray(x, dtype=float), config.MANNING_BASE)
  try:
    with open(os.devnull, 'w') as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
      sol = pyclaw_solver.run_simulation(
          manning_profile=const_n,
          q_in_func=q_in_func,
          output_dir=outdir,
          solution_path=None,   # 不落盘：绝不能覆盖 cwd 的真值 pyclaw_solution.npy
          ic_path=None,
          main_num_output_times=3,  # 只要 t=3600 帧（frame 0 of obs window）
          num_cells=num_cells,
      )
  finally:
    shutil.rmtree(outdir, ignore_errors=True)
  return {'x': np.asarray(sol['x']), 'h0': np.asarray(sol['h'][0]),
          'u0': np.asarray(sol['u'][0])}


def oi_correction(x_targets, station_x, r_s, length_m=500.0):
  """Gaussian-kernel OI：corr(x) = Σ_s K(x,x_s) r_s / Σ_s K(x,x_s)，K=exp(-d²/2L²)。"""
  d = np.abs(np.asarray(x_targets)[:, None] - np.asarray(station_x)[None, :])
  K = np.exp(-0.5 * (d / length_m) ** 2)
  return (K @ np.asarray(r_s)) / np.maximum(K.sum(axis=1), 1e-12)


def get_full_sensor_data(n_internal_sensors, source_file='pyclaw_solution.npy'):
  if not os.path.exists(source_file):
    return None, None, None, None

  data = np.load(source_file, allow_pickle=True).item()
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


def compute_time_derivative_obs(h_obs, t_obs_norm, dt_phys=10.0, nt_expected=None):
  # nt_expected：时间划分（2c LOO）后传入实际训练时间点数；None=历史默认 721
  Nt = int(nt_expected) if nt_expected is not None else 721
  total = h_obs.shape[0]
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

  # 时间划分（2c LOO）后 q_data_full 可能只有前 n_tr 列：索引与采样范围随之收缩
  n_t_avail = int(q_data_full.shape[1])
  idx_max = n_t_avail - 1

  t_phys = batch_t_norm * config.T_MAX
  idx_float = t_phys / 10.0
  idx_floor = idx_float.floor().long().clamp(0, idx_max)
  idx_ceil = (idx_floor + 1).clamp(0, idx_max)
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
    use_ic=True,
    steady_mode=False,
    **kwargs
):

  # 1. Data Loss
  loss_data = torch.tensor(0.0, device=x_pde.device)
  loss_grad_time = torch.tensor(0.0, device=x_pde.device)

  if x_obs.numel() > 0:
    h_pred, u_pred, _ = model.forward_state(x_obs, t_obs)
    # v3.4 似然白化：按观测噪声 σ 白化，消除 u 相对 h 的
    # ~11 倍过权（σ_u/σ_h=3.3 的倒数平方关系），与 DA 的 R 白化对齐。
    # 自适应权重按梯度范数平衡各损失项总量，白化只改变 data 项内部 h/u 配比。
    _sig_h = getattr(model, 'noise_sigma_h', 0.0) or 0.0
    _sig_u = getattr(model, 'noise_sigma_u', 0.0) or 0.0
    if getattr(model, 'whiten_data', False):
      # 逐项白化：各自 σ>0 才除；单项 σ=0 保持该项原样（h-only/u-only 兼容）
      loss_data_h = (torch.mean((h_pred - h_obs)**2) / (_sig_h ** 2)
                     if _sig_h > 0 else torch.mean((h_pred - h_obs)**2))
      loss_data_u = (torch.mean((u_pred - u_obs)**2) / (_sig_u ** 2)
                     if _sig_u > 0 else torch.mean((u_pred - u_obs)**2))
    else:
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

  if steady_mode:
      h_t = h_t * 0.0
      u_t = u_t * 0.0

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

  # 4. Volume Loss
  loss_vol = torch.tensor(0.0, device=x_pde.device)
  if sensor_locs_norm is not None and q_full_data is not None:
    # 时间划分后 q_full_data 只有前 n_tr 列：体积守恒采样时间收缩到覆盖范围
    n_t_avail = int(q_full_data.shape[1])
    t_hi = (n_t_avail - 1) * 10.0 / config.T_MAX
    t_vol_check = torch.tensor(
        (np.random.rand(32, 1) * t_hi).astype(np.float32)).to(x_pde.device)
    loss_vol = get_volume_loss(
        model, sensor_locs_norm, t_vol_check, q_full_data
    )

  # 4. Anchor Loss（可通过 exp_config 关闭）
  anchor_target = kwargs.get('anchor_target', 0.03)
  if anchor_target is not None:
    x_anchor = torch.tensor([[0.0], [1.0]], device=x_pde.device)
    n_anchor = model.forward_param(x_anchor)
    loss_anchor = torch.mean((n_anchor - anchor_target)**2)
  else:
    loss_anchor = torch.tensor(0.0, device=x_pde.device)

  # 5. TV Loss（Huber TV）
  # 对大梯度（阶跃边缘）退化为 L1，对小梯度用 L2，ε 由 _init_training_params 注入
  # 相比原 Perona-Malik 加权 TV，Huber TV 形式更标准，ε 物理意义清晰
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

  # sealed:跳过一切含真值参照的评估与绘图(审计:n_nse 落盘即泄露)
  if (exp_config or {}).get('sealed', False):
    return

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
  def __init__(self, exp_config, output_dirs=None, run_started=None):
    self.run_started = time.monotonic() if run_started is None else run_started
    self.dirs = output_dirs or setup_output_dir(exp_config['name'])
    self.shared_inputs = {}
    with archive.stage(self.dirs['root'], 'init'):
      self._initialize(exp_config)
      archive.save_inputs(self)

  def _initialize(self, exp_config):
    if any(exp_config.get(key) for key in ('gn_final_step','gn_rule','diag_newton')):
      raise ValueError("Run wrr_gn.py after training, remove GN flags from Trainer config")
    self.exp_config = exp_config
    self.name = exp_config['name']
    self.n_sensors = exp_config.get('n_sensors', 9)
    self.cross_training = exp_config.get('cross_training', True)
    self.use_vol_loss = exp_config.get('loss_vol', True)
    self.use_grad_loss = exp_config.get('loss_grad_time', True)
    self.adaptive_weights = exp_config.get('adaptive_weights', True)
    self.use_fourier = exp_config.get('fourier', True)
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
    # sealed:终局 run 抑制一切真值指标
    # 计算与落盘(此前 --sealed 只压 stdout/CSV,loss_history 内仍有 n_nse
    # 真值指标 —— 审计);必须在 _prepare_data 之前设置
    self.sealed = bool(exp_config.get('sealed', False))

    # --- 随机种子控制（统一入口，覆盖 config.RANDOM_SEED 以同步 dataset.py 的 Sobol 采样）---
    self.seed = exp_config.get('seed', None)
    if self.seed is not None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        config.RANDOM_SEED = self.seed
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        print(f"   Random seed set to: {self.seed} (config.RANDOM_SEED synced)")

    if torch.cuda.is_available():
        self.device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        self.device = torch.device("mps")
    else:
        self.device = torch.device("cpu")
    print(
        f"   Device: {self.device} "
        f"(MPS built={torch.backends.mps.is_built()}, "
        f"available={torch.backends.mps.is_available()})"
    )
    self.record = archive.manifest(self)

    self._prepare_data()
    self._init_model()
    self._init_training_params()

  def _prepare_data(self):
    layout = self.exp_config.get('layout', 'uniform')
    time_sub = self.exp_config.get('time_subsample', None)
    print(f"   Data Source: {self.n_sensors} Internal Sensors (Layout: {layout})")
    # 1. Standard Sensors
    self.x_obs, self.t_obs, self.h_obs, self.u_obs = get_internal_sensors(
        self.n_sensors,
        layout=layout,
        time_subsample=time_sub,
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
      # scope='all'：IC/BC/volume 边界 q 也注入同档噪声（V-A 全扰动协议）
      self._noise_all = (self.exp_config.get('noise_scope', 'stations') == 'all')
    elif noise_level > 0.0:
      torch.manual_seed(42)  # 可复现
      h_std = self.h_obs.std()
      u_std = self.u_obs.std()
      self.h_obs = self.h_obs + noise_level * h_std * torch.tensor(np.random.randn(*self.h_obs.shape).astype(np.float32)).to(self.device)
      self.u_obs = self.u_obs + noise_level * u_std * torch.tensor(np.random.randn(*self.u_obs.shape).astype(np.float32)).to(self.device)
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

    # 1.5 Q_est（统一信息协议）：bg-OI IC / station_extrap BC / volume 边界 q
    # 需要时，从含噪站点序列估计入流过程 Q_est(t) = mean_s[B·h·u]（全窗估计——
    # 它是输入侧估计量，不属于被 LOO 划分约束的训练数据）
    self.q_est = None
    self.q_times_s = None
    bc_mode_cfg = self.exp_config.get('bc_mode', 'truth')
    # volume 边界 q 来源（公平性审计修复）：v3 协议标记（bg-OI IC 或
    # station_extrap BC）自动启用 Q_est/B；legacy 配置默认 False 保持历史行为，
    # 可用 vol_boundary_qest 显式覆盖
    _vol_q_qest = self.exp_config.get('vol_boundary_qest', None)
    if _vol_q_qest is None:
      _vol_q_qest = (self.exp_config.get('ic_mode', 'full_field') == 'background_oi'
                     or bc_mode_cfg == 'station_extrap')
    self.vol_boundary_qest = bool(_vol_q_qest)
    if (self.exp_config.get('ic_mode', 'full_field') == 'background_oi'
            or bc_mode_cfg == 'station_extrap' or self.vol_boundary_qest):
      _n_t_q = self.h_obs.numel() // self.n_sensors
      _st_x = (self.x_obs.detach().cpu().numpy()
               .reshape(self.n_sensors, _n_t_q)[:, 0] * config.X_MAX)
      self.q_est = estimate_q_in(
          self.h_obs, self.u_obs, self.n_sensors, B=config.WIDTH,
          station_x_m=_st_x, dt_s=10.0,
          storage_correct=bool(self.exp_config.get('q_storage_corr', False)),
          smooth_sigma_s=float(self.exp_config.get('q_smooth_sigma_s', 210.0)),
      )
      self.q_times_s = obs_times_from_t_obs(self.t_obs, self.n_sensors, config.T_MAX)
      _qmode = 'storage-corrected' if self.exp_config.get('q_storage_corr') else 'multi-station mean'
      print(f"   Q_est ({_qmode}, noisy stations): mean={self.q_est.mean():.3f}, "
            f"range=[{self.q_est.min():.3f}, {self.q_est.max():.3f}] m3/s "
            f"({len(self.q_est)} times)")

    # 1.6 LOO 时间划分（2c）：前 time_split 比例时间点训练，其余留出验证。
    # 划分在噪声注入之后 → 两部分同为含噪观测；grad/volume/BC 一并限制在
    # 训练时间段，保证留出时间的观测不进入任何训练信号
    self.time_split = float(self.exp_config.get('time_split', 1.0) or 1.0)
    self.x_obs_val, self.t_obs_val = None, None
    self.h_obs_val, self.u_obs_val = None, None
    self.n_time_train = None
    if 0.0 < self.time_split < 1.0 and self.h_obs is not None and self.h_obs.numel() > 0:
      n_t_full = self.h_obs.numel() // self.n_sensors
      n_tr = int(round(n_t_full * self.time_split))
      n_tr = max(5, min(n_tr, n_t_full - 1))
      x2 = self.x_obs.detach().cpu().numpy().reshape(self.n_sensors, n_t_full)
      t2 = self.t_obs.detach().cpu().numpy().reshape(self.n_sensors, n_t_full)
      h2 = self.h_obs.detach().cpu().numpy().reshape(self.n_sensors, n_t_full)
      u2 = self.u_obs.detach().cpu().numpy().reshape(self.n_sensors, n_t_full)

      def _flat(a):
        return torch.tensor(a.reshape(-1, 1), dtype=torch.float32).to(self.device)

      self.x_obs, self.t_obs = _flat(x2[:, :n_tr]), _flat(t2[:, :n_tr])
      self.h_obs, self.u_obs = _flat(h2[:, :n_tr]), _flat(u2[:, :n_tr])
      self.x_obs_val, self.t_obs_val = _flat(x2[:, n_tr:]), _flat(t2[:, n_tr:])
      self.h_obs_val, self.u_obs_val = _flat(h2[:, n_tr:]), _flat(u2[:, n_tr:])
      self.n_time_train = n_tr
      self.t_train_max_norm = float(t2[0, n_tr - 1])
      print(f"   LOO time split: {n_tr}/{n_t_full} times train "
            f"(t <= {self.t_train_max_norm * config.T_MAX:.0f}s), "
            f"{n_t_full - n_tr} held out for validation")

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
          h_for_grad, self.t_obs, dt_phys=10.0, nt_expected=self.n_time_train
      ).to(self.device)
    else:
      self.h_t_obs_phys = None

    # 3. Volume
    self.locs_norm, self.q_full = None, None
    if self.use_vol_loss:
      self.locs_norm, self.q_full, _, _ = get_full_sensor_data(
          self.n_sensors,
          source_file=self.exp_config.get('data_path', 'pyclaw_solution.npy'))
      if self.locs_norm is not None:
        self.locs_norm = self.locs_norm.to(self.device)
        self.q_full = self.q_full.to(self.device)
        # LOO 划分下体积约束只用训练时间段（get_volume_loss 的采样/索引
        # 已按 q_full 实际长度收缩）
        if self.n_time_train is not None:
          self.q_full = self.q_full[:, :self.n_time_train, :]
        # 噪声协议一致性：内部站的 q 改用加噪后的 h*u（与观测同源）；
        # 边界两列为给定边界条件（入流过程/下游水位），不属于观测，保持干净
        if getattr(self, '_noise_applied', False):
          n_t = self.h_obs.numel() // self.n_sensors
          h_np = self.h_obs.detach().cpu().numpy().reshape(self.n_sensors, n_t)
          u_np = self.u_obs.detach().cpu().numpy().reshape(self.n_sensors, n_t)
          q_noisy = torch.tensor(
              h_np * u_np, dtype=torch.float32
          ).unsqueeze(-1).to(self.device)
          self.q_full[1:-1, :, :] = q_noisy
          print("   Volume-loss internal-station q switched to noisy h*u")
        # 边界 q（公平性审计修复 v3.1b）：真值边界列是三方中唯一携带
        # 真实入流/出流的通道，必须移除。但 A/B 实测发现直接替换为 Q_est/B
        # 会崩盘（g-sharp 0.573→-0.049）：Q_est/B 与真值通量差 0.186 m2/s，
        # 而边界段 [0,x_1]/[x_9,L] 的真实蓄水信号仅 ~0.01 m2/s 量级——
        # 系统性偏差 20 倍于信号，作为硬约束灌进状态场后污染全河段。
        # 正确协议：边界段无观测可得通量 → 不约束。体积守恒收缩到站间段
        # （只含内部站 q，全部来自含噪 h·u，观测可得）。
        if self.vol_boundary_qest and self.q_est is not None:
          self.locs_norm = self.locs_norm[1:-1]
          self.q_full = self.q_full[1:-1]
          print("   Volume-loss restricted to inter-station intervals "
                "(boundary columns dropped: no observable flux there)")
        elif getattr(self, '_noise_all', False):
          # legacy 路径（非 v3 协议 + scope=all）：真值边界列 + 独立噪声，
          # 仅为向后兼容保留，v3 对比不得使用
          q0, qL = noisy_boundary_q(self.exp_config)
          # q_full 已截断到训练时间段，边界 q 同步截断（形状一致）
          n_q = self.q_full.shape[1]
          self.q_full[0, :, :] = q0[:n_q].to(self.device)
          self.q_full[-1, :, :] = qL[:n_q].to(self.device)
          print("   Volume-loss boundary q perturbed (scope=all, legacy truth cols)")

    # 4. IC/BC
    if self.use_ic:
      ic_mode = self.exp_config.get('ic_mode', 'full_field')
      if ic_mode == 'background_oi':
        # 统一信息协议：背景场 = 已知 n_b + Q_est 的 spin-up，站点残差 OI 订正；
        # 不含任何真值状态信息（W_IC 默认 100，见 _init_training_params）
        self._build_background_oi_ic()
      else:
        self.x_ic, self.t_ic, self.h_ic, self.u_ic = get_ic_points(
            config.N_IC, ic_mode=ic_mode,
            smooth_window=self.exp_config.get('ic_smooth_window', 13)
        )
      if ic_mode == 'stations_smooth':
        print(f"   IC: stations + smoothed window "
              f"({self.exp_config.get('ic_smooth_window', 13)} frames, "
              f"t_ic={float(self.t_ic.mean()) * config.T_MAX:.0f}s)")
      self.x_ic, self.t_ic = self.x_ic.to(self.device), self.t_ic.to(
          self.device
      )
      self.h_ic, self.u_ic = self.h_ic.to(self.device), self.u_ic.to(
          self.device
      )
      if (ic_mode == 'stations_smooth'
              and getattr(self, '_noise_applied', False)):
        # V-D 正确实现：平滑必须作用于**已加噪的站点时序**，
        # 取前 K 帧均值作为 IC 目标、赋值到窗口中点时刻，不再叠加新噪声——
        # 这样白噪声才真正降 √K。此前错误版（干净解平滑+再注独立噪声）作废。
        K = int(self.exp_config.get('ic_smooth_window', 13))
        n_t_ic = self.h_obs.numel() // self.n_sensors
        h_np_ic = (self.h_obs.detach().cpu().numpy()
                   .reshape(self.n_sensors, n_t_ic)[:, :K].mean(axis=1))
        u_np_ic = (self.u_obs.detach().cpu().numpy()
                   .reshape(self.n_sensors, n_t_ic)[:, :K].mean(axis=1))
        self.h_ic = torch.tensor(
            h_np_ic, dtype=torch.float32).unsqueeze(1).to(self.device)
        self.u_ic = torch.tensor(
            u_np_ic, dtype=torch.float32).unsqueeze(1).to(self.device)
        print(f"   IC: smoothed from NOISY station series, K={K} "
              f"(effective sigma ~ sigma/sqrt(K))")
      elif (getattr(self, '_noise_all', False)
            and ic_mode != 'background_oi'):
        # bg-OI IC 不叠加额外噪声——Q_est 误差本身就是其误差来源（协议 1.5）
        self.h_ic, self.u_ic = perturb_ic_bc(
            self.h_ic, self.u_ic, self.exp_config, 2, 3
        )
        print("   IC targets perturbed (scope=all)")
    else:
      self.x_ic, self.t_ic, self.h_ic, self.u_ic = None, None, None, None

    # BC 分发（统一信息协议）：
    #   truth          历史行为（读真值解边界列，向后兼容）
    #   station_extrap 边界 h ← 最近站含噪序列，u ← Q_est/(B·h)
    #   none           W_BC=0 消融（张量仍加载以维持 loss 接口，权重为零）
    t_norm_max_bc = 1.0 if self.n_time_train is None else self.t_train_max_norm
    if bc_mode_cfg == 'station_extrap':
      self.x_bc, self.t_bc, self.h_bc, self.u_bc, self.mask_h_bc, self.mask_u_bc = (
          build_station_extrap_bc(
              config.N_BC, self.h_obs, self.u_obs, self.t_obs, self.n_sensors,
              self.q_est, self.q_times_s, B=config.WIDTH, t_max=config.T_MAX,
          )
      )
      print("   BC: station_extrap (from noisy nearest-station series + Q_est)")
    elif bc_mode_cfg == 'boundary_station':
      # 边界视为测站（真值边界列 + 同规格噪声，双分量约束）
      _truth = np.load(self.exp_config.get('data_path', 'pyclaw_solution.npy'),
                       allow_pickle=True).item()
      self.x_bc, self.t_bc, self.h_bc, self.u_bc, self.mask_h_bc, self.mask_u_bc = (
          build_boundary_station_bc(
              _truth, config.N_BC,
              int(self.exp_config.get('noise_seed', self.exp_config.get('seed', 42))),
              float(self.exp_config.get('noise_sigma_h', 0.003)),
              float(self.exp_config.get('noise_sigma_u', 0.01)),
              t_max=config.T_MAX, protocol=self.record['noise_protocol'],
              series=self.shared_inputs,
          )
      )
      print("   BC: boundary_station (truth boundary columns + same-spec noise,"
            " both h&u at both ends)")
    else:
      self.x_bc, self.t_bc, self.h_bc, self.u_bc, self.mask_h_bc, self.mask_u_bc = get_bc_points(
          config.N_BC, t_norm_max=t_norm_max_bc
      )
    self.x_bc, self.t_bc = self.x_bc.to(self.device), self.t_bc.to(self.device)
    self.h_bc, self.u_bc = self.h_bc.to(self.device), self.u_bc.to(self.device)
    self.mask_h_bc, self.mask_u_bc = self.mask_h_bc.to(
        self.device
    ), self.mask_u_bc.to(self.device)
    if bc_mode_cfg == 'none':
      print("   BC: none (W_BC=0 ablation)")
    if (getattr(self, '_noise_all', False)
            and bc_mode_cfg == 'truth'):
      # station_extrap BC 的目标已取自含噪站序列，不双重加噪
      self.h_bc, self.u_bc = perturb_ic_bc(
          self.h_bc, self.u_bc, self.exp_config, 4, 5
      )
      print("   BC targets perturbed (scope=all)")

    # 5. Collocation
    self.x_pde, self.t_pde = sample_collocation_points(20000, mode='sobol')
    self.x_pde, self.t_pde = self.x_pde.to(self.device), self.t_pde.to(
        self.device
    )
    self.x_pde.requires_grad = True
    self.t_pde.requires_grad = True

    # 6. Validation Grid
    x_val_np = np.linspace(0, config.X_MAX, getattr(config, 'N_X_GRID', 400))

    # 用 pyclaw_solver.get_manning_array 生成 n_true，与 PyClaw 仿真完全一致
    # 包括方形波（square）和高斯（gaussian）两种 ANOMALY_TYPE
    # 避免方形波工况下 Step B 的 NSE 监控用错误的高斯 n_true
    try:
        import pyclaw_solver
        n_true_val_np = pyclaw_solver.get_manning_array(x_val_np)
    except Exception:
        # fallback：pyclaw_solver 不可用时退回高斯公式
        bumps_to_use = self.exp_config.get('physics_bumps', config.MANNING_BUMPS)
        n_true_val_np = np.full_like(x_val_np, config.MANNING_BASE)
        for amp, mu, sigma in bumps_to_use:
            n_true_val_np += amp * np.exp(-((x_val_np - mu)**2) / (2 * sigma**2))

    self.x_val_np = x_val_np
    self.x_val_tensor = torch.tensor(
        x_val_np / config.X_MAX, dtype=torch.float32
    ).unsqueeze(1).to(self.device)
    self.n_true_val_np = n_true_val_np

  def _build_background_oi_ic(self):
    """bg-OI IC（统一信息协议 1.5）：

    1. 背景场：run_simulation(n≡n_b, q_in_func=Q_est) 的 spin-up——只用了
       已知量（n_b=0.03、几何、估计入流），与 DA 的 warm-up 同构；
    2. 站点残差 r_s = obs_s(t=0, 含噪) − bg(x_s)，Gaussian 核（L=500m）OI 订正；
    3. IC 目标 = bg + OI 订正（不加额外噪声——Q_est 误差本身就是误差来源）。
    """
    if self.q_est is None:
      raise ValueError("background_oi IC 需要 Q_est（噪声注入后的站点序列）")
    q_func = make_solver_qin_func(self.q_times_s, self.q_est)
    bg = run_background_spinup(
        q_func, num_cells=int(self.exp_config.get('bg_num_cells', 2000))
    )
    n_t = self.h_obs.numel() // self.n_sensors
    h0_obs = (self.h_obs.detach().cpu().numpy()
              .reshape(self.n_sensors, n_t)[:, 0])
    u0_obs = (self.u_obs.detach().cpu().numpy()
              .reshape(self.n_sensors, n_t)[:, 0])
    station_x = (self.x_obs.detach().cpu().numpy()
                 .reshape(self.n_sensors, n_t)[:, 0] * config.X_MAX)
    bg_h_s = np.interp(station_x, bg['x'], bg['h0'])
    bg_u_s = np.interp(station_x, bg['x'], bg['u0'])
    L_oi = float(self.exp_config.get('bg_oi_length_m', 500.0))

    # 全网格 OI 初值与实际 PINN 采样点分别归档，供 DA 与幅值拟合复用。
    x_bg = np.asarray(bg['x'])
    ic_h = bg['h0'] + oi_correction(x_bg, station_x, h0_obs-bg_h_s, L_oi)
    ic_u = bg['u0'] + oi_correction(x_bg, station_x, u0_obs-bg_u_s, L_oi)
    self.shared_inputs.update(ic_x=x_bg, ic_h=ic_h, ic_u=ic_u, ic_hu=ic_h*ic_u)
    x_samp = np.sort(np.random.uniform(0.0, config.X_MAX, config.N_IC))
    corr_h = oi_correction(x_samp, station_x, h0_obs - bg_h_s, L_oi)
    corr_u = oi_correction(x_samp, station_x, u0_obs - bg_u_s, L_oi)
    h_ic = np.interp(x_samp, bg['x'], bg['h0']) + corr_h
    u_ic = np.interp(x_samp, bg['x'], bg['u0']) + corr_u

    self.x_ic = torch.tensor(
        x_samp / config.X_MAX, dtype=torch.float32).unsqueeze(1).to(self.device)
    self.t_ic = torch.zeros((len(x_samp), 1), dtype=torch.float32).to(self.device)
    self.h_ic = torch.tensor(h_ic, dtype=torch.float32).unsqueeze(1).to(self.device)
    self.u_ic = torch.tensor(u_ic, dtype=torch.float32).unsqueeze(1).to(self.device)
    # bg 场单独的误差量级（诊断输出，不参与训练；sealed 终局 run 不计算真值参照）
    if not self.sealed:
      truth = np.load(self.exp_config.get('data_path', 'pyclaw_solution.npy'),
                      allow_pickle=True).item()
      h_true0 = np.interp(x_samp, truth['x'], truth['h'][0])
      u_true0 = np.interp(x_samp, truth['x'], truth['u'][0])
      rmse_bg = float(np.sqrt(np.mean((np.interp(x_samp, bg['x'], bg['h0']) - h_true0) ** 2)))
      rmse_oi = float(np.sqrt(np.mean((h_ic - h_true0) ** 2)))
      print(f"   IC: background-OI (bg_num_cells="
            f"{self.exp_config.get('bg_num_cells', 2000)}, L={L_oi:.0f}m): "
            f"h RMSE bg={rmse_bg:.4f} -> OI={rmse_oi:.4f} m (truth-ref, diag only)")
    else:
      print("   IC: background-OI built (sealed: truth-ref diagnostics skipped)")

  def _init_model(self):
    f_scale = self.exp_config.get('fourier_scale', None)
    n_rbf = self.exp_config.get('n_rbf_centers', 200)
    # 物理约束边界（可通过 exp_config 覆盖）
    n_bound_min = self.exp_config.get('n_bound_min', 0.01)
    n_bound_max = self.exp_config.get('n_bound_max', 0.15)
    self.model = InversePINN(
        enable_fourier=self.use_fourier,
        state_input_mode=self.exp_config.get('state_input_mode', None),
        state_layers=self.exp_config.get('state_layers', 4),
        state_width=self.exp_config.get('state_width', 64),
        param_net_type=self.param_net_type,
        fourier_scale=f_scale,
        n_rbf_centers=n_rbf,
        n_bound_min=n_bound_min,
        n_bound_max=n_bound_max,
        rbf_sigma_init_m=self.exp_config.get('rbf_sigma_init_m'),
        rbf_freeze_sigma=self.exp_config.get('rbf_freeze_sigma', False),
        # 多尺度谱可配（消 flat 宽叶瓣 C4，2026-11-11；默认不动=冻结行为）
        rbf_ms_sigmas_m=tuple(self.exp_config.get(
            'rbf_ms_scales', (25.0, 75.0, 225.0))),
        # G3 阶跃感知 hat 基节点距（方台工况，2026-11-13；默认 25m 对齐 DA c400）
        hat_spacing_m=self.exp_config.get('hat_spacing_m', 25.0),
        # U1 两族基库节点距
        bank_spacing_m=self.exp_config.get('bank_spacing_m', 25.0)
    ).to(self.device)
    print(f"   Param bounds: n ∈ [{n_bound_min}, {n_bound_max}]")
    with torch.no_grad():
      if hasattr(self.model.param_net, 'weights'):
        self.model.param_net.weights.fill_(0.0)

    # v3.4 似然白化：模型属性注入（get_inverse_loss 经 getattr 读取）
    self.model.whiten_data = bool(self.exp_config.get('whiten_data', False))
    self.model.noise_sigma_h = float(self.exp_config.get('noise_sigma_h', 0.0) or 0.0)
    self.model.noise_sigma_u = float(self.exp_config.get('noise_sigma_u', 0.0) or 0.0)

    # freeze 修复：记录构造时的可训练参数名。Step B / Phase C 恢复训练时只
    # 重新启用这些参数——此前无差别 requires_grad=True 会覆盖 RBFParamNet
    # 的 freeze_sigma（sw75f 实际 sigma 中位 285m，从未真正冻结）
    self._param_trainable_names = {
        name for name, p in self.model.param_net.named_parameters()
        if p.requires_grad
    }
    self._model_trainable_names = {
        name for name, p in self.model.named_parameters() if p.requires_grad
    }

    # 正问题验证开关（图 3，exp_config['forward_truth']，默认关闭）：
    # 糙率固定为真值、只训状态网。做法同 run_forward_verification.py——把 forward_param 换成真值 n(x)。
    # 输入侧（站点观测、背景场初值、边界）与反演 run 完全相同。
    if self.exp_config.get('forward_truth', False):
      import pyclaw_solver

      def _true_n(x_norm):
        x_phys = (x_norm * config.X_MAX).detach().cpu().numpy().flatten()
        n_np = pyclaw_solver.get_manning_array(x_phys)
        n_const = torch.tensor(n_np, dtype=torch.float32).unsqueeze(1).to(self.device)
        # x_norm * 0 保留计算图，使 get_inverse_loss 里的 dn/dx 可求（值为 0）
        return n_const + x_norm * 0.0

      self.model.forward_param = _true_n
      for p in self.model.param_net.parameters():
        p.requires_grad = False
      self._param_trainable_names = set()
      self._model_trainable_names = {
          name for name, p in self.model.named_parameters() if p.requires_grad
      }
      print("   [ForwardTruth] roughness fixed at the truth; param_net frozen; state net only")

  def _init_training_params(self):
    self.W_DATA = 20.0
    # bg-OI IC 的目标场 RMSE(~0.06-0.08m) 远大于全场 IC(0.003m)，
    # 权重相应降为默认 100（可 --w-ic 覆盖）
    _ic_default = (100.0 if self.exp_config.get('ic_mode') == 'background_oi'
                   else 500.0)
    self.W_IC_INIT = self.exp_config.get('w_ic', _ic_default) if self.use_ic else 0.0
    # IC 权重衰减：ic_decay_to 指定终值，None 表示不衰减
    self.W_IC_END = self.exp_config.get('ic_decay_to', None)
    if self.W_IC_END is not None:
      print(f"   IC weight decay: {self.W_IC_INIT} -> {self.W_IC_END}")
    self.W_IC = self.W_IC_INIT
    self.W_BC = 100.0
    # w_bc 覆盖(2026-11-02):非自适应模式生效;adaptive_weights=True 下 BC
    # 权重由梯度范数平衡决定(aw_bc),此覆盖只在 adaptive_weights=False 时有用
    if 'w_bc' in self.exp_config:
      self.W_BC = float(self.exp_config['w_bc'])
    # bc_mode='none'：W_BC=0 消融（BC 张量仍加载，仅权重置零）
    if self.exp_config.get('bc_mode', 'truth') == 'none':
      self.W_BC = 0.0
    self.W_ANCHOR = 0.0 if self.exp_config.get('no_anchor', False) else 10.0
    # anchor_target: None = 关闭, float = 锚定值
    self.anchor_target = None if self.exp_config.get('no_anchor', False) else self.exp_config.get('anchor_target', 0.03)
    self.W_PDE_START = 1.0
    self.W_PDE_END = 1000.0

    # Allow w_grad override
    if 'w_grad' in self.exp_config:
        self.W_GRAD = self.exp_config['w_grad']
    else:
        self.W_GRAD = 10.0 if self.use_grad_loss else 0.0

    self.W_VOL = float(self.exp_config.get(
        'w_vol', 10.0 if self.use_vol_loss else 0.0))
    # P1a 敏感性核数据项:
    # Step B 中给 n 一条 DA 同款线性化观测通路。参考残差用独立 PyClaw 前向
    # (n_ref+Q_est),解析核逐 cycle 在当前 n 处重线性化;W>0 启用
    self.W_KERNEL = float(self.exp_config.get('kernel_weight', 0.0))
    self.kernel_sigma_eff = float(self.exp_config.get('kernel_sigma_eff', 0.015))
    self.kernel_num_cells = int(self.exp_config.get('kernel_num_cells', 2000))
    # 核 u 通道 / L-M 局部逆 Manning 项 /
    # joint 阶段保留核项(D-kernel:此前 Phase C 目标无核项,K1ms 的核解在
    # joint 150ep 内被数据项经状态网侵蚀——J 解剖 ep50-150 见峰后衰退的
    # 结构性原因)
    self.kernel_u = bool(self.exp_config.get('kernel_u', False))
    self.kernel_sigma_u_eff = float(self.exp_config.get('kernel_sigma_u_eff', 0.025))
    # G3a 多流量窗核(2026-11-04):>1 时核方程按流量窗分解(涨/峰/落),
    # 打破准稳态核下 4000-5000m 质量位置的下游涂抹简并
    self.kernel_windows = int(self.exp_config.get('kernel_windows', 0))
    # G3b 数值动态核(2026-11-05):真前向差分逐窗 Jacobian,消除解析核的
    # 准稳态形状误差(窗口化后残余 峰-0.02/下游+0.024/loc~90m 的根源)
    self.kernel_numerical = bool(self.exp_config.get('kernel_numerical', False))
    self.kernel_num_spacing = float(self.exp_config.get('kernel_num_spacing', 100.0))
    self.kernel_num_zone = tuple(self.exp_config.get('kernel_num_zone', (2500.0, 6500.0)))
    self.kernel_num_workers = int(self.exp_config.get('kernel_num_workers', 10))

    self.kernel_loss_fn = self.exp_config.get('kernel_loss', 'huber')
    self.lm_on = bool(self.exp_config.get('lm', False))
    self.lm_sigma = float(self.exp_config.get('lm_sigma', 0.01))
    self.W_LM = float(self.exp_config.get('lm_weight', 1.0))
    self.joint_kernel = bool(self.exp_config.get('joint_kernel', False))
    # 方案1：TV 权重随噪声水平自适应增大
    noise_level = self.exp_config.get('noise_level', 0.0)
    if noise_level > 0.0 and self.exp_config.get('denoise', True):
      self.W_TV = 0.1 * (1.0 + noise_level * 100)  # 例：1%噪声→W_TV=0.2, 10%→W_TV=1.1
      print(f"   Adaptive TV weight: W_TV={self.W_TV:.2f} (noise_level={noise_level:.1%})")
    else:
      self.W_TV = 0.1
    # 允许实验配置覆盖 TV 权重
    if 'w_tv' in self.exp_config:
      self.W_TV = self.exp_config['w_tv']
      print(f"   Overridden TV weight: W_TV={self.W_TV}")
    self.W_TV_STATE = 0.0
    # Step A 里对状态网络使用更低的 TV 权重（默认 0），避免压制方形波响应
    # Step B 里仍用完整 W_TV
    self.W_TV_STEP_A = self.exp_config.get('w_tv_stepA', 0.0)

    # Huber TV 的 ε：控制 L1/L2 切换阈值（方形波 ~0.05，高斯波同样适用）
    _huber_eps = self.exp_config.get('huber_tv_eps', 0.05)
    get_inverse_loss._huber_eps = _huber_eps
    print(f"   Huber TV eps={_huber_eps}, W_TV_STEP_A={self.W_TV_STEP_A}")

    self.loss_history = []
    self.global_epoch = 0

    # Step B 早停：监控 n_nse，当相对 cycle 内峰值下降超过 patience_delta
    # 且连续 patience 次检查（每 50 步一次）未恢复时，提前结束本 cycle 的 Step B
    # 触发后保存当前 cycle 最优参数网络权重，下一个 Step A 从最优点继续
    self.es_patience       = self.exp_config.get('es_patience', 5)      # 连续劣化次数
    self.es_delta          = self.exp_config.get('es_delta', 0.04)       # NSE 下降阈值
    self.es_min_epochs     = self.exp_config.get('es_min_epochs', 200)   # 最少运行轮次
    print(f"   Early stopping: patience={self.es_patience}, delta={self.es_delta}, min_epochs={self.es_min_epochs}")

    # RBF 权重正则化（仅对 RBFParamNet 生效）
    # W_TV_W：RBF 权重序列的 TV 正则化，抑制相邻中心权重的剧烈振荡
    # W_SPARSE_W：RBF 权重的 L1 稀疏正则化，抑制远离异常区的无谓激活
    self.W_TV_W     = self.exp_config.get('w_tv_w',     0.005)
    self.W_SPARSE_W = self.exp_config.get('w_sparse_w', 0.001)
    # 3a 多尺度 RBF 的 group L2,1 正则（预注册 0.002，不做扫描）
    self.W_GROUP    = self.exp_config.get('w_group',    0.002)
    print(f"   RBF weight reg: W_TV_W={self.W_TV_W}, W_SPARSE_W={self.W_SPARSE_W}, "
          f"W_GROUP={self.W_GROUP}")

    # 方案3：异方差不确定性建模
    self.heteroscedastic = self.exp_config.get('heteroscedastic', False)
    if self.heteroscedastic:
      # 可学习的 log(σ) 参数，初始化为 log(0.01) ≈ -4.6
      self.log_sigma_h = torch.nn.Parameter(torch.tensor(-4.6, device=self.device))
      self.log_sigma_u = torch.nn.Parameter(torch.tensor(-4.6, device=self.device))
      print(f"   Heteroscedastic uncertainty enabled: learnable log_sigma_h, log_sigma_u")

    # Training Config
    self.DRY_RUN = os.environ.get('DRY_RUN', 'False').lower() == 'true'

    default_cycles = 3 if not self.DRY_RUN else 2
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
    # 相比 StepLR（step_size=2000），避免了 Step B 轮次少时调度器从未触发的问题
    self.scheduler_param = optim.lr_scheduler.CosineAnnealingLR(
        self.optimizer_param,
        T_max=max(1, self.epochs_per_step_B),
        eta_min=1e-5
    )

    self.optimizer_joint = optim.Adam(joint_params, lr=1e-3)
    self.scheduler_joint = optim.lr_scheduler.StepLR(self.optimizer_joint, step_size=5000, gamma=0.9)



    if self.exp_config.get('forward_truth', False):
      # 正问题验证：没有 Step B——三个 cycle 各只跑 Step A，状态网日程与反演 run 相同
      # （第一个 cycle 是稳态预训练，其后为瞬态方程）；参数网相关的锚定与正则项全部关闭
      self.epochs_per_step_B = 0
      self.step_config['epochs_per_step_B'] = 0
      self.anchor_target = None
      self.W_ANCHOR = 0.0
      self.W_TV = 0.0
      self.W_TV_W = 0.0
      self.W_SPARSE_W = 0.0
      self.W_GROUP = 0.0
      print("   [ForwardTruth] Step B skipped; anchor and parameter-net regularisation off")

  def train(self):
    with archive.stage(self.dirs['root'], 'train'):
      self.train_started = time.monotonic()
      self.record['cycles_timing'] = []
      self._train()
      self.record['through_training_s'] = time.monotonic() - self.run_started
      archive.finish(self)

  def _train(self):
    print(f"\n==================================================")
    print(f"   Starting Training: {self.name}")
    print(f"   Config: {self.exp_config}")
    print(f"==================================================\n")

    total_epochs_estimated = self.cycles * (
        self.epochs_per_step_A + self.epochs_per_step_B
    )

    # 跨 cycle 全局最优跟踪
    # 训练全程不截断，结束时用全局最优 param_net 权重出最终结果
    global_best_proxy    = -np.inf   # 全局最优 proxy score（= -proxy_res，越大越好）
    selected_step = None
    global_best_snapshot = None      # param_net state_dict


    for cycle in range(self.cycles):
      steady_mode = (cycle == 0) # Phase 1 is steady-state pretraining
      phase_name = "Steady-State Pre-Training" if steady_mode else "Transient Fine-Tuning"
      print(f"\n=== Cycle {cycle+1}/{self.cycles} [{phase_name}] ===")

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
        # 候选点降至 20000，top_k 降至 500，池子上限控制在 22000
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

        # IC 权重衰减 (指数衰减: init * (end/init)^progress)
        if self.W_IC_END is not None and self.W_IC_INIT > 0:
          progress = min(self.global_epoch / total_epochs_estimated, 1.0)
          ratio = self.W_IC_END / self.W_IC_INIT
          current_w_ic = self.W_IC_INIT * (ratio ** progress)
        else:
          current_w_ic = self.W_IC_INIT

        ld, lic, lbc, lp, lanc, lgrad, lvol, ltv, ltv_state = get_inverse_loss(
            self.model, self.x_obs, self.t_obs, self.h_obs, self.u_obs,
            self.h_t_obs_phys, self.x_pde, self.t_pde, self.x_ic, self.t_ic,
            self.h_ic, self.u_ic, self.x_bc, self.t_bc, self.h_bc, self.u_bc,
            self.mask_h_bc, self.mask_u_bc, self.locs_norm, self.q_full,
            self.viscosity_val, self.use_ic, steady_mode,
            anchor_target=self.anchor_target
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

          # 1. Fixed Terms (IC uses decaying weight)
          # Step A 里用 W_TV_STEP_A（默认 0），不惩罚方形波水力响应的空间梯度
          loss_fixed = (
              current_w_ic * lic + self.W_GRAD * lgrad + self.W_VOL * lvol +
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

          # 记录自适应后的实际权重
          aw_data = adapted_weights[0].item()
          aw_bc = adapted_weights[1].item()
          aw_pde = adapted_weights[2].item()

          loss_adapt_sum = (
              adapted_weights[0] * ld + adapted_weights[1] * lbc +
              adapted_weights[2] * lp
          )

          loss = loss_adapt_sum + loss_fixed

          # Scale up for backward to avoid float32 underflow
          loss_scaled = loss * 1000.0
        else:
          aw_data, aw_bc, aw_pde = float(self.W_DATA), float(self.W_BC), float(current_w_pde)
          loss = self.W_DATA * ld + current_w_ic * lic + self.W_BC * lbc + current_w_pde * lp + self.W_GRAD * lgrad + self.W_VOL * lvol + self.W_ANCHOR * lanc + self.W_TV_STEP_A * ltv + self.W_TV_STATE * ltv_state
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
            'w_data': float(self.W_DATA), 'w_ic': float(current_w_ic), 'w_bc': float(self.W_BC),
            'w_pde': float(current_w_pde), 'w_grad': float(self.W_GRAD), 'w_vol': float(self.W_VOL),
            'w_anchor': 0.0, 'w_tv': float(self.W_TV),
            'aw_data': aw_data, 'aw_bc': aw_bc, 'aw_pde': aw_pde,
        }
        self.loss_history.append(loss_record)
        self.global_epoch += 1

        if ep % 1000 == 0:
          print(
              f"  [Ep {ep}]: Loss={loss.item():.2e} (Data={ld:.2e}, PDE={lp:.2e}, Vol={lvol:.2e}, Grad={lgrad:.2e}, TV={ltv:.2e})"
          )

      # --- Step B ---
      if self.cross_training and self.epochs_per_step_B > 0:
        print(">> Step B: Training Parameter Network (State Frozen)")
        for p in self.model.state_net.parameters():
          p.requires_grad = False
        # freeze 修复：只恢复构造时（_init_model 记录）的可训练参数，
        # 不再无差别置 True——保护 freeze_sigma 等冻结配置
        for name, p in self.model.param_net.named_parameters():
          p.requires_grad = (name in self._param_trainable_names)
        optimizer = self.optimizer_param

        # 每个 cycle 重置 CosineAnnealing，从 lr=1e-3 重新余弦衰减到 eta_min
        self.scheduler_param = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_param,
            T_max=max(1, self.epochs_per_step_B),
            eta_min=1e-5
        )
        scheduler = self.scheduler_param

        # Warmup：cycle>0 时先用小学习率稳定参数网络，避免每次接手震荡状态后 loss 剧跳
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
                self.viscosity_val, self.use_ic, steady_mode,
                anchor_target=self.anchor_target
            )
            loss_warm = lp_w + self.W_ANCHOR * lanc_w
            loss_warm.backward()
            self.optimizer_param.step()
          # 恢复正常起始学习率
          for pg in self.optimizer_param.param_groups:
            pg['lr'] = 1e-3

        # P1a 核数据项(逐 cycle 重线性化,锚点=当前 param_net):
        # 参考残差 = 含噪观测时间平均 − 独立 PyClaw 前向(n_ref+Q_est)时间平均,
        # 解析核(exact 模式,显式 n_profile 防真值泄露)·dx_p。cycle 0 的
        # n_ref≡n_b 对应 DA outer=0;此后每 cycle 重线性化 ≈ DA outer=3 增量结构
        self._kernel_term = None
        self._kernel_term_u = None
        if self.W_KERNEL > 0:
          if self.q_est is None:
            raise ValueError('kernel_term 需要 Q_est(background_oi/station_extrap 协议)')
          if self.kernel_numerical:
            from kernel_term import build_numerical_kernel_term
            _nw = self.kernel_windows if self.kernel_windows > 1 else 3
            self._kernel_term, self._kernel_term_u, _kdiag = build_numerical_kernel_term(
                self.model, self.h_obs, self.u_obs, self.n_sensors,
                self.q_est, self.q_times_s, self.x_obs,
                sigma_eff=self.kernel_sigma_eff, sigma_u_eff=self.kernel_sigma_u_eff,
                num_cells=self.kernel_num_cells, n_windows=_nw,
                spacing_m=self.kernel_num_spacing, zone=self.kernel_num_zone,
                workers=self.kernel_num_workers,
                nuisance=self.exp_config.get('kernel_nuisance', 'none'),
                loss_fn=self.kernel_loss_fn,
                ds2_sigma=float(self.exp_config.get('step_b_ds2_sigma', .060)),
                grid=self.exp_config.get('kernel_num_grid', 'zone'))
          else:
            from kernel_term import build_kernel_term
            self._kernel_term, self._kernel_term_u, _kdiag = build_kernel_term(
                self.model, self.h_obs, self.u_obs, self.n_sensors,
                self.q_est, self.q_times_s, self.x_obs,
                sigma_eff=self.kernel_sigma_eff,
                num_cells=self.kernel_num_cells,
                u_channel=self.kernel_u, sigma_u_eff=self.kernel_sigma_u_eff,
                nuisance=self.exp_config.get('kernel_nuisance', 'none'),
                n_windows=self.kernel_windows)
          if 'n_pert' in _kdiag:
            archive.save_kernel(self,cycle+1,_kdiag)
            print(f"   [Numerical-Kernel] cycle {cycle+1}: "
                f"n_pert={_kdiag['n_pert']}, windows={_kdiag['windows']}, "
                f"spacing={_kdiag['spacing_m']}m, basis_sigma={_kdiag['basis_sigma_m']}m, "
                f"zone={_kdiag['zone']}, r_bar_mm={_kdiag['r_bar_mm']}")
          else:
            print(f"   [Kernel] cycle {cycle+1} re-linearized: "
                f"r_bar_mm={_kdiag['r_bar_mm']}, Q_mean={_kdiag['Q_mean']:.2f}, "
                f"dx_p={_kdiag['dx_p']:.1f}m, sigma_eff={self.kernel_sigma_eff*1e3:.0f}mm, "
                f"nuisance={_kdiag['nuisance']}, u_channel={self.kernel_u}")
        # L-M:站点局部逆 Manning 目标(独立于状态网的第二条 n 数据通路)
        self._lm_term = None
        if self.lm_on:
          from lm_term import build_lm_term
          self._lm_term, _lmdiag = build_lm_term(
              self.h_obs, self.u_obs, self.n_sensors, self.x_obs,
              sigma=self.lm_sigma)
          print(f"   [LM] n_target={_lmdiag['n_target']}, "
              f"bias_corr={_lmdiag['bias_corr']:+.4f}, "
              f"n_used={_lmdiag['n_used']}")

        # 早停状态：每个 Step B 独立重置
        es_best_nse      = -np.inf          # 本 cycle 内的最优 NSE
        es_best_state    = None             # 对应的 param_net 权重快照
        es_stall_count   = 0               # 连续劣化次数计数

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
              self.viscosity_val, self.use_ic, steady_mode,
              anchor_target=self.anchor_target
          )

          loss = current_w_pde * lp + self.W_ANCHOR * lanc + self.W_TV * ltv

          # P1a 核数据项:唯一不被状态网旁路的数据通路(K 为常矩阵,
          # 梯度只经过 param_net;Huber(1σ) 抑制远站模型误差)
          loss_kernel = torch.tensor(0.0, device=self.device)
          if getattr(self, '_kernel_term', None) is not None:
            loss_kernel = self._kernel_term.loss(self.model)
            loss = loss + self.W_KERNEL * loss_kernel
            if getattr(self, '_kernel_term_u', None) is not None:
              loss = loss + self.W_KERNEL * self._kernel_term_u.loss(self.model)
          # L-M:局部逆 Manning 目标(n 的第二条数据通路)
          if getattr(self, '_lm_term', None) is not None:
            loss = loss + self.W_LM * self._lm_term.loss(self.model)

          # RBF 权重正则化：TV on weights + L1 sparse
          # 仅对 RBFParamNet 生效（有 weights 属性），不影响 MLPParamNet；
          # 多尺度 RBF（multiscale 标记）改用 group L2,1（按中心列跨尺度聚合）
          if getattr(self.model.param_net, 'multiscale', False):
            w_ms = self.model.param_net.weights  # [S, C]
            _gsw = self.exp_config.get('group_scales_w', None)
            if _gsw is not None:
              # 多尺度 λ（2026-11-12，修正版）：per-center 的
              # scale-weighted group L2,1 —— mean_c sqrt(Σ_s (gsw_s·W)²)，
              # gsw=(1,1,1) 逐位嵌套原 loss；细尺度仅在弱数据位置被收缩
              _w = torch.tensor(_gsw, dtype=w_ms.dtype, device=w_ms.device
                                ).view(-1, 1)
              group_l21 = torch.mean(torch.sqrt(
                  ((_w * w_ms) ** 2).sum(dim=0) + 1e-12))
            else:
              group_l21 = torch.mean(torch.sqrt((w_ms ** 2).sum(dim=0) + 1e-12))
            loss = loss + self.W_GROUP * group_l21
          elif hasattr(self.model.param_net, 'weights'):
            w = self.model.param_net.weights  # shape: [1, n_centers]
            loss_tv_w     = torch.mean(torch.abs(w[:, 1:] - w[:, :-1]))
            loss_sparse_w = torch.mean(torch.abs(w))
            loss = loss + self.W_TV_W * loss_tv_w + self.W_SPARSE_W * loss_sparse_w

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
            # 漂移 nuisance 重估(闭式 2 自由度,truth-blind):每 50 epoch
            # 与指标计算同频,吸收 Q_est 残余沿程线性偏差
            if getattr(self._kernel_term, 'nuisance', 'none') != 'none':
              self._kernel_term.update_nuisance(self.model)
            # --- 无监督 PDE proxy（无数据泄露）---
            # 从全池随机均匀采样 10000 点，无偏估计整体 PDE 残差，不受 RAR 分布影响
            n_proxy = min(10000, len(self.x_pde))
            idx = torch.randperm(len(self.x_pde))[:n_proxy]
            x_p = self.x_pde[idx].detach().clone().requires_grad_(True)
            t_p = self.t_pde[idx].detach().clone().requires_grad_(True)
            h_p, u_p, q_p, n_p = self.model(x_p, t_p)
            inv_L = 1.0 / config.X_MAX
            inv_T = 1.0 / config.T_MAX
            g_val = 9.81
            u2h = u_p**2 * h_p + g_val * h_p**2 * 0.5
            # retain_graph=True 保留计算图以支持多次求导
            dh_dt   = torch.autograd.grad(h_p.sum(),  t_p,  retain_graph=True,  create_graph=False)[0] * inv_T
            dQ_dx   = torch.autograd.grad(q_p.sum(),  x_p,  retain_graph=True,  create_graph=False)[0] * inv_L
            dQ_dt   = torch.autograd.grad(q_p.sum(),  t_p,  retain_graph=True,  create_graph=False)[0] * inv_T
            du2h_dx = torch.autograd.grad(u2h.sum(),  x_p,  retain_graph=False, create_graph=False)[0] * inv_L
            r_cont  = dh_dt + dQ_dx
            Sf = n_p**2 * u_p * torch.abs(u_p) / (h_p + 1e-6)**(4.0/3.0)
            r_mom = dQ_dt + du2h_dx - g_val * h_p * (config.SLOPE - Sf)
            pde_res = (r_cont**2 + r_mom**2).mean().item()

            with torch.no_grad():
              if self.x_obs_val is not None:
                # 2c LOO：数据项用留出时间段（无泄露的泛化信号）
                h_obs_pred = self.model.forward_state(self.x_obs_val, self.t_obs_val)[0]
                obs_res = ((h_obs_pred - self.h_obs_val) ** 2).mean().item()
                obs_src = 'val'
              else:
                h_obs_pred = self.model.forward_state(self.x_obs, self.t_obs)[0]
                obs_res = ((h_obs_pred - self.h_obs) ** 2).mean().item()
                obs_src = 'train'

            # 2b 粗糙度项：proxy = pde + obs − λ·TV_n（预注册 λ，不扫参）。
            # 背景：proxy(PDE+obs) 随 n 变宽单调下降、锁定退化宽解（V-D g-ext
            # n_NSE 从 0.027 退到 -0.149 仍被选中）；TV 项抬高宽解的 proxy
            # 分数，抵消该单调性
            lam_tv_proxy = float(self.exp_config.get('proxy_tv_lam', 0.0) or 0.0)
            tv_n_val = 0.0
            if lam_tv_proxy > 0.0:
              n_grid = self.model.forward_param(self.x_val_tensor).flatten()
              dn_grid = n_grid[1:] - n_grid[:-1]
              _eps_p = getattr(get_inverse_loss, '_huber_eps', 0.05)
              tv_n_val = float(
                  torch.mean(torch.sqrt(dn_grid ** 2 + _eps_p ** 2) - _eps_p))

            proxy_score = (pde_res + obs_res
                           - lam_tv_proxy * tv_n_val)   # 越小越好
            cur_score   = -proxy_score                   # 越大越好，与 NSE 框架一致
            # 清理 proxy 计算产生的中间变量，避免污染后续梯度计数器
            del x_p, t_p, h_p, u_p, q_p, n_p, dh_dt, dQ_dx, r_cont, dQ_dt, u2h, du2h_dx, Sf, r_mom

            # 计算供记录用的 NSE（使用 n_true，仅 logging，不驱动任何训练决策）
            metrics['proxy'] = proxy_score
            metrics['proxy_pde'] = pde_res
            metrics['proxy_obs'] = obs_res
            archive.save_proxy(self, cycle+1, proxy_score, pde_res, obs_res, tv_n_val,
                               cur_score > global_best_proxy)
            with torch.no_grad():
              n_pred_val = self.model.forward_param(self.x_val_tensor).cpu().numpy().flatten()
              np.save(os.path.join(self.dirs['data'], "n_pred_latest.npy"), n_pred_val)

              if self.sealed:
                # 终局 run 不算真值指标(审计:落盘即泄露)
                metrics['n_wass'] = float('nan')
                metrics['n_mae'] = float('nan')
                metrics['n_rmse'] = float('nan')
                metrics['n_nse'] = float('nan')
              else:
                n_true = self.n_true_val_np
                n_pred_w = np.maximum(n_pred_val, 1e-6)
                metrics['n_wass'] = wasserstein_distance(
                    self.x_val_np, self.x_val_np,
                    u_weights=n_pred_w, v_weights=n_true
                )
                metrics['n_mae']  = np.mean(np.abs(n_pred_val - n_true))
                metrics['n_rmse'] = np.sqrt(np.mean((n_pred_val - n_true)**2))
                denom = np.sum((n_true - np.mean(n_true))**2)
                metrics['n_nse']  = (1.0 - np.sum((n_true - n_pred_val)**2) / denom
                                     if denom > 1e-9 else -1.0)

            # --- 全局最优跟踪 + cycle 内早停保护（均基于 PDE proxy，无泄露）---
            if cur_score > global_best_proxy:
              selected_step = self.global_epoch + 1
              global_best_proxy    = cur_score
              global_best_snapshot = {k: v.clone() for k, v in self.model.param_net.state_dict().items()}

            if ep >= self.es_min_epochs:
              if cur_score > es_best_nse:
                es_best_nse   = cur_score
                es_best_state = {k: v.clone() for k, v in self.model.param_net.state_dict().items()}
                es_stall_count = 0
              elif cur_score < es_best_nse * (1.0 + self.es_delta):
                # proxy score（负数）绝对值增大超过 es_delta 比例时触发（es_delta=0.03 → 3% 退化）
                es_stall_count += 1
                if es_stall_count >= self.es_patience:
                  self.model.param_net.load_state_dict(es_best_state)
                  es_stall_count = 0
                  print(f"  [EarlyStopping] Cycle {cycle+1} ep={ep} 回滚 param_net "
                        f"(proxy_best={-es_best_nse:.2e}, proxy_cur={proxy_score:.2e}), 继续训练")
              else:
                es_stall_count = 0
            else:
              es_stall_count = 0

          loss_record = {
              'step': 'Step B',
              'epoch': self.global_epoch,
              'total': loss.item(),
              'data': 0.0,
              'kernel': float(loss_kernel.detach()) if torch.is_tensor(loss_kernel) else float(loss_kernel),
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

          if ep % 500 == 0:
            print(
                f"  [Param] Ep {ep}: Loss={loss.item():.2e} (PDE={lp:.2e}, Anchor={lanc:.2e}, TV={ltv:.2e}) | RMSE={metrics['n_rmse']:.2e} | Wass={metrics['n_wass']:.2e} | proxy={metrics['proxy']:.3e} (pde={metrics['proxy_pde']:.3e}, obs[{obs_src}]={metrics['proxy_obs']:.3e}, tv_n={tv_n_val:.3e})"
            )

      # Save at end of each cycle
      save_intermediate_plots(
          self.model, self.dirs, self.loss_history, self.global_epoch,
          self.step_config, self.preferred_metric, self.exp_config
      )

      # 保存 Cycle 级别的模型快照（含 B 矩阵）
      ckpt_path = os.path.join(self.dirs['checkpoints'], f"model_cycle_{cycle+1}.pth")
      save_dict = {
          'model_state_dict': self.model.state_dict(),
          'epoch': self.global_epoch,
          'cycle': cycle + 1,
          'config': self.exp_config,
      }
      # 单独保存 FFE B 矩阵
      if hasattr(self.model, 'state_embedding') and self.model.state_embedding is not None:
          save_dict['B_matrix'] = self.model.state_embedding.B.cpu().numpy()
      torch.save(save_dict, ckpt_path)

      x_norm_snap = torch.tensor(
          np.linspace(0, config.X_MAX, getattr(config, 'N_X_GRID', 400)) / config.X_MAX, dtype=torch.float32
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
      # Figure 4 uses cumulative times through the saved CPU profile (GPU copy complete).
      now = time.monotonic()
      self.record['cycles_timing'].append(dict(cycle=cycle+1, epoch=self.global_epoch,
          elapsed_s=now-self.train_started, since_start_s=now-self.run_started))
      archive.write_json(os.path.join(self.dirs['data'], 'cycle_times.json'),
                         self.record['cycles_timing'])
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

    # 用全局最优 param_net 权重出最终结果
    if global_best_snapshot is not None:
        self.model.param_net.load_state_dict(global_best_snapshot)
        print(f"[GlobalBest] 恢复全局最优 param_net (proxy_score={global_best_proxy:.4e}, proxy_res={-global_best_proxy:.4e})")

    # ── D1 末端联合微调 (诊断: Step B 无 data loss, n 从未被前向观测约束) ──
    joint_epochs = int(self.exp_config.get('joint_epochs', 0) or 0)
    if joint_epochs > 0:
        # v3.4 门禁 B 修复：joint 阶段临时关闭白化（历史 D1 语义），避免白化
        # 尺度改变固定 W_DATA_J 的相对权重——白化只作用于 Step A/B（自适应
        # 权重自平衡处）；C3 不得因此混入第二个变量
        _whiten_backup = getattr(self.model, 'whiten_data', False)
        if _whiten_backup:
            self.model.whiten_data = False
            print('   [Joint] data term UN-whitened (historical D1 weighting)')
        print(f"\n>> Phase C: Joint Fine-tune ({joint_epochs} epochs, lr={self.exp_config.get('joint_lr', 2e-4)})")
        # D-kernel:joint 阶段保留核项/L-M 项(此前 joint 目标无核项,
        # K1ms 的核解在 150ep 内被数据项经状态网侵蚀);锚点 = 全局最优
        # 恢复后的当前 n(多一次 nx2000 独立前向,分钟级)
        self._kernel_term = None
        self._kernel_term_u = None
        self._lm_term = None
        if self.joint_kernel and self.W_KERNEL > 0:
          from kernel_term import build_kernel_term
          self._kernel_term, self._kernel_term_u, _kdiag_j = build_kernel_term(
              self.model, self.h_obs, self.u_obs, self.n_sensors,
              self.q_est, self.q_times_s, self.x_obs,
              sigma_eff=self.kernel_sigma_eff,
              num_cells=self.kernel_num_cells,
              u_channel=self.kernel_u, sigma_u_eff=self.kernel_sigma_u_eff,
              nuisance=self.exp_config.get('kernel_nuisance', 'none'),
              n_windows=self.kernel_windows)
          print(f"   [Joint-Kernel] re-linearized: "
              f"r_bar_mm={_kdiag_j['r_bar_mm']}, nuisance={_kdiag_j['nuisance']}")
        if self.joint_kernel and self.lm_on:
          from lm_term import build_lm_term
          self._lm_term, _ = build_lm_term(
              self.h_obs, self.u_obs, self.n_sensors, self.x_obs,
              sigma=self.lm_sigma)
          print("   [Joint-LM] local targets rebuilt")
        # freeze 修复：只恢复构造时可训练的参数
        for name, p in self.model.named_parameters():
            p.requires_grad = (name in self._model_trainable_names)
        opt_j = torch.optim.Adam(
            self.model.parameters(),
            lr=float(self.exp_config.get('joint_lr', 2e-4)))
        W_DATA_J = float(self.exp_config.get('W_DATA_J', 20.0))
        W_IC_J = float(self.exp_config.get('W_IC_J', 100.0))
        W_BC_J = float(self.exp_config.get('W_BC_J', 20.0))
        W_PDE_J = float(self.exp_config.get('W_PDE_J', 200.0))
        W_GRAD_J = float(self.exp_config.get('W_GRAD_J', 10.0))
        W_VOL_J = float(self.exp_config.get('W_VOL_J', 10.0))
        W_ANCHOR_J = float(self.exp_config.get('W_ANCHOR_J', 10.0))
        W_TV_J = float(self.exp_config.get('W_TV_J', 0.005))
        best_j_proxy = float('inf')
        best_j_state = None
        for ep_j in range(joint_epochs):
            opt_j.zero_grad()
            ld, lic, lbc, lp, lanc, lgrad, lvol, ltv, _ = get_inverse_loss(
                self.model, self.x_obs, self.t_obs, self.h_obs, self.u_obs,
                self.h_t_obs_phys, self.x_pde, self.t_pde,
                self.x_ic, self.t_ic, self.h_ic, self.u_ic,
                self.x_bc, self.t_bc, self.h_bc, self.u_bc,
                self.mask_h_bc, self.mask_u_bc, self.locs_norm, self.q_full,
                self.viscosity_val, self.use_ic
            )
            loss_j = (W_DATA_J * ld + W_IC_J * lic + W_BC_J * lbc
                      + W_PDE_J * lp + W_GRAD_J * lgrad + W_VOL_J * lvol
                      + W_ANCHOR_J * lanc + W_TV_J * ltv)
            if getattr(self.model.param_net, 'multiscale', False):
                w_ms = self.model.param_net.weights
                _gsw = self.exp_config.get('group_scales_w', None)
                if _gsw is not None:
                    _w = torch.tensor(_gsw, dtype=w_ms.dtype,
                                      device=w_ms.device).view(-1, 1)
                    loss_j = loss_j + self.W_GROUP * torch.mean(torch.sqrt(
                        ((_w * w_ms) ** 2).sum(dim=0) + 1e-12))
                else:
                    loss_j = loss_j + self.W_GROUP * torch.mean(
                        torch.sqrt((w_ms ** 2).sum(dim=0) + 1e-12))
            elif hasattr(self.model.param_net, 'weights'):
                w = self.model.param_net.weights
                loss_j = loss_j + self.W_TV_W * torch.mean(
                    torch.abs(w[:, 1:] - w[:, :-1])
                ) + self.W_SPARSE_W * torch.mean(torch.abs(w))
            # D-kernel:joint 目标保留核项/L-M(n 唯一的数据约束不被
            # joint 的数据项经状态网旁路侵蚀)
            if getattr(self, '_kernel_term', None) is not None:
              loss_j = loss_j + self.W_KERNEL * self._kernel_term.loss(self.model)
              if getattr(self, '_kernel_term_u', None) is not None:
                loss_j = loss_j + self.W_KERNEL * self._kernel_term_u.loss(self.model)
            if getattr(self, '_lm_term', None) is not None:
              loss_j = loss_j + self.W_LM * self._lm_term.loss(self.model)
            loss_j.backward()
            opt_j.step()
            if ep_j % 50 == 0:
                # joint 内 nuisance 同步重估(与 Step B 同频)
                if getattr(self, '_kernel_term', None) is not None and \
                    getattr(self._kernel_term, 'nuisance', 'none') != 'none':
                  self._kernel_term.update_nuisance(self.model)
                # proxy 含核项/L-M(此前 lp+ld 对 n 的数据通路 kernel-blind,
                # 会选中核不一致的 epoch)
                k_proxy = 0.0
                if getattr(self, '_kernel_term', None) is not None:
                  k_proxy += self.W_KERNEL * float(
                      self._kernel_term.loss(self.model).item())
                  if getattr(self, '_kernel_term_u', None) is not None:
                    k_proxy += self.W_KERNEL * float(
                        self._kernel_term_u.loss(self.model).item())
                if getattr(self, '_lm_term', None) is not None:
                  k_proxy += self.W_LM * float(self._lm_term.loss(self.model).item())
                proxy_j = float(lp.item()) + float(ld.item()) + k_proxy
                if proxy_j < best_j_proxy:
                    best_j_proxy = proxy_j
                    best_j_state = {k: v.detach().clone()
                                    for k, v in self.model.state_dict().items()}
                if ep_j % 500 == 0:
                    print(f"   [Joint ep {ep_j}]: loss={loss_j.item():.3e} "
                          f"(data={ld.item():.3e}, pde={lp.item():.3e})")
        if best_j_state is not None:
            self.model.load_state_dict(best_j_state)
            print(f"   [Joint] best proxy={best_j_proxy:.4e}, state restored")
        if _whiten_backup:
            self.model.whiten_data = True

    # v3.4 truth-blind 选择准则：若有留出时段（--time-split），训练结束后
    # 输出最终模型在其上的白化误拟合（配置选择只允许用这个量，不用真值指标）
    if self.x_obs_val is not None:
      with torch.no_grad():
        hp, up, _ = self.model.forward_state(self.x_obs_val, self.t_obs_val)
        _sh = self.model.noise_sigma_h or 1.0
        _su = self.model.noise_sigma_u or 1.0
        val_misfit = float(torch.mean((hp - self.h_obs_val)**2) / (_sh**2)
                           + torch.mean((up - self.u_obs_val)**2) / (_su**2))
      print(f"FINAL_VAL_MISFIT={val_misfit:.6f}")
      with open(os.path.join(self.dirs['data'], 'val_misfit.txt'), 'w') as f:
        f.write(f"{val_misfit:.6f}\n")

    # The pre-GN anchor always includes optional joint fine-tuning.
    archive.save_anchor(self, selected_step, float(-global_best_proxy) if selected_step else None)
    # Final Save
    torch.save(
        {
            'model_state_dict': self.model.state_dict(),
            'loss_history': self.loss_history,
            'config': self.exp_config
        }, os.path.join(self.dirs['checkpoints'], "model_final.pth")
    )

    x_np = np.linspace(0, config.X_MAX, getattr(config, 'N_X_GRID', 400))
    x_norm = torch.tensor(
        x_np / config.X_MAX, dtype=torch.float32
    ).unsqueeze(1).to(self.device)
    with torch.no_grad():
      n_pred = self.model.forward_param(x_norm).cpu().numpy().flatten()
    np.save(os.path.join(self.dirs['data'], "n_pred.npy"), n_pred)
    if self.sealed:
      # sealed 终局 run:真值评估延后到门禁 E 冻结分析脚本统一计算
      print("Final eval skipped (sealed): n_pred.npy saved, truth metrics deferred")
    else:
      evaluate_inverse(
          self.model, self.dirs, self.loss_history, self.step_config,
          self.preferred_metric, self.exp_config
      )
    print(f"Completed: {self.name}\n")
