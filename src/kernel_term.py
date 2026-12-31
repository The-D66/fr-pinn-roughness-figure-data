"""P1a 敏感性核数据项。

背景:FR-PINN 架构上 ∂L_data/∂n ≡ 0(forward_state 不经过 param_net),
n 只能通过 Step B 的 PDE 残差间接耦合一个"已在站点吸收 ~97% n 信号的
状态网"(复核:4000m 站真值信号 734mm→状态残差 -23mm),
导致宽低解与 pk_win 系统性低估。本模块给 n 一条 DA 同款的线性化观测通路:

  L_kernel = mean_s Huber( (K_eff·δn)_s − r̄_s , delta=1 ) 加权 σ_eff

  δn  = n_param(x_p) − n_ref(x_p)          仅在 RBF 中心格点取值(可微)
  r̄_s = mean_t[h_obs(x_s,·)] − mean_t[h_fwd(x_s,·)]
        其中 h_fwd = 独立 PyClaw 前向(n_ref + Q_est 蓄量修正版,
        与 bg-OI 背景场同源同协议)——**不经过状态网**(关键:若用状态网,
        核项只能看到残余 3-10% 信号)
  K_eff = compute_analytical_kernel(exact 模式, n_profile=n_ref) · dx_p
        (核为连续密度,作用在离散 δn 上必须乘 dx_p——离线验证
        的单位陷阱)

每个 Step B cycle 在当前 n 处重线性化(对应 DA outer=3 的增量结构;
离线代理:只在 n_b 线性化 sharp pk≈0.67,重线性化 2 轮到 0.92)。

信息侧只用 n_b/几何/Q_est/含噪观测——与 DA 完全对称,无真值。
防泄露约束:compute_analytical_kernel 必须显式传 n_profile,
否则其默认路径读取 config.MANNING_BUMPS(=真值)——见本文件 __main__
的单测(把 MANNING_BUMPS 设为 [] 与真值配置,核必须逐位一致)。

已知近似(披露):K 为准稳态回水核,r̄ 为动态前向的时间平均——混合口径
与 离线代理一致(已验证 sharp pk 0.92);核的下游锚为正常水深,
对 Green 函数影响弱于对 h 本身的影响。
"""
import os
import sys
from contextlib import redirect_stdout, redirect_stderr

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import config
import pyclaw_solver
from sensitivity import compute_analytical_kernel


def station_time_mean_forward(n_ref_fn, q_in_func, station_x_m,
                              num_cells=2000, n_frames=73,
                              obs_t0_s=3600.0, windows=None):
  """独立 PyClaw 前向:n_ref 糙率场 + Q_est 入流,返回观测窗内站点 h 时间平均。

  与 run_background_spinup 同源(solution_path=None 绝不落盘覆盖真值;
  ic_path=None 同默认冷启动),仅输出更密(n_frames 帧)以支持时间平均。
  windows=[(t0,t1),...]:G3a 多流量窗模式,返回 [NW, NS] 的逐窗均值;
  None:全窗单一均值 [NS]。
  """
  import tempfile
  import shutil
  outdir = tempfile.mkdtemp(prefix='kern_fwd_')
  try:
    with open(os.devnull, 'w') as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
      sol = pyclaw_solver.run_simulation(
          manning_profile=n_ref_fn,
          q_in_func=q_in_func,
          output_dir=outdir,
          solution_path=None,
          ic_path=None,
          main_num_output_times=n_frames,
          num_cells=num_cells,
      )
  finally:
    shutil.rmtree(outdir, ignore_errors=True)

  t = np.asarray(sol['t'])
  h = np.asarray(sol['h'])
  x = np.asarray(sol['x'])
  win_list = windows if windows is not None else [(obs_t0_s, np.inf)]
  out = np.zeros((len(win_list), len(station_x_m)))
  for wi, (w0, w1) in enumerate(win_list):
    m = (t >= w0 - 1e-6) & (t < w1 - 1e-6)
    if not m.any():
      m = t >= w0 - 1e-6
    h_win = h[m]
    out[wi] = [
        float(np.mean([np.interp(xs, x, hf) for hf in h_win]))
        for xs in station_x_m
    ]
  return out if windows is not None else out[0]


class KernelDataTerm:
  """Step B 核数据项的 torch 侧容器(每次 Step B 开始时重建 = 重线性化)。

  Parameters
  ----------
  K_eff : [NS, NP] np.ndarray  已乘 dx_p 的核
  r_bar : [NS] np.ndarray      站点时间平均 h 残差(obs − 独立前向)
  x_p_norm : [NP,1] tensor     RBF 中心(归一化)
  n_ref_p : [NP] tensor        当前 n 在中心处的参考值(冻结)
  sigma_eff : float            残差标定(含模型误差;观测 σ 只是下限)
  device : torch device
  nuisance : str               'none' | 'drift' | 'drift-ds' | 'qshift' | 'ds2'
                              drift:    全站 [1,x] 无先验(保留复现;
                                        实测修 NSE/mass 但吃 pk);
                              drift-ds: 下游拟合但全站应用(
                                        已知缺陷:线性漂移外推到 4000m 信号站);
                              qshift:   均匀 1-DOF(≈入流 Q 均匀
                                        偏移方向,稳态计算 dS/dQ≈
                                        38.9mm/(m³/s) 且各站近均匀),ridge 先验
                                        σ_shift=18mm(=Q_est 蓄量修正后 RMSE
                                        0.46 m³/s × 38.9),全站应用;
                              ds2:      下游 x_s≥5000 的 [1,x] 基,
                                        支撑严格为零于上游站(修复 drift-ds 的
                                        外推缺陷:4000m 信号行不再被动),
                                        ridge 先验 σ_Q=60mm(22-59mm 模型误差
                                        上端,最多吃 5000m flat 信号 ~20%)
  """

  def __init__(self, K_eff, r_bar, x_p_norm, n_ref_p, sigma_eff, device,
               nuisance='none', station_x_m=None, loss_fn='huber',
               ds2_sigma=0.060):
    # loss_fn: 'huber'(1σ L1 转折,为解析核 22-59mm 模型误差设计)或
    # 'l2'(纯二次——数值核物理精确、模型误差消失后,避免 Huber 把大残差
    # 峰方程(4000m 站 ~700mm)的梯度权重压到 ~2% 导致宽低解,见上述残差范围)
    self.loss_fn = loss_fn
    self.K = torch.tensor(np.asarray(K_eff, dtype=np.float32),
                          device=device)                    # [NS, NP]
    self.r = torch.tensor(np.asarray(r_bar, dtype=np.float32),
                          device=device)                    # [NS]
    self.x_p = torch.as_tensor(x_p_norm, dtype=torch.float32,
                               device=device)               # [NP, 1]
    self.n_ref = torch.as_tensor(n_ref_p, dtype=torch.float32,
                                 device=device)             # [NP]
    self.sigma = float(sigma_eff)
    self.nuisance = nuisance
    self._M = None
    if nuisance != 'none':
      assert station_x_m is not None
      xs = np.asarray(station_x_m, dtype=float) / 10000.0   # 归一化
      ones = np.ones_like(xs)
      if nuisance == 'drift':
        M, fit, lam = np.stack([ones, xs], 1), np.ones_like(xs, bool), 0.0
      elif nuisance == 'drift-ds':
        M, fit, lam = np.stack([ones, xs], 1), xs >= 0.5, 0.0
      elif nuisance == 'qshift':
        M, fit = ones[:, None], np.ones_like(xs, bool)
        lam = (self.sigma / 0.018) ** 2
      elif nuisance == 'ds2':
        M, fit = np.stack([ones, xs], 1), xs >= 0.5
        M[~fit] = 0.0          # 支撑严格为零于上游(修复 drift-ds 外推缺陷)
        lam = (self.sigma / ds2_sigma) ** 2
      else:
        raise ValueError(f'unknown nuisance mode: {nuisance}')
      self._M_np, self._fit_rows, self._ridge_lam = M, fit, lam
      self._M = torch.tensor(M, dtype=torch.float32, device=device)  # [NS,K]
      # 初始 β:pred=0 时的(ridge)最小二乘(构造时 n≈n_ref)
      self._beta = self._fit_beta(np.zeros(len(r_bar), dtype=np.float32),
                                  np.asarray(r_bar, dtype=np.float32))

  def _fit_beta(self, pred_np, r_np):
    """min_β Σ_fit(Mβ − (r−pred))² + λ_ridge·||β||² 的闭式解(λ=0 退化为
    drift/drift-ds 的历史 lstsq 语义;qshift/ds2 为贝叶斯 ridge,
    λ=(σ_eff/σ_prior)²)。"""
    M = self._M_np[self._fit_rows]
    e = (r_np - pred_np)[self._fit_rows]
    A = M.T @ M + self._ridge_lam * np.eye(M.shape[1])
    sol = np.linalg.solve(A, M.T @ e)
    return torch.tensor(sol, dtype=torch.float32, device=self.K.device)

  def update_nuisance(self, model):
    """每 ~50 epoch 重估 β(闭式,truth-blind;qshift 1-DOF / ds2 2-DOF)。"""
    if self.nuisance == 'none' or self._M is None:
      return
    with torch.no_grad():
      n_p = model.forward_param(self.x_p).squeeze(-1)
      pred = (self.K @ (n_p - self.n_ref)).cpu().numpy()
    self._beta = self._fit_beta(pred, self.r.cpu().numpy())

  def loss(self, model):
    """Huber((K·δn + M·β − r̄)/σ_eff), delta=1(即 1σ 处 L1 转折)。"""
    n_p = model.forward_param(self.x_p).squeeze(-1)         # [NP] 可微
    delta_n = n_p - self.n_ref
    pred = self.K @ delta_n                                  # [NS]
    if self._M is not None:
      pred = pred + self._M @ self._beta                     # β 冻结常量
    z = (pred - self.r) / self.sigma
    if self.loss_fn == 'l2':
      return torch.mean(z ** 2)
    return torch.nn.functional.huber_loss(z, torch.zeros_like(z),
                                          delta=1.0)

  def diagnostics(self, model):
    with torch.no_grad():
      n_p = model.forward_param(self.x_p).squeeze(-1)
      pred = (self.K @ (n_p - self.n_ref)).cpu().numpy()
    return {'kern_pred_mm': (pred * 1e3).round(3).tolist(),
            'kern_target_mm': (self.r.cpu().numpy() * 1e3).round(3).tolist(),
            'nuisance_beta': (self._beta.cpu().numpy().tolist()
                              if self._beta is not None else None)}


def build_kernel_term(model, h_obs, u_obs, n_sensors, q_est, q_times_s,
                      x_obs_norm, sigma_eff=0.015, num_cells=2000,
                      u_channel=False, sigma_u_eff=0.03, nuisance='none',
                      n_windows=0):
  """在当前 n 处构建核数据项(重线性化锚点 = 当前 param_net)。

  h_obs/u_obs: [n_sensors*n_t, 1] 含噪观测张量(与训练同源同噪声)
  q_est/q_times_s: Trainer 的蓄量修正 Q_est 及其时刻(秒)
  n_windows: G3a 多流量窗模式 —— 观测时段等分 NW 窗(涨/峰/落),每窗
    各自的窗均值残差 + 窗均流量处的解析核,行按窗堆叠(NW·NS 行)。
    机理:准稳态回水核下,4000-5000m 内的质量位置仅由上游站的衰减形状
    弱约束(下游站对上游 bump 全盲,核下三角)→ 单一全窗均值方程存在
    下游涂抹简并;不同流量水平的回水尾结构不同,多窗方程打破简并。
    truth-blind(只用观测/几何/Q_est)。
  返回 (term_h, term_u_or_None, diag)。
  """
  from q_estimator import make_solver_qin_func

  dev = next(model.parameters()).device
  n_t = h_obs.numel() // n_sensors
  st_x_m = (x_obs_norm.detach().cpu().numpy()
            .reshape(n_sensors, n_t)[:, 0] * config.X_MAX)

  # δn 格点 = RBF 中心(RBF/RBF-MS 均有 centers_buffer;MLP 不支持)
  if not hasattr(model.param_net, 'centers_buffer'):
    raise ValueError('kernel_term 仅支持 RBF / RBF-MS param_net')
  x_p_m = model.param_net.centers_buffer.detach().cpu().numpy().flatten() * config.X_MAX
  x_p_norm = torch.tensor(
      x_p_m / config.X_MAX, dtype=torch.float32).unsqueeze(1).to(dev)
  with torch.no_grad():
    n_ref_p = model.forward_param(x_p_norm).squeeze(-1).cpu().numpy().copy()
  n_ref_fn = lambda xq: np.interp(np.asarray(xq, dtype=float),
                                  x_p_m, n_ref_p)

  # 观测时刻轴(与 Q_est 同时刻对齐;长度不符时退化为等距假设)
  t_axis = np.asarray(q_times_s, dtype=float)
  if len(t_axis) != n_t:
    t_axis = np.linspace(3600.0, float(np.max(q_times_s)), n_t)

  if n_windows and n_windows > 1:
    edges = np.linspace(t_axis[0], t_axis[-1] + 1e-6, n_windows + 1)
    windows = [(edges[i], edges[i + 1]) for i in range(n_windows)]
    obs_t_col = np.tile(t_axis, 1)              # [n_t] 与 reshape(NS,n_t) 列对齐
  else:
    windows = None

  # 独立前向(n_ref + Q_est)→ 站点时间(窗)平均参考
  q_func = make_solver_qin_func(q_times_s, q_est)
  h_ref_mean = station_time_mean_forward(
      n_ref_fn, q_func, st_x_m, num_cells=num_cells, windows=windows)

  if windows is None:
    h_obs_mat = (h_obs.detach().cpu().numpy()
                 .reshape(n_sensors, n_t).mean(axis=1))          # [NS]
    r_bar = h_obs_mat - h_ref_mean
    K_list = []
    for wi in range(1):
      Q_w = float(np.mean(q_est))
      K_list.append(compute_analytical_kernel(
          st_x_m, x_p_m,
          dict(mode='exact', Q=Q_w, n0=config.MANNING_BASE,
               S0=config.SLOPE, B=config.WIDTH, g=config.GRAVITY,
               n_profile=n_ref_fn)) )
    st_rows = st_x_m
  else:
    h_obs_all = h_obs.detach().cpu().numpy().reshape(n_sensors, n_t)
    r_list, K_list, Q_list, st_rows = [], [], [], []
    for wi, (w0, w1) in enumerate(windows):
      m = (obs_t_col >= w0 - 1e-6) & (obs_t_col < w1 - 1e-6)
      if not m.any():
        m = np.ones_like(obs_t_col, bool)
      h_obs_w = h_obs_all[:, m].mean(axis=1)                     # [NS]
      r_list.append(h_obs_w - h_ref_mean[wi])
      Q_w = float(np.mean(np.asarray(q_est)[m])) if len(q_est) == len(obs_t_col) \
          else float(np.mean(q_est))
      Q_list.append(Q_w)
      K_list.append(compute_analytical_kernel(
          st_x_m, x_p_m,
          dict(mode='exact', Q=Q_w, n0=config.MANNING_BASE,
               S0=config.SLOPE, B=config.WIDTH, g=config.GRAVITY,
               n_profile=n_ref_fn)))
      st_rows.append(st_x_m)
    r_bar = np.concatenate(r_list)
    st_rows = np.concatenate(st_rows)

  dx_p = float(np.mean(np.diff(x_p_m)))
  K_eff = np.concatenate([K * dx_p for K in K_list], axis=0)     # [NW·NS, NP]

  K_rows, r_rows = [K_eff], [r_bar]
  if u_channel:
    # δu ≈ −(u/h)·δh(固定 Q 连续性),站点处线性化;独立 term 由调用方
    # 分别加权(σ_u_eff 单独标定,2026-11-04 K_u 臂启用)
    u_ref_mean = station_time_mean_forward_u(n_ref_fn, q_func, st_x_m,
                                             num_cells=num_cells,
                                             windows=windows)
    if windows is None:
      u_obs_mat = (u_obs.detach().cpu().numpy()
                   .reshape(n_sensors, n_t).mean(axis=1))
      r_u = u_obs_mat - u_ref_mean
      scale = -(u_ref_mean / np.maximum(h_ref_mean, 1e-3))
      K_rows.append(K_eff * scale[:, None])
      r_rows.append(r_u)
    else:
      u_obs_all = u_obs.detach().cpu().numpy().reshape(n_sensors, n_t)
      r_u_list, scale_rows = [], []
      for wi, (w0, w1) in enumerate(windows):
        m = (obs_t_col >= w0 - 1e-6) & (obs_t_col < w1 - 1e-6)
        if not m.any():
          m = np.ones_like(obs_t_col, bool)
        u_obs_w = u_obs_all[:, m].mean(axis=1)
        r_u_list.append(u_obs_w - u_ref_mean[wi])
        scale_rows.append(-(u_ref_mean[wi] / np.maximum(h_ref_mean[wi], 1e-3)))
      r_u = np.concatenate(r_u_list)
      scale = np.concatenate(scale_rows)
      K_rows.append(K_eff * scale[:, None])
      r_rows.append(r_u)

  term_h = KernelDataTerm(K_rows[0], r_rows[0], x_p_norm, n_ref_p,
                          sigma_eff, dev, nuisance=nuisance,
                          station_x_m=st_rows)
  term_u = None
  if u_channel:
    # u 通道不加 nuisance(h 通道的 β 已吸收公共强迫误差)
    term_u = KernelDataTerm(K_rows[1], r_rows[1], x_p_norm, n_ref_p,
                            sigma_u_eff, dev, nuisance='none')
  return term_h, term_u, {
      'station_x_m': st_x_m.tolist(),
      'r_bar_mm': (np.asarray(r_bar).ravel() * 1e3).round(3).tolist(),
      'h_ref_mean_m': (np.asarray(h_ref_mean).ravel()).round(4).tolist(),
      'Q_mean': float(np.mean(q_est)), 'Q_windows': (
          [float(q) for q in Q_list] if windows else [float(np.mean(q_est))]),
      'dx_p': dx_p, 'n_windows': len(K_list),
      'nuisance': nuisance,
  }


def perturb_profile(xq, ref_x, ref_n, center_m, delta, sigma_m):
  """The derivative changes only the bump, never the reference interpolant."""
  xq = np.asarray(xq, dtype=float)
  return np.interp(xq, ref_x, ref_n) + delta*np.exp(-((xq-center_m)**2)/(2*sigma_m**2))


def _nk_worker(args):
  """数值核扰动前向 worker(模块级,multiprocessing fork 友好;纯 PyClaw 无 torch)。"""
  (n_ref_p, x_p_m, j, delta, sigma_m, q_times, q_vals, st_x_m, num_cells,
   n_frames, windows) = args[:11]
  ref_x, ref_n = args[11] if len(args)>11 else (x_p_m, n_ref_p)
  import numpy as _np
  from q_estimator import make_solver_qin_func as _mkq
  q_in_func = _mkq(q_times, q_vals)   # 闭包不可 pickle:worker 内部重建
  # 扰动场 = n_ref(格点插值) + δ·Gaussian 基(中心 x_p[j],宽 sigma_m)
  def n_fn(xq):
    return perturb_profile(xq, ref_x, ref_n, x_p_m[j], delta, sigma_m)
  sol = _pyclaw_forward(n_fn, q_in_func, num_cells, n_frames)
  t = _np.asarray(sol['t']); h = _np.asarray(sol['h']); u = _np.asarray(sol['u'])
  x = _np.asarray(sol['x'])
  out = _np.zeros((len(windows), 2, len(st_x_m)))
  for wi, (w0, w1) in enumerate(windows):
    m = (t >= w0 - 1e-6) & (t < w1 - 1e-6)
    if not m.any():
      m = t >= w0 - 1e-6
    for si, xs in enumerate(st_x_m):
      out[wi, 0, si] = _np.mean([_np.interp(xs, x, hf) for hf in h[m]])
      out[wi, 1, si] = _np.mean([_np.interp(xs, x, uf) for uf in u[m]])
  return j, out


def _pyclaw_forward(manning_fn, q_in_func, num_cells, n_frames):
  import tempfile, shutil
  outdir = tempfile.mkdtemp(prefix='nkern_')
  try:
    with open(os.devnull, 'w') as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
      return pyclaw_solver.run_simulation(
          manning_profile=manning_fn, q_in_func=q_in_func,
          output_dir=outdir, solution_path=None, ic_path=None,
          main_num_output_times=n_frames, num_cells=num_cells)
  finally:
    shutil.rmtree(outdir, ignore_errors=True)


def perturbation_points(zone, spacing_m, coarse_m=500.0, grid='zone',
                        min_pert_x=0.0, x_max=None):
  """数值核/GN 扰动点布局单一事实源（U1 S1 重构，2026-11-16）。

  grid='zone'（legacy；min_pert_x=0 时与重构前两段制逐位等价）：
    zone 内 spacing 细格 + 域余 coarse 粗格（上游 0 起、下游至 x_max）。
    注意 zone=(2500,6500) 以真值 x_c=4200 为中心，属位置先验
    （U1 起由 uniform 取代）。
    min_pert_x>0 时截掉 x<min_pert_x 的上游列（501m 伪影最小修复版）。
  grid='uniform'（U1 统一配置）：[zone0, zone1] 均匀 spacing 网格，域外
    无列——zone 取 (首站, 末站) 时（调用方由站点坐标导出），上游无锚
    自由列（x=0/500，501m 伪影根因）与下游无锚列一并结构性消除。
  """
  x_max = config.X_MAX if x_max is None else x_max
  z0, z1 = float(zone[0]), float(zone[1])
  fine = np.arange(z0, z1 + spacing_m * 0.5, spacing_m)
  if grid == 'uniform':
    return fine
  lo0 = float(min_pert_x) if min_pert_x > 0.0 else 0.0
  c_lo = np.arange(lo0, z0, coarse_m) if z0 > lo0 else np.zeros(0)
  c_hi = np.arange(z1 + coarse_m, x_max, coarse_m)
  return np.concatenate([c_lo, fine, c_hi])


def build_numerical_kernel_term(model, h_obs, u_obs, n_sensors, q_est,
                                q_times_s, x_obs_norm,
                                sigma_eff=0.015, sigma_u_eff=0.025,
                                num_cells=2000, n_windows=3,
                                spacing_m=100.0, zone=(2500.0, 6500.0),
                                coarse_m=500.0, delta=0.005, basis_sigma_m=100.0,
                                workers=10, nuisance='none', loss_fn='huber',
                                n_ref_override=None, ds2_sigma=0.060,
                                grid='zone', centers_m=None):
  # n_ref_override=(x_p_m, n_ref_p):诊断用——绕过 param_net 直接指定
  # 参考场(闭式牛顿步诊断)
  """G3b 数值动态核(2026-11-05):以真前向差分构造逐窗 Jacobian 行。

  机理:解析核为准稳态回水近似,其对 4000-5000m 质量位置的核形状误差是
  窗口化后残余偏差(峰 −0.02/下游肩 +0.024/loc ~90m)的来源——同一站点
  下 DA-c400 以真动态切线性达到 0.68/0.728。本函数对基函数逐个加 δ 扰动
  并重跑与 r̄ 同源同网格的 PyClaw 前向(窗口分解自同一次扰动运行),得到
  h/u 双通道逐窗 Jacobian,喂给既有 Huber Step B 机制。

  扰动点布局:grid='zone'=legacy 两段制(zone 细格 + 域余粗格;注意默认
  zone=(2500,6500) 以真值位置为中心,属位置先验);grid='uniform'=站距域
  [min(st), max(st)] 均匀 spacing 网格,域外无列(U1 S1 去位置化,单一事实源
  perturbation_points)。前向相互独立,multiprocessing 并行。
  返回 (term_h, term_u, diag)。
  """
  from q_estimator import make_solver_qin_func
  import multiprocessing as mp

  if model is None and (n_ref_override is None or centers_m is None):
    raise ValueError('Standalone GN requires both reference and centers')
  dev = next(model.parameters()).device if model is not None else torch.device('cpu')
  n_t = h_obs.numel() // n_sensors
  st_x_m = (x_obs_norm.detach().cpu().numpy()
            .reshape(n_sensors, n_t)[:, 0] * config.X_MAX)
  x_p_m = (model.param_net.centers_buffer.detach().cpu().numpy().flatten() * config.X_MAX
           if model is not None else np.asarray(centers_m).ravel())
  x_p_norm = torch.tensor(x_p_m / config.X_MAX, dtype=torch.float32).unsqueeze(1).to(dev)
  if n_ref_override is not None:
    _xg, _nref = n_ref_override
    n_ref_p = np.interp(x_p_m, np.asarray(_xg), np.asarray(_nref))
    ref = (np.asarray(_xg), np.asarray(_nref))
  else:
    with torch.no_grad():
      n_ref_p = model.forward_param(x_p_norm).squeeze(-1).cpu().numpy().copy()
    ref = (x_p_m, n_ref_p)
  n_ref_fn = lambda xq: np.interp(np.asarray(xq, dtype=float), *ref)

  t_axis = np.asarray(q_times_s, dtype=float)
  if len(t_axis) != n_t:
    t_axis = np.linspace(3600.0, float(np.max(q_times_s)), n_t)
  if n_windows < 0:
    # G 轮终招:逐帧模式(窗界=前向 73 帧时刻,信息量≈DA 全时序;
    # 扰动差分来自同一次前向,零额外成本)
    edges_f = None  # 占位:基线前向后用其实际帧时刻
    windows = None
  else:
    edges = np.linspace(t_axis[0], t_axis[-1] + 1e-6, n_windows + 1)
    windows = [(edges[i], edges[i + 1]) for i in range(n_windows)]

  q_func = make_solver_qin_func(q_times_s, q_est)
  # 基线前向(与扰动同网格同帧数,保证差分口径一致);逐帧模式的窗数
  # 在基线帧时刻确定后再分配
  base = np.zeros((max(n_windows, 0), 2, len(st_x_m)))
  t_b, sol_b = None, None
  sol_b = _pyclaw_forward(n_ref_fn, q_func, num_cells, 73)
  t_b = np.asarray(sol_b['t']); x_b = np.asarray(sol_b['x'])
  h_b = np.asarray(sol_b['h']); u_b = np.asarray(sol_b['u'])
  if windows is None:
    tf = t_b[t_b >= t_axis[0] - 1e-6]
    windows = [(tf[i], tf[i + 1]) for i in range(len(tf) - 1)]
    n_windows = len(windows)
    base = np.zeros((n_windows, 2, len(st_x_m)))
  for wi, (w0, w1) in enumerate(windows):
    m = (t_b >= w0 - 1e-6) & (t_b < w1 - 1e-6)
    if not m.any():
      m = t_b >= w0 - 1e-6
    for si, xs in enumerate(st_x_m):
      base[wi, 0, si] = np.mean([np.interp(xs, x_b, hf) for hf in h_b[m]])
      base[wi, 1, si] = np.mean([np.interp(xs, x_b, uf) for uf in u_b[m]])

  # 扰动点布局(U1 S1 单一事实源):uniform 模式 zone 语义=站距域(首站,末站),
  # 由站点坐标导出(允许知识集:传感器布局)
  if grid == 'uniform':
    _span = (float(np.min(st_x_m)), float(np.max(st_x_m)))
    pts = perturbation_points(_span, spacing_m, grid='uniform')
  else:
    pts = perturbation_points(zone, spacing_m, coarse_m)
  # 扰动作用在 RBF 中心格点上:取最近中心
  idxs = np.array([int(np.argmin(np.abs(x_p_m - p))) for p in pts])
  idxs = np.unique(idxs)

  q_times_arr = np.asarray(q_times_s, dtype=float)
  q_vals_arr = np.asarray(q_est, dtype=float)
  jobs = [(n_ref_p, x_p_m, int(j), delta, basis_sigma_m, q_times_arr,
           q_vals_arr, st_x_m, num_cells, 73, windows, ref) for j in idxs]
  K = np.zeros((n_windows * n_sensors, len(idxs)))     # h 行
  Ku = np.zeros((n_windows * n_sensors, len(idxs)))    # u 行
  col_of = {int(j): c for c, j in enumerate(idxs)}
  with mp.Pool(processes=workers) as pool:
    for j, out in pool.imap_unordered(_nk_worker, jobs):
      c = col_of[int(j)]
      for wi in range(n_windows):
        for si in range(n_sensors):
            K[wi * n_sensors + si, c] = (out[wi, 0, si] - base[wi, 0, si]) / delta
            Ku[wi * n_sensors + si, c] = (out[wi, 1, si] - base[wi, 1, si]) / delta

  # 观测窗均值残差(与扰动基线同 windows)
  h_obs_all = h_obs.detach().cpu().numpy().reshape(n_sensors, n_t)
  u_obs_all = u_obs.detach().cpu().numpy().reshape(n_sensors, n_t)
  r_h, r_u = [], []
  for wi, (w0, w1) in enumerate(windows):
    m = (t_axis >= w0 - 1e-6) & (t_axis < w1 - 1e-6)
    if not m.any():
      m = np.ones_like(t_axis, bool)
    r_h.append(h_obs_all[:, m].mean(axis=1) - base[wi, 0])
    r_u.append(u_obs_all[:, m].mean(axis=1) - base[wi, 1])
  r_h = np.concatenate(r_h); r_u = np.concatenate(r_u)

  # 数值核作用在扰动列(基函数坐标)上:Step B 的 term 需要把 param_net 的
  # n 投影到相同基(中心=扰动点,σ=basis_sigma_m)。用独立 KernelDataTerm,
  # x_p 换成扰动点坐标——直接用模型 n(扰动点处值−参考值)作系数近似
  # (基归一化:δn(x_j) 就是该基系数,因为基在自身中心取值 1)
  x_pert_norm = torch.tensor(
      x_p_m[idxs] / config.X_MAX, dtype=torch.float32).unsqueeze(1).to(dev)
  n_ref_pert = n_ref_p[idxs].copy()
  st_rows = np.tile(st_x_m, n_windows)
  term_h = KernelDataTerm(K, r_h, x_pert_norm, n_ref_pert, sigma_eff, dev,
                          nuisance=nuisance, station_x_m=st_rows,
                          loss_fn=loss_fn, ds2_sigma=ds2_sigma)
  term_u = KernelDataTerm(Ku, r_u, x_pert_norm, n_ref_pert, sigma_u_eff, dev,
                          nuisance='none', loss_fn=loss_fn)
  diag = {'xj': x_p_m[idxs].tolist(), 'n_pert': len(idxs), 'windows': n_windows, 'delta': delta,
          'basis_sigma_m': basis_sigma_m, 'spacing_m': spacing_m,
          'zone': list(_span) if grid == 'uniform' else list(zone),
          'grid': grid, 'r_bar_mm': (r_h * 1e3).round(2).tolist()}
  return term_h, term_u, diag


def station_time_mean_forward_u(n_ref_fn, q_in_func, station_x_m,
                                num_cells=2000, n_frames=73, windows=None):
  """同 station_time_mean_forward 但返回 u 的时间平均(u 通道备用)。"""
  import tempfile
  import shutil
  outdir = tempfile.mkdtemp(prefix='kern_fwd_u_')
  try:
    with open(os.devnull, 'w') as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
      sol = pyclaw_solver.run_simulation(
          manning_profile=n_ref_fn,
          q_in_func=q_in_func,
          output_dir=outdir,
          solution_path=None,
          ic_path=None,
          main_num_output_times=n_frames,
          num_cells=num_cells,
      )
  finally:
    shutil.rmtree(outdir, ignore_errors=True)
  t = np.asarray(sol['t']); u = np.asarray(sol['u']); x = np.asarray(sol['x'])
  win_list = windows if windows is not None else [(3600.0, np.inf)]
  out = np.zeros((len(win_list), len(station_x_m)))
  for wi, (w0, w1) in enumerate(win_list):
    m = (t >= w0 - 1e-6) & (t < w1 - 1e-6)
    if not m.any():
      m = t >= w0 - 1e-6
    uw = u[m]
    out[wi] = [
        float(np.mean([np.interp(xs, x, uf) for uf in uw]))
        for xs in station_x_m
    ]
  return out if windows is not None else out[0]


if __name__ == '__main__':
  # 防泄露单测:n_profile 显式传入时,核与 config.MANNING_BUMPS 无关
  # (默认路径会读真值 bump —— sensitivity.py:260-264)
  st = np.array([1000., 2000., 3000., 4000., 5000.])
  xp = np.linspace(0., 10000., 200)
  n_const = lambda xq: np.full_like(np.asarray(xq, dtype=float), 0.03)
  fp = dict(mode='exact', Q=20.0, n0=config.MANNING_BASE,
            S0=config.SLOPE, B=config.WIDTH, g=config.GRAVITY,
            n_profile=n_const)
  saved = config.MANNING_BUMPS
  try:
    config.MANNING_BUMPS = []
    K1 = compute_analytical_kernel(st, xp, fp)
    config.MANNING_BUMPS = [(0.08, 4200.0, 100.0)]
    K2 = compute_analytical_kernel(st, xp, fp)
  finally:
    config.MANNING_BUMPS = saved
  assert np.array_equal(K1, K2), 'LEAK: kernel depends on MANNING_BUMPS!'
  # 核方向性:稳态回水下,上游扰动(x_p < x_s)不影响下游站
  assert np.allclose(K1[4, xp < 5000.0], 0.0), \
      'upstream perturbations should not affect downstream station'
  assert np.abs(K1[4, xp >= 5000.0]).sum() > 0.0
  assert np.abs(K1[3, :]).sum() > 0.0
  print('kernel_term leak-guard tests passed; K[upstream] row sum:',
        float(np.abs(K1[3]).sum()))
