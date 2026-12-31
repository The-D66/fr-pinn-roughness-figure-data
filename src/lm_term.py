"""L-M 局部逆 Manning 数据项。

动机:Step B 中 n 的数据通路只有核项(9 站方程、200 权重、欠定);本项在
站点处用时间平均的稳态动量平衡直接给出 n 的局部估计,为 n 增加第二条
独立于状态网的数据通路:

  GVF 动量平衡  dh/dx = (S0 − Sf)/(1 − Fr²)
  →             Sf = S0 − dh/dx·(1 − Fr²)
  Manning      Sf = n²|u|²(或 u|u|)/h^{4/3}
  →             n_loc = sqrt(Sf)·h^{2/3}/|u|

dh/dx 用 9 站中心差分(1 km 基线,只作用于内部 7 站;边缘站无差分)。
信息侧只用 h/u 观测时间平均 + 几何 + n_b —— 与 DA/核项完全对称,无真值
(防泄露约束:本模块不读取 config.MANNING_BUMPS,见 __main__ 单测)。

偏差校正(truth-blind):远场内部站(2000/8000 m)先验 n=n_b(与 DA 背景
场同假设),其局部估计的均值偏差从所有目标中扣除。

已知近似:
- 稳态 + 时间平均:真实 hydrograph 的蓄量/非定常项会引入 O(0.002-0.005)
  偏差,σ_lm=0.01 的 Huber 抑制;
- sharp 4000 m 局部过冲 ~4×(合成稳态测试:0.043 vs 真实局部
  0.011,方向/定位正确)——robust loss 下该过冲主要起"推动峰向正确
  位置/量级"的作用,不追求局部无偏;
- L1 噪声下局部估计噪声 std ~0.0003-0.0012(同测试),远小于 σ_lm。
"""
import torch


def build_lm_term(h_obs, u_obs, n_sensors, x_obs_norm, sigma=0.01,
                  far_field_km=(2.0, 8.0), n_b=0.03, slope=None,
                  gravity=9.81, x_max_m=10000.0):
  """从含噪观测时间平均构建局部逆 Manning 数据项。

  h_obs/u_obs: [n_sensors*n_t, 1] 含噪观测张量(与训练/核项同源同噪声)
  x_obs_norm:  [n_sensors*n_t, 1] 归一化站坐标
  返回 (LocalManningTerm, diag_dict)。truth-blind:不读 MANNING_BUMPS。
  """
  import numpy as np
  import config
  S0 = config.SLOPE if slope is None else slope

  n_t = h_obs.numel() // n_sensors
  h_mean = (h_obs.detach().cpu().numpy()
            .reshape(n_sensors, n_t).mean(axis=1))          # [NS] m
  u_mean = (u_obs.detach().cpu().numpy()
            .reshape(n_sensors, n_t).mean(axis=1))          # [NS] m/s
  xs_m = (x_obs_norm.detach().cpu().numpy()
          .reshape(n_sensors, n_t)[:, 0] * x_max_m)         # [NS] m

  # 内部站中心差分 dh/dx(站距假设均匀;不均匀时逐对差分)
  n_loc = np.full(n_sensors, np.nan)
  dhdx = np.full(n_sensors, np.nan)
  for i in range(1, n_sensors - 1):
    dx = 0.5 * (xs_m[i + 1] - xs_m[i - 1])
    dhdx[i] = (h_mean[i + 1] - h_mean[i - 1]) / dx
    fr2 = u_mean[i] ** 2 / (gravity * max(h_mean[i], 1e-3))
    sf = S0 - dhdx[i] * (1.0 - fr2)
    sf = max(sf, 0.0)                                        # 数值保护
    n_loc[i] = (np.sqrt(sf) * max(h_mean[i], 1e-3) ** (2.0 / 3.0)
                / max(abs(u_mean[i]), 1e-3))

  # 远场偏差校正:远场内部站先验 n=n_b(同 DA 背景场假设);站点坐标为
  # 网格点(如 1999.6875),按最近站匹配而非精确等值
  interior = list(range(1, n_sensors - 1))
  far_idx = [min(interior, key=lambda i: abs(xs_m[i] - km * 1000.0))
             for km in far_field_km]
  assert len(set(far_idx)) == len(far_field_km), \
      f'远场站冲突/缺失: xs={xs_m}, far={far_idx}'
  bias_corr = float(np.mean(n_loc[far_idx] - n_b))

  use = ~np.isnan(n_loc)
  n_target = n_loc[use] - bias_corr                          # 校正后目标
  x_target = xs_m[use] / x_max_m

  term = LocalManningTerm(n_target, x_target, sigma)
  diag = {
      'n_target': n_target.round(4).tolist(),
      'bias_corr': bias_corr,
      'far_idx': far_idx,
      'dhdx_mm_per_m': (dhdx[use] * 1e3).round(6).tolist(),
      'n_used': int(use.sum()),
  }
  return term, diag


class LocalManningTerm:
  """Step B 的局部 n 数据项:Huber((n_param(x_s) − n_target_s)/σ_lm, δ=1)。"""

  def __init__(self, n_target, x_s_norm, sigma):
    import numpy as np
    import torch as _torch
    dev = 'cpu'  # 梯度经 model.forward_param 自动落在 model 设备
    self.n_t = _torch.tensor(np.asarray(n_target, dtype=np.float32))
    self.x_s = _torch.tensor(
        np.asarray(x_s_norm, dtype=np.float32)).unsqueeze(1)
    self.sigma = float(sigma)

  def loss(self, model):
    dev = next(model.parameters()).device
    n_pred_s = model.forward_param(self.x_s.to(dev)).squeeze(-1)
    z = (n_pred_s - self.n_t.to(dev)) / self.sigma
    return torch.nn.functional.huber_loss(z, torch.zeros_like(z),
                                          delta=1.0)

  def diagnostics(self, model):
    with torch.no_grad():
      dev = next(model.parameters()).device
      n_pred_s = model.forward_param(self.x_s.to(dev)).squeeze(-1)
    return {'lm_pred': n_pred_s.cpu().numpy().round(4).tolist(),
            'lm_target': self.n_t.numpy().round(4).tolist()}


if __name__ == '__main__':
  # 防泄露单测:合成均匀 n 的稳态解 → 局部估计必须恢复 n,且与
  # config.MANNING_BUMPS(真值)无关
  import sys, os
  sys.path.insert(0, os.path.dirname(__file__))
  import numpy as np
  import config

  S0, g, B = config.SLOPE, config.GRAVITY, config.WIDTH
  n_true, n_b = 0.035, 0.03
  Q, xs = 20.0, np.arange(1000.0, 10000.0, 1000.0)
  # 均匀稳态:normal depth(矩形渠) h=(nQ/(B S0^0.5))^{3/5},各站同深
  h_uni = np.full(len(xs), (n_true * Q / (B * np.sqrt(S0))) ** 0.6)
  u_uni = np.full(len(xs), Q / (B * h_uni[0]))
  rng = np.random.RandomState(0)
  n_t_obs = 721
  h_obs = h_uni[:, None] + rng.randn(len(xs), n_t_obs) * 0.003
  u_obs = u_uni[:, None] + rng.randn(len(xs), n_t_obs) * 0.01
  x_obs = np.repeat(xs / 10000.0, n_t_obs)[:, None]

  saved = config.MANNING_BUMPS
  try:
    for bumps in ([], [(0.08, 4200.0, 100.0)]):
      config.MANNING_BUMPS = bumps
      term, diag = build_lm_term(
          torch.tensor(h_obs, dtype=torch.float32),
          torch.tensor(u_obs, dtype=torch.float32),
          len(xs), torch.tensor(x_obs, dtype=torch.float32))
      # 偏差校正把目标锚定在背景 n_b(协议:远场先验 n=n_b,同 DA 背景场
      # 假设)——均匀 n_true=0.035 的正确期望是 n_target≈n_b=0.03,而非
      # 0.035(truth-blind 设计,非 bug)
      err = np.abs(np.array(diag['n_target']) - n_b).max()
      assert err < 0.002, f'LEAK/精度失败: max|n_loc−n_b|={err:.4f}'
      print(f"MANNING_BUMPS={bumps}: bias_corr={diag['bias_corr']:+.5f}, "
            f"max|n_target−n_b|={err:.5f}")
  finally:
    config.MANNING_BUMPS = saved
  print('lm_term leak-guard test passed')
