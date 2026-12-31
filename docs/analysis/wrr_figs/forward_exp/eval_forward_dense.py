#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""图 3 的正问题验证，在训练结束后对全网格求值。

把训练好的状态网在 FVM 网格（16,000 格 × 721 个时刻）上逐点求值，与同网格的 FVM 真值比较：
  <run>/data/fwd_dense_full.npz   全分辨率的 h、u 预测与真值（float32）
  <run>/data/fwd_dense_sub.npz    x、t 各隔一个取一个（8,000 × 361），供本地图件使用
  <run>/data/fwd_metrics.json     全网格上的 RMSE / MAE / NSE：h 与 Q = B·h·u，全域、异常区（x_c ± 3σ）、前后两小时，
                                  以及 9 个站在全部时刻上对无噪真值的 RMSE、t = 0 时刻的初值误差
NSE 按正文式 (16)–(18) 的定义：1 − Σ_Ω(ŷ − y)² / Σ_Ω(y − ȳ_Ω)²。
用法：python eval_forward_dense.py <run_dir> --data <FVM 真值 npy>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.environ.get('EVAL_SRC_DIR', os.path.join(HERE, 'src_fw'))
sys.path.insert(0, SRC_DIR)
import config  # noqa: E402
from models import InversePINN  # noqa: E402

XC_M, SIGMA_M = 4200.0, 300.0
STATIONS_M = np.arange(1000.0, 9000.1, 1000.0)


def build_model(exp):
  """与 train_curriculum.Trainer._init_model 相同的构造参数。"""
  return InversePINN(
      enable_fourier=exp.get('fourier', True),
      state_input_mode=exp.get('state_input_mode', None),
      state_layers=exp.get('state_layers', 4),
      state_width=exp.get('state_width', 64),
      param_net_type=exp.get('param_net', 'RBF'),
      fourier_scale=exp.get('fourier_scale', None),
      n_rbf_centers=exp.get('n_rbf_centers', 200),
      n_bound_min=exp.get('n_bound_min', 0.01),
      n_bound_max=exp.get('n_bound_max', 0.15),
      rbf_sigma_init_m=exp.get('rbf_sigma_init_m'),
      rbf_freeze_sigma=exp.get('rbf_freeze_sigma', False),
      rbf_ms_sigmas_m=tuple(exp.get('rbf_ms_scales', (25.0, 75.0, 225.0))),
      hat_spacing_m=exp.get('hat_spacing_m', 25.0),
      bank_spacing_m=exp.get('bank_spacing_m', 25.0),
  )


def metrics(pred, true):
  err = pred - true
  return {'rmse': float(np.sqrt(np.mean(err ** 2))), 'mae': float(np.mean(np.abs(err))),
          'nse': float(1.0 - np.sum(err ** 2) / np.sum((true - true.mean()) ** 2))}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('run_dir')
  ap.add_argument('--data', required=True)
  ap.add_argument('--batch', type=int, default=250000)
  ap.add_argument('--output-dir', help='Separate evaluation directory for immutable training runs')
  ap.add_argument('--no-full', action='store_true', help='Keep metrics and the figure grid only')
  args = ap.parse_args()

  ck = torch.load(os.path.join(args.run_dir, 'checkpoints', 'model_final.pth'),
                  map_location='cpu', weights_only=False)
  exp = ck['config']
  assert exp.get('forward_truth'), '这次运行不是正问题验证（exp_config 里没有 forward_truth）'
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  model = build_model(exp).to(device)
  model.load_state_dict(ck['model_state_dict'])
  model.eval()

  d = np.load(args.data, allow_pickle=True).item()
  x, t, h_ref, u_ref = d['x'], d['t'], d['h'].astype(np.float64), d['u'].astype(np.float64)
  Nt, Nx = h_ref.shape
  print(f'  grid Nx={Nx}, Nt={Nt} ({Nx * Nt} points); device {device}')

  xx, tt = np.meshgrid(x / config.X_MAX, t / config.T_MAX, indexing='ij')
  x_flat = torch.tensor(xx.reshape(-1), dtype=torch.float32).unsqueeze(1).to(device)
  t_flat = torch.tensor(tt.reshape(-1), dtype=torch.float32).unsqueeze(1).to(device)
  del xx, tt
  h_pred = np.empty(Nx * Nt, np.float32)
  u_pred = np.empty(Nx * Nt, np.float32)
  tic = time.time()
  with torch.no_grad():
    for i in range(0, len(x_flat), args.batch):
      hb, ub, _ = model.forward_state(x_flat[i:i + args.batch], t_flat[i:i + args.batch])
      h_pred[i:i + args.batch] = hb.cpu().numpy().reshape(-1)
      u_pred[i:i + args.batch] = ub.cpu().numpy().reshape(-1)
  h_pred = h_pred.reshape(Nx, Nt).T.astype(np.float64)     # (Nt, Nx)
  u_pred = u_pred.reshape(Nx, Nt).T.astype(np.float64)
  print(f'  evaluated in {time.time() - tic:.1f} s')

  q_ref = h_ref * u_ref * config.WIDTH
  q_pred = h_pred * u_pred * config.WIDTH
  xa = np.flatnonzero((x >= XC_M - 3 * SIGMA_M) & (x <= XC_M + 3 * SIGMA_M))
  t1 = np.flatnonzero(t <= 3600.0)
  t2 = np.flatnonzero(t >= 3600.0)
  all_t, all_x = np.arange(Nt), np.arange(Nx)
  out = {'run_dir': args.run_dir, 'grid': {'Nx': int(Nx), 'Nt': int(Nt)},
         'exp_name': str(exp.get('name')), 'noise_sigma_h': exp.get('noise_sigma_h'),
         'noise_sigma_u': exp.get('noise_sigma_u'), 'ic_mode': exp.get('ic_mode'),
         'bc_mode': exp.get('bc_mode'), 'seed': exp.get('seed'),
         'region_anomaly_m': [XC_M - 3 * SIGMA_M, XC_M + 3 * SIGMA_M],
         'h': {}, 'Q': {}, 'u': {}}
  # (行下标 = 时刻, 列下标 = 位置)
  regions = {'full': (all_t, all_x), 'anomaly': (all_t, xa), 'first_hour': (t1, all_x),
             'second_hour': (t2, all_x), 'anomaly_second_hour': (t2, xa)}
  for name, (rows, cols) in regions.items():
    sub = lambda a: a[rows[:, None], cols[None, :]]
    out['h'][name] = metrics(sub(h_pred), sub(h_ref))
    out['Q'][name] = metrics(sub(q_pred), sub(q_ref))
  # 9 个站、全部时刻，对无噪真值
  si = np.array([int(np.argmin(np.abs(x - sx))) for sx in STATIONS_M])
  out['stations'] = {k: metrics(h_pred[:, si], h_ref[:, si]) for k in ('h',)}
  out['stations']['u'] = metrics(u_pred[:, si], u_ref[:, si])
  # 初值误差：t = 0 时刻沿全河长的误差（行下标 0 = 第一个时刻；数组形状是 (Nt, Nx)）
  out['t0'] = {'h': metrics(h_pred[0, :], h_ref[0, :]), 'u': metrics(u_pred[0, :], u_ref[0, :])}
  out['max_abs_err'] = {'h': float(np.max(np.abs(h_pred - h_ref))), 'Q': float(np.max(np.abs(q_pred - q_ref)))}

  data_dir = args.output_dir or os.path.join(args.run_dir, 'data')
  if not args.no_full:
    np.savez(os.path.join(data_dir, 'fwd_dense_full.npz'), x=x, t=t, h_pred=h_pred.astype(np.float32),
           u_pred=u_pred.astype(np.float32), h_ref=h_ref.astype(np.float32), u_ref=u_ref.astype(np.float32))
  np.savez(os.path.join(data_dir, 'fwd_dense_sub.npz'), x=x[::2], t=t[::2],
           h_pred=h_pred[::2, ::2].astype(np.float32), u_pred=u_pred[::2, ::2].astype(np.float32),
           h_ref=h_ref[::2, ::2].astype(np.float32), u_ref=u_ref[::2, ::2].astype(np.float32))
  with open(os.path.join(data_dir, 'fwd_metrics.json'), 'w') as fh:
    json.dump(out, fh, indent=2)
  for name in regions:
    print(f"  {name:20s} h RMSE {out['h'][name]['rmse']:.4e} NSE {out['h'][name]['nse']:.4f} | "
          f"Q RMSE {out['Q'][name]['rmse']:.4e} NSE {out['Q'][name]['nse']:.4f}")
  print(f"  stations (all times): h RMSE {out['stations']['h']['rmse']:.4e}, u RMSE {out['stations']['u']['rmse']:.4e}")
  print(f"  t = 0: h RMSE {out['t0']['h']['rmse']:.4e}, u RMSE {out['t0']['u']['rmse']:.4e}")


if __name__ == '__main__':
  main()
