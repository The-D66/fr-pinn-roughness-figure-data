#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Figure 3. Flow reconstruction with prescribed roughness and noisy gauge records.

The initial state comes from the background simulation corrected at gauges.
The two boundary records and nine interior records use the same observation
protocol as the inverse runs. The reference arrays include the comparison
with uniform background roughness.
"""
import glob
import json
import os

import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox

from wrr_fig_common import (
    OUTDIR, SEMANTIC_COLORS, check_layout, new_fig, save_figure, use_style, write_caption,
)
import config  # noqa: E402 （wrr_fig_common 已把 src/ 放进 sys.path）

use_style()

HERE = os.path.dirname(os.path.abspath(__file__))
FWD_ROOT = os.path.join(HERE, 'u2_data', 'forward_u2')
HEATMAP_BUMPS = [(0.05, 4200.0, 300.0)]      # standard gaussian 异常（正文式 (22)）
W_MM, H_MM = 170.0, 169.0


def find_run():
  runs = [d for d in glob.glob(os.path.join(FWD_ROOT, '*fwdtruth*')) if 'ea30' not in d]
  assert len(runs) == 1, runs                      # 只认一次正式运行（试跑的目录名带 ea30，不取回）
  return runs[0]


def region_metrics(pred, true):
  err = pred - true
  return dict(rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(np.abs(err))),
              nse=float(1.0 - np.sum(err ** 2) / np.sum((true - true.mean()) ** 2)))


def colorbar_ticks(cb, nbins=5):
  """色条刻度：间隔取整，标签小数位按间隔定；8 pt 的数字在约 29 mm 高的色条上最多放 6 个。"""
  cb.locator = MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10])
  cb.update_ticks()
  ticks = cb.get_ticks()
  step = np.diff(ticks)
  step = step[0] if len(step) else (ticks[-1] - ticks[0] if len(ticks) > 1 else 1.0)
  dec = int(max(0, np.ceil(-np.log10(step))))
  if step / 10 ** (-dec) in (2.5, 7.5):            # 0.005 一类的间隔要多一位小数
    dec += 1
  cb.formatter = FuncFormatter(lambda v, _: f'{v:.{dec}f}')
  cb.update_ticks()


def main():
  run = find_run()
  data_dir = os.path.join(run, 'data')
  z = np.load(os.path.join(data_dir, 'fwd_dense_sub.npz'), allow_pickle=False)
  x_ref, t_ref = z['x'], z['t']
  h_ref, h_pred, u_ref, u_pred = (z[k].astype(np.float64) for k in ('h_ref', 'h_pred', 'u_ref', 'u_pred'))
  metrics = json.load(open(os.path.join(data_dir, 'fwd_metrics.json'), encoding='utf-8'))
  assert metrics['ic_mode'] == 'background_oi' and metrics['bc_mode'] == 'boundary_station', \
      {k: metrics[k] for k in ('ic_mode', 'bc_mode')}
  assert metrics['noise_sigma_h'] == 0.003 and metrics['noise_sigma_u'] == 0.01
  Nt, Nx = h_ref.shape
  q_ref, q_pred = h_ref * u_ref * config.WIDTH, h_pred * u_pred * config.WIDTH
  print(f'  run: {os.path.basename(run)}')
  print(f'  网格 Nx={Nx}, Nt={Nt}（子采样）；全网格 {metrics["grid"]["Nx"]} × {metrics["grid"]["Nt"]}')
  # 用子采样场复算全域指标，与服务器上全网格的指标对数（子采样后允许 5% 的出入）
  for key, pred, ref in (('h', h_pred, h_ref), ('Q', q_pred, q_ref)):
      m = region_metrics(pred, ref)
      ref_m = metrics[key]['full']
      rel = abs(m['rmse'] - ref_m['rmse']) / ref_m['rmse']
      print(f'  全域 {key}: 子采样 RMSE {m["rmse"]:.4e}（全网格 {ref_m["rmse"]:.4e}，相差 {rel:.1%}）'
            f' NSE {m["nse"]:.4f}（全网格 {ref_m["nse"]:.4f}）')
      assert rel < 0.05, (key, m, ref_m)
  for name in ('full', 'anomaly', 'first_hour', 'second_hour'):
      print(f'  {name:12s} h RMSE {metrics["h"][name]["rmse"]:.4e} MAE {metrics["h"][name]["mae"]:.4e} NSE {metrics["h"][name]["nse"]:.4f}'
            f' | Q RMSE {metrics["Q"][name]["rmse"]:.4e} MAE {metrics["Q"][name]["mae"]:.4e} NSE {metrics["Q"][name]["nse"]:.4f}')
  print('  h 范围 %.4f–%.4f，|h−ĥ| 最大 %.4f；Q 范围 %.3f–%.3f，|Q−Q̂| 最大 %.3f'
        % (min(h_ref.min(), h_pred.min()), max(h_ref.max(), h_pred.max()), np.abs(h_pred - h_ref).max(),
           min(q_ref.min(), q_pred.min()), max(q_ref.max(), q_pred.max()), np.abs(q_pred - q_ref).max()))

  ext = [t_ref[0] / 3600, t_ref[-1] / 3600, x_ref[0] / 1000, x_ref[-1] / 1000]
  _, center, sigma = HEATMAP_BUMPS[0]
  center_km = center / 1000
  boundaries = (center_km - 3*sigma/1000, center_km + 3*sigma/1000)
  boundary_style = dict(color=SEMANTIC_COLORS['anomaly'], ls='--', lw=.8)
  vmin_h, vmax_h = min(h_ref.min(), h_pred.min()), max(h_ref.max(), h_pred.max())
  vmin_q, vmax_q = min(q_ref.min(), q_pred.min()), max(q_ref.max(), q_pred.max())

  fig = new_fig(W_MM, H_MM, layout='none')
  groups = fig.add_gridspec(2, 1, left=.073, right=.938, bottom=.054, top=.963,
                            height_ratios=[1.04, 1], hspace=.22)
  # 两组共用列边界；每列右侧的空隙容纳色条及其单位。
  grid_options = dict(nrows=2, ncols=3, wspace=.27, hspace=.24)
  axes = groups[0].subgridspec(**grid_options).subplots(sharex=True, sharey=True)
  colorbar_box = Bbox.from_bounds(1.045, 0, .034, 1)  # 色条上下端与热图边框齐平
  rows = [
      (axes[0], [h_ref, h_pred, np.abs(h_pred - h_ref)],
       ['(a) $h$', '(b) $\\hat{h}$', '(c) $|h - \\hat{h}|$'], (vmin_h, vmax_h), '(m)'),
      (axes[1], [q_ref, q_pred, np.abs(q_pred - q_ref)],
       ['(d) $Q$', '(e) $\\hat{Q}$', '(f) $|Q - \\hat{Q}|$'], (vmin_q, vmax_q), '(m$^3$/s)'),
  ]
  for i_row, (row_axes, data_row, titles, (vmin, vmax), unit) in enumerate(rows):
      for j, (ax, d_j, title) in enumerate(zip(row_axes, data_row, titles)):
          shared = dict(vmin=vmin, vmax=vmax) if j < 2 else dict(vmin=0.0)     # 误差面板下限固定为 0，色条从 0 起刻度
          im = ax.imshow(d_j.T, aspect='auto', origin='lower', extent=ext,
                         cmap='viridis' if j < 2 else 'magma', **shared)
          ax.set_title(title, loc='left')
          if j == 0:
              ax.set_ylabel('Distance $x$ (km)')
          if i_row == 1:
              ax.set_xlabel('Time $t$ (h)')
          cax = fig.add_axes(colorbar_box.transformed(ax.transAxes - fig.transFigure).bounds)
          cb = fig.colorbar(im, cax=cax)
          cax.set_title(unit, loc='left', fontsize=8, pad=6)
          colorbar_ticks(cb, nbins=5 if j < 2 else 4)

  axes[0, 0].set_yticks([0, 2, 4, 6, 8, 10])
  axes[0, 0].set_ylim(0, 10)
  for ax in axes[1]:
      ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
      ax.set_xlim(ext[0], ext[1])
      ax.tick_params(axis='x', pad=5)         # 刻度数字下移 3 pt：左下角的 "0.0" 不再贴着纵轴的 "0"

  section_axes = groups[1].subgridspec(**grid_options).subplots(sharex=True, sharey='row')
  section_file = os.path.join(data_dir, 'forward_reference.npz')
  if not os.path.isfile(section_file):
      section_file = os.path.join(HERE, 'forward_reference.npz')
  with np.load(section_file, allow_pickle=False) as z:
      sections = dict(z)
  np.testing.assert_array_equal(sections['x'][::2], x_ref)
  np.testing.assert_array_equal(sections['t'], [1800, 3600, 5400])
  np.testing.assert_array_equal(sections['gauge_km'], np.arange(11))
  for case in ('background', 'standard'):
      sections[case+'_Q'] = sections[case+'_h'] * sections[case+'_u'] * config.WIDTH
  for col, hours in enumerate((0.5, 1.0, 1.5)):
      index = np.abs(t_ref - hours*3600).argmin()
      np.testing.assert_allclose(t_ref[index], hours*3600)
      for row, (reference, prediction, ylabel) in enumerate((
              (h_ref, h_pred, 'Depth $h$ (m)'),
              (q_ref, q_pred, 'Discharge $Q$ (m$^3$/s)'))):
          ax = section_axes[row, col]
          var = ('h', 'Q')[row]
          standard = sections['standard_'+var][col]
          np.testing.assert_allclose(reference[index], standard[::2], rtol=4e-7, atol=1.e-7)
          ax.plot(sections['x']/1000, standard, color='#252c30', lw=.87, label='FVM', zorder=2)
          ax.plot(x_ref/1000, prediction[index], color='#0072B2', lw=1.18,
                  ls=(0,(3.2,1.3)), label='FR-PINN', zorder=3)
          ax.plot(sections['x']/1000, sections['background_'+var][col], lw=1.05,
                  color='#c94825', ls=(0,(4,1.4,1,1.4)), label='No anomaly', zorder=1.9)
          for idx, marker, fill, label in ((np.arange(1,10), 'o', 'white', 'Internal gauge'),
                                          (np.array([0,10]), 's', '#252c30', 'Boundary gauge')):
              ax.plot(sections['gauge_km'][idx], standard[sections['gauge_cell'][idx]],
                      marker=marker, ms=3.35, mfc=fill, mec='#252c30', mew=.74, linestyle='none',
                      clip_on=False, label=label, zorder=5)
          for boundary in boundaries:
              ax.axvline(boundary, zorder=1, **boundary_style)
          tag = chr(ord('g') + 3*row + col)
          ax.set_title(f'({tag}) $t$ = {hours:g} h', loc='left')
          ax.set(xlim=(0, 10), xticks=[0, 2, 4, 6, 8, 10])
          if col == 0:
              ax.set_ylabel(ylabel)
              ax.tick_params(axis="y",pad=4.5)
          if row == 1:
              ax.set_xlabel('Distance $x$ (km)')
  handles, labels = section_axes[0, 0].get_legend_handles_labels()
  for col, idx in enumerate((slice(0,3), slice(3,5))):
      section_axes[0,col].legend(handles[idx], labels[idx], loc='upper right', fontsize=6.6,
                                 frameon=False, borderaxespad=.32, borderpad=.14,
                                 labelspacing=.35, handlelength=(1.85 if col==0 else .88), handletextpad=.4)
  ok = check_layout(fig, 'fig03_u2')
  stem = os.path.join(OUTDIR, 'fig03_heatmap_h_q_u2')
  save_figure(fig, stem)
  write_caption(stem, """Figure 3. Forward verification with prescribed roughness.
(a–c) FVM depth, FR-PINN depth, and absolute error. (d–f) Corresponding fields for
total discharge Q = Bhu.
(g–i) Along-channel depth and (j–l) total discharge at 0.5, 1, and 1.5 h. Markers show gauge locations on the reference profiles. The red lines show the uniform-background simulations. Vertical dashed lines in (g–l) delimit the anomaly window (3.3–5.1 km).""")
  print('  版面自检通过' if ok else '  版面自检未通过')


if __name__ == '__main__':
  main()
