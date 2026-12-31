#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Figure 4. Loss history and end-of-cycle roughness profiles.

The paired benchmark uses nine internal gauges and two endpoint records.
The history covers the 24,000 numbered updates in three alternating cycles.
Warm-up updates are not numbered. For the selected checkpoint and subsequent
GN, smoothing and amplitude fitting stages, see the archived profiles.
"""
import csv
import os

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon
from matplotlib.ticker import FuncFormatter

from wrr_fig_common import (
    METHOD_STYLES, OUTDIR, REPO, SEMANTIC_COLORS, check_layout, new_fig, plt, save_figure, use_style,
    write_caption,
)
from matplotlib import transforms as mtransforms

use_style()

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, 'u2_data',
                   '20261119-170826_fr_pinn_gaussian_standard_v4_L1_s42_all_boi_bcbst_ms_qsc_kern5s10nuds2_nk100_'
                   'ugrd_ds30_gn0.25_gnc775', 'data')
FINAL_NPY = os.path.join(REPO, 'docs', 'analysis', 'noise_sweep', 'u2', 'data', 'd', 'u2d_g_std_s42_npred.npy')
FINAL_JSON = os.path.join(REPO, 'docs', 'analysis', 'noise_sweep', 'u2', 'data', 'd', 'u2d_g_std_s42.json')
TIMES_TSV = os.path.join(HERE, 'u2_data', 'u2d_cycle_times.tsv')
XC_KM = 4.2
# 正文式 (22) 的真值：n_b = 0.03，A = 0.05，x_c = 4200 m，σ = 300 m；评估网格 500 点
N_BASE, A_AMP, SIGMA_M = 0.03, 0.05, 300.0
CYCLE_EPOCHS = [8000, 16000, 24000]
UNIT = ' (s m$^{-1/3}$)'

W_MM, H_MM = 170.0, 165.0
LEFT_MM, RIGHT_PAD_MM = 16.5, 21.0
LEFT, RIGHT = LEFT_MM / W_MM, 1 - RIGHT_PAD_MM / W_MM
AX_W_MM = W_MM - LEFT_MM - RIGHT_PAD_MM
OUTER_OFFSET = 0.07 * (0.90 - 0.09) * 183 / AX_W_MM   # 右侧外轴的偏移：保持原图的 10.4 mm 绝对距离
GRID = dict(color='#cccccc', alpha=0.42, zorder=0)
YLIM = {'phys': (1e-6, 1e-3), 'data': (1e-1, 1e5), 'reg': (0.0, 1.5)}   # 见 main() 里设范围处的说明
CLEAR_MM = 1.0                                                          # 曲线与图例、标注的最近距离下限（mm）
YLIM_B = {'rmse': (0.0, 0.012), 'nse': (1.0, -0.2)}                     # (b)：RMSE 轴；NSE 轴倒置，(下限显示值, 上限显示值) = (1.0, −0.2)


def n_true_on(x_m):
    return N_BASE + A_AMP * np.exp(-((x_m - 4200.0) ** 2) / (2 * SIGMA_M ** 2))


def nse_of(n_pred, n_true):
    return float(1 - np.sum((n_pred - n_true) ** 2) / np.sum((n_true - n_true.mean()) ** 2))


def step_blocks(epochs, steps):
  blocks = []
  i = 0
  while i < len(epochs):
      j = i
      while j < len(epochs) and steps[j] == steps[i]:
          j += 1
      blocks.append((steps[i], epochs[i], epochs[j - 1]))
      i = j
  return blocks


def cycle_times():
  """32 个计时 run 从运行目录创建到各周期末的累计时间（min，均值 ± 样本标准差）。"""
  rows = [r for r in csv.DictReader((ln for ln in open(TIMES_TSV, encoding='utf-8') if not ln.startswith('#')),
                                   delimiter='\t')]
  assert len(rows) == 32 and all(r['c3_s'] not in ('', 'NOSNAP') for r in rows), len(rows)
  out = {}
  for epoch, key in zip(CYCLE_EPOCHS, ('c1_s', 'c2_s', 'c3_s')):
      a = np.array([float(r[key]) for r in rows]) / 60.0
      out[epoch] = f'{a.mean():.1f} ± {a.std(ddof=1):.1f} min'
      print(f'  耗时 epoch {epoch}: {out[epoch]}（{len(a)} 个计时 run）')
  return out


def audit_panel(name, fig, axes_limits, series, obstacles, pair=None):
  """量一个面板，结果同时返回给核对脚本：各纵轴的主刻度是否都落在网格线的高度上；每条曲线占轴高的范围、
  离轴上下限多远、贴边多长；与图例、标注的最近距离和被盖住的曲线长度（mm）；pair = 两条曲线的名称时，
  量它们逐点的最小间距。全部达标返回 True。"""
  fig.canvas.draw()
  r = fig.canvas.get_renderer()
  mm = lambda u: float(u) * 25.4 / fig.dpi            # nature_style 的 figure.dpi = 1000
  ok = True
  info = {'axes': []}
  ticks = []
  for ax, log in axes_limits:
      y0, y1 = ax.get_ylim()
      locs = ax.yaxis.get_majorticklocs()
      # 定位器会给出轴限之外一档的刻度（画图时并不显示），这里只留轴限以内的。对数轴先取对数再按线性处理；
      # 轴限可能是负数，容差用加法。
      if log:
          yv, lv = (np.log10(y0), np.log10(y1)), np.log10(locs)
      else:
          yv, lv = (y0, y1), locs
      tol = 1e-6 * max(1.0, abs(yv[0]), abs(yv[1]))
      locs, lv = locs[(lv >= min(yv) - tol) & (lv <= max(yv) + tol)], lv[(lv >= min(yv) - tol) & (lv <= max(yv) + tol)]
      f = (lv - yv[0]) / (yv[1] - yv[0])
      ticks.append(np.round(f, 6))
      info['axes'].append({'ylim': [float(y0), float(y1)], 'log': bool(log), 'n_ticks': int(len(locs)),
                           'ticks': [float(v) for v in locs]})
  # 对齐的判据：每个轴的每个主刻度都落在网格线的高度上（取刻度最多的那个轴的刻度位置作网格线）
  grid = max(ticks, key=len)
  aligned = all(all(np.any(np.isclose(v, grid, atol=1e-6)) for v in t) for t in ticks)
  info['grid'] = [round(float(v), 6) for v in grid]
  info['aligned'] = bool(aligned)
  print(f'  {name} 刻度：各纵轴 {[len(t) for t in ticks]} 个刻度，网格线位置 {[round(float(v), 3) for v in grid]} → '
        f'{"对齐" if aligned else "未对齐"}')
  ok &= aligned
  info['series'] = {}
  x_lo, x_hi = axes_limits[0][0].get_xlim()
  disp = {}
  for sname, ax, x, y in series:
      box = ax.get_window_extent(r)
      good = ~np.isnan(y) & (x >= x_lo) & (x <= x_hi)
      pts = ax.transData.transform(np.column_stack([x[good], y[good]]))
      disp[sname] = (x[good], pts)
      fy = (pts[:, 1] - box.y0) / box.height
      lo, hi = mm(fy.min() * box.height), mm((1.0 - fy.max()) * box.height)
      seg_mm = mm(box.width) / (x_hi - x_lo)           # 每个 epoch 对应的横向长度
      # 贴边：离轴上/下限不到 0.15 mm（约半个线宽）的曲线有多长（mm）。只报长度，超过 1 mm 才算问题——
      # 损失从 0 起步时头几十个 epoch 必然贴着下限，这不是遮挡。
      on_edge = float(((fy < 0.15 / mm(box.height)) | (fy > 1 - 0.15 / mm(box.height))).sum()) * seg_mm
      rec = {'frac': [round(float(fy.min()), 4), round(float(fy.max()), 4)], 'margin_lo_mm': round(lo, 2),
             'margin_hi_mm': round(hi, 2), 'on_edge_mm': round(on_edge, 2), 'clear_mm': {}, 'hidden_mm': {}}
      parts = []
      for oname, rect in obstacles:
          inside = ((pts[:, 0] > rect.x0) & (pts[:, 0] < rect.x1)
                    & (pts[:, 1] > rect.y0) & (pts[:, 1] < rect.y1))
          dx = np.maximum(np.maximum(rect.x0 - pts[:, 0], 0), pts[:, 0] - rect.x1)
          dy = np.maximum(np.maximum(rect.y0 - pts[:, 1], 0), pts[:, 1] - rect.y1)
          near = mm(np.min(np.hypot(dx, dy)))
          hidden = float(inside.sum()) * seg_mm
          rec['clear_mm'][oname] = round(near, 2)
          rec['hidden_mm'][oname] = round(hidden, 2)
          parts.append(f'距{oname} {near:.1f} mm、被盖 {hidden:.1f} mm')
          if inside.any() or near < CLEAR_MM:
              ok = False
      rec['min_clear_mm'] = round(min(rec['clear_mm'].values()), 2) if rec['clear_mm'] else None
      info['series'][sname] = rec
      print(f'  {name} {sname:9s}: 占轴高 {fy.min():.2f}–{fy.max():.2f}（离下限 {lo:.1f} mm、离上限 {hi:.1f} mm、贴边 {on_edge:.1f} mm）｜'
            + ('｜'.join(parts) if parts else '无障碍物'))
      if on_edge > 1.0:                             # 离轴限的远近只看贴边长度（见上）
          ok = False
  if pair is not None:
      (xa, pa), (xb, pb) = disp[pair[0]], disp[pair[1]]
      m = ~np.isnan(pa[:, 1]) & ~np.isnan(pb[:, 1]) & (xa == xb)
      gap = mm(np.min(np.abs(pa[m, 1] - pb[m, 1])))
      info['min_sep_mm'] = {'pair': list(pair), 'mm': round(gap, 2)}
      print(f'  {name} {pair[0]} 与 {pair[1]} 逐点最小间距 {gap:.1f} mm')
      if gap < CLEAR_MM:
          ok = False
  info['ok'] = bool(ok)
  return ok, info


def main():
  df = pd.read_csv(os.path.join(RUN, 'inverse_loss_history.csv'))
  times = cycle_times()

  epochs = df['epoch'].values
  steps = df['step'].values
  assert len(epochs) == 24000 and epochs[0] == 0 and epochs[-1] == 23999
  col = lambda k: df[k].values
  l_pde = col('pde')
  l_data_total = col('data') + col('ic') + col('bc') + col('grad')     # 站观测 + 初值 + 边界 + 时间导数
  l_reg_total = col('tv') + col('anchor')
  l_kernel = col('kernel')
  n_rmse, n_nse = col('n_rmse'), col('n_nse')

  l_data_total = np.where(l_data_total <= 1e-15, np.nan, l_data_total)
  l_pde = np.where(l_pde <= 1e-15, np.nan, l_pde)
  l_reg_total = np.where(l_reg_total <= 1e-15, np.nan, l_reg_total)
  l_reg_total = np.where(steps == 'Step A', np.nan, l_reg_total)       # Step A 期间不画 ℒ_reg
  l_kernel = np.where(np.isnan(l_kernel) | (steps != 'Step B'), np.nan, l_kernel)
  assert np.isnan(l_kernel[steps == 'Step A']).all() and not np.isnan(l_kernel[steps == 'Step B']).any()

  x_min, x_max = np.min(epochs), np.max(epochs)
  step_a_color, step_b_color = '#C8DDF8', '#F7DF9E'
  step_bg_alpha = 0.34

  fig = new_fig(W_MM, H_MM)
  gs_top = GridSpec(2, 1, figure=fig, top=0.95, bottom=0.37, hspace=0.32, left=LEFT, right=RIGHT,
                    height_ratios=[3.2, 1.8])
  ax_a = fig.add_subplot(gs_top[0])
  ax_b = fig.add_subplot(gs_top[1])

  # --- (a) ---
  for s, e0, e1 in step_blocks(epochs, steps):
      color = step_a_color if s == 'Step A' else step_b_color
      ax_a.axvspan(e0, e1, alpha=step_bg_alpha, color=color, linewidth=0, zorder=0)

  ax_a.semilogy(epochs, l_pde, color=SEMANTIC_COLORS['error'], lw=0.6, alpha=1.0, label=r'$\mathcal{L}_{phys}$')
  ax_a.set_ylabel(r'$\mathcal{L}_{phys}$', color=SEMANTIC_COLORS['error'])
  ax_a.tick_params(axis='y', labelcolor=SEMANTIC_COLORS['error'], color=SEMANTIC_COLORS['error'])
  ax_a.spines['left'].set_color(SEMANTIC_COLORS['error'])
  ax_a.yaxis.grid(False)
  x_display_max = x_max + 1
  ax_a.set_xlim(x_min, x_display_max)
  ax_a.set_xticks(np.arange(0, x_display_max + 1, 4000))
  for lbl in ax_a.xaxis.get_major_ticks():
      lbl.label1.set_ha('center')
  ax_a.xaxis.get_major_ticks()[-1].label1.set_ha('right')
  ax_a.set_xlabel('Global Epoch')
  ax_a.tick_params(labelbottom=True)
  ax_a.xaxis.grid(False)
  for ei in range(len(epochs) - 1):                    # Step A / Step B 交界处的纵向网格线
      if steps[ei] == 'Step A' and steps[ei + 1] == 'Step B':
          ax_a.axvline(x=(epochs[ei] + epochs[ei + 1]) / 2, color='#cccccc', linestyle='-',
                       lw=0.5, alpha=0.42, zorder=0)

  ax_a2 = ax_a.twinx()
  ax_a2.semilogy(epochs, l_data_total, color=SEMANTIC_COLORS['esmda'], lw=0.6,
                 label=r'$\mathcal{L}_{data}$ (w/o $\mathcal{L}_{\mathrm{kernel}}$)')
  ax_a2.semilogy(epochs, l_kernel, color=SEMANTIC_COLORS['esmda'], lw=1.0, linestyle='--',
                 label=r'$\mathcal{L}_{data}$ ($\mathcal{L}_{\mathrm{kernel}}$)')
  ax_a2.set_ylabel(r'$\mathcal{L}_{data}$', color=SEMANTIC_COLORS['esmda'])
  ax_a2.tick_params(axis='y', labelcolor=SEMANTIC_COLORS['esmda'])
  ax_a2.spines['right'].set_color(SEMANTIC_COLORS['esmda'])
  ax_a2.yaxis.grid(True, which='major', linestyle='-', lw=0.5, **GRID)

  ax_a3 = ax_a.twinx()
  ax_a3.spines['right'].set_position(('axes', 1 + OUTER_OFFSET))
  ax_a3.plot(epochs, l_reg_total, color=SEMANTIC_COLORS['pinn'], lw=0.6, label=r'$\mathcal{L}_{reg}$')
  ax_a3.set_ylabel(r'$\mathcal{L}_{reg}$', color=SEMANTIC_COLORS['pinn'])
  ax_a3.tick_params(axis='y', labelcolor=SEMANTIC_COLORS['pinn'], color=SEMANTIC_COLORS['pinn'])
  ax_a3.spines['right'].set_color(SEMANTIC_COLORS['pinn'])
  ax_a3.grid(False)

  ax_a.set_ylim(*YLIM['phys'])
  ax_a2.set_ylim(*YLIM['data'])
  ax_a3.set_ylim(*YLIM['reg'])
  ax_a3.set_yticks(np.arange(YLIM['reg'][0], YLIM['reg'][1] + 1e-9, 0.25))

  patch_a = mpatches.Patch(color=step_a_color, alpha=step_bg_alpha, label='Forward Phase')
  patch_b = mpatches.Patch(color=step_b_color, alpha=step_bg_alpha, label='Inverse Phase')
  h_a, l_a = ax_a.get_legend_handles_labels()
  h_a2, l_a2 = ax_a2.get_legend_handles_labels()
  h_a3, l_a3 = ax_a3.get_legend_handles_labels()
  # 图例按列填：Forward/Inverse Phase ｜ ℒ_data、ℒ_kernel（同轴同色）｜ ℒ_phys、ℒ_reg
  all_handles = [patch_a, patch_b, h_a2[0], h_a2[1], h_a[0], h_a3[0]]
  all_labels = ['Forward Phase', 'Inverse Phase', l_a2[0], l_a2[1], l_a[0], l_a3[0]]
  leg1 = ax_a3.legend(all_handles, all_labels, loc='upper right', ncol=3, frameon=True,
                      facecolor='white', edgecolor='#888888', framealpha=1.0,
                      borderaxespad=0.2)                  # 上移 0.85 mm：周期 3 末 L_phys 的峰离图例远一点
  leg1.get_frame().set_linewidth(0.5)
  leg1.set_zorder(100)
  ax_a.set_title('(a) Training Loss', loc='left', pad=16)

  # --- (b) ---
  is_step_b = (steps == 'Step B')
  accumulated_b = np.cumsum(is_step_b)
  valid = ~np.isnan(n_rmse) & is_step_b
  valid_idx = np.where(valid)[0]

  b_blocks = [(s, e0, e1) for s, e0, e1 in step_blocks(epochs, steps) if s == 'Step B']
  blocks_original = [(e0, e1) for _, e0, e1 in b_blocks]
  first_b = np.flatnonzero(is_step_b & ~np.r_[True, is_step_b[:-1]])
  blocks_mapped = [(int(accumulated_b[i]), int(accumulated_b[j])) for i, j in
                   zip(first_b, np.r_[first_b[1:] - 1, len(epochs) - 1])]
  assert len(blocks_mapped) == 3

  plot_x, plot_rmse, plot_nse = [], [], []
  for i in range(len(valid_idx)):
      idx = valid_idx[i]
      if i > 0 and epochs[idx] - epochs[valid_idx[i - 1]] > 100:       # 跨段处断开
          plot_x.append(accumulated_b[valid_idx[i - 1]] + 1)
          plot_rmse.append(np.nan)
          plot_nse.append(np.nan)
      plot_x.append(accumulated_b[idx])
      plot_rmse.append(n_rmse[idx])
      plot_nse.append(n_nse[idx])

  ax_b.plot(plot_x, plot_rmse, color=SEMANTIC_COLORS['error'], lw=1.0, label='RMSE')
  ax_b.set_ylabel(r'RMSE ($\times 10^{-3}$ s m$^{-1/3}$)', color=SEMANTIC_COLORS['error'])
  ax_b.tick_params(axis='y', labelcolor=SEMANTIC_COLORS['error'])
  ax_b.set_ylim(*YLIM_B['rmse'])                                          # ×10⁻³；曲线 4.5–11.0
  ax_b.set_yticks(np.arange(0, YLIM_B['rmse'][1] + 1e-9, 0.002))
  ax_b.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x * 1000:.0f}'))   # 0, 2, …, 12
  ax_b.grid(True, which='major', axis='both', color='black', linewidth=0.5, alpha=0.09, zorder=0)

  ax_b2 = ax_b.twinx()
  ax_b2.plot(plot_x, plot_nse, color=SEMANTIC_COLORS['esmda'], lw=1.0, label='NSE')
  ax_b2.set_ylabel('NSE', color=SEMANTIC_COLORS['esmda'])
  ax_b2.tick_params(axis='y', labelcolor=SEMANTIC_COLORS['esmda'])
  ax_b2.spines['right'].set_visible(True)
  ax_b2.spines['right'].set_color('black')
  ax_b2.spines['right'].set_linewidth(0.5)
  ax_b2.set_ylim(*YLIM_B['nse'])
  ax_b2.set_yticks(np.round(np.arange(YLIM_B['nse'][1], YLIM_B['nse'][0] + 1e-6, 0.2), 10))
  ax_b2.grid(False)

  for i in range(1, len(blocks_mapped)):
      ax_b.axvline(x=blocks_mapped[i][0], color='black', linestyle='--', lw=1.0, alpha=0.8, zorder=0)
  for i in range(len(blocks_original) - 1):
      ax_a.axvline(x=blocks_original[i][1] + 1, color='black', linestyle='--', lw=1.0, alpha=0.8, zorder=0)
  # 累计耗时标在 Step A 左下角，避免遮挡 Step B 的核项与正则项。
  step_a_starts = [e0 for st, e0, _ in step_blocks(epochs, steps) if st == 'Step A']
  assert len(step_a_starts) == len(CYCLE_EPOCHS) == 3, step_a_starts
  time_labels = []
  for x_lab, epoch_end in zip(step_a_starts, CYCLE_EPOCHS):
      # 右移 10 pt：上一段 Step B 的曲线终点落在 x = 分界线处、L_phys 开头有下探点，不留白会贴着标注的左缘
      time_labels.append(ax_a.annotate(
          f'Train Time:\n{times[epoch_end]}', xy=(x_lab, 0.02), xycoords=ax_a.get_xaxis_transform(),
          xytext=(10, 0), textcoords='offset points', ha='left', va='bottom', color='black',
          fontsize=8, multialignment='left', zorder=10, annotation_clip=False))

  lines_b, labels_b = ax_b.get_legend_handles_labels()
  lines_b2, labels_b2 = ax_b2.get_legend_handles_labels()
  leg2 = ax_b.legend(lines_b + lines_b2, labels_b + labels_b2, loc='upper right', frameon=False)
  leg2.set_zorder(100)

  ax_b.set_xlim(0, accumulated_b[-1])
  ax_b.set_xlabel('Inverse Phase Epoch')
  ax_b.tick_params(labelbottom=True)
  for lbl in ax_b.xaxis.get_major_ticks():
      lbl.label1.set_ha('center')
  ax_b.xaxis.get_major_ticks()[-1].label1.set_ha('right')
  ax_b.set_title('(b) Post-Evaluation of Inversion Metrics', loc='left')

  # --- 每段 Step B 末尾的 RMSE / NSE 标注（都在分界线左侧、右对齐）---
  # 三个周期统一偏移 5 pt，由 audit_panel 核对。
  NSE_OFF = [(-5, 5)] * 3
  RMSE_OFF = [(-5, 5, 'bottom')] * 3
  labels, b_labels = {}, []
  for blk_idx, (m_start, m_end) in enumerate(blocks_mapped):
      blk_valid = [vi for vi in valid_idx if m_start <= accumulated_b[vi] <= m_end]
      assert blk_valid, blk_idx
      last_i = blk_valid[-1]
      bx = accumulated_b[last_i]
      rmse_val = n_rmse[last_i]
      rmse_exp = int(np.floor(np.log10(rmse_val)))
      box = dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.0)
      x_off, y_off, va = RMSE_OFF[blk_idx]
      t_r = ax_b.annotate(f'RMSE={rmse_val / 10 ** rmse_exp:.1f}E{rmse_exp}', xy=(bx, rmse_val), xytext=(x_off, y_off),
                           textcoords='offset points', color=SEMANTIC_COLORS['error'], ha='right', va=va,
                           bbox=box, clip_on=False)
      nse_val = n_nse[last_i]
      x_off, y_off = NSE_OFF[blk_idx]
      t_n = ax_b2.annotate(f'NSE={nse_val:.3f}', xy=(bx, nse_val), xytext=(x_off, y_off),
                            textcoords='offset points', color=SEMANTIC_COLORS['esmda'], ha='right',
                            va='bottom', bbox=box, clip_on=False)
      labels[CYCLE_EPOCHS[blk_idx]] = (f'RMSE={rmse_val / 10 ** rmse_exp:.1f}E{rmse_exp}', f'NSE={nse_val:.3f}')
      b_labels.append((t_r, t_n))

  for label in ax_a.get_xticklabels():                   # 白底，不被映射带盖住
      label.set_bbox(dict(facecolor='white', edgecolor='none', alpha=1.0, pad=1.5))
  ax_a.xaxis.label.set_bbox(dict(facecolor='white', edgecolor='none', alpha=1.0, pad=1.5))

  all_step_blocks = step_blocks(epochs, steps)
  cycles_info, cycle_num = [], 0
  for bi in range(len(all_step_blocks) - 1):
      if all_step_blocks[bi][0] == 'Step A' and all_step_blocks[bi + 1][0] == 'Step B':
          cycle_num += 1
          cyc_start, cyc_end = all_step_blocks[bi][1], all_step_blocks[bi + 1][2]
          ax_a.text((cyc_start + cyc_end) / 2, 1.03, f'Cycle {cycle_num}', transform=ax_a.get_xaxis_transform(),
                    ha='center', va='bottom', color='#555555', fontstyle='italic')
          cycles_info.append((cyc_start, cyc_end))

  x_m = np.linspace(0.0, 10000.0, 500)
  n_true = n_true_on(x_m)
  stages = [('Cycle 1', np.load(os.path.join(RUN, 'n_pred_epoch_8000.npy'), allow_pickle=False).ravel()),
            ('Cycle 2', np.load(os.path.join(RUN, 'n_pred_epoch_16000.npy'), allow_pickle=False).ravel()),
            ('Cycle 3', np.load(os.path.join(RUN, 'n_pred_epoch_24000.npy'), allow_pickle=False).ravel())]
  nse_stages = [nse_of(p, n_true) for _, p in stages]
  # 周期快照的 NSE 应与 (b) 里各段末的标注一致（标注取自段末前 50 步的记录，容差 1e-3）
  for k in range(3):
      assert abs(nse_stages[k] - float(labels[CYCLE_EPOCHS[k]][1][4:])) < 1e-3, (k, nse_stages[k], labels)
  for (name, p), v in zip(stages, nse_stages):
      print(f'  {name:14s} NSE {v:.4f}  peak {p.max():.4f}  min {p.min():.4f}')

  # 列宽按各 cycle 在上图里的全局 epoch 跨度分配，cycle 之间留一列间隔
  n_cycles = len(stages)
  cycle_widths = [c[1] - c[0] for c in cycles_info]
  gs_cols = []
  for ci in range(n_cycles):
      gs_cols.append(cycle_widths[ci] / sum(cycle_widths))
      if ci < n_cycles - 1:
          gs_cols.append(0.03)
  gs_bot = GridSpec(2, len(gs_cols), figure=fig, top=0.30, bottom=0.06, left=LEFT, right=RIGHT,
                    width_ratios=gs_cols, wspace=0.0, height_ratios=[1.2, 0.5], hspace=0.25)
  err_max = max(float(np.max(np.abs(p - n_true))) for _, p in stages)
  err_lim = 0.02 * int(np.ceil(err_max / 0.02 - 1e-9))        # 误差轴上限取 0.02 的整数倍，刻度只留三个（行高约 10 mm）
  err_ticks = np.linspace(0.0, err_lim, 3)
  print(f'  最大绝对误差 {err_max:.4f}，误差轴 0–{err_lim:.2f}')
  x_km = x_m / 1000.0
  ax_comp = []
  for ci, (name, n_pred) in enumerate(stages):
      ax_c = fig.add_subplot(gs_bot[0, ci * 2])               # 跳过间隔列
      ax_e = fig.add_subplot(gs_bot[1, ci * 2], sharex=ax_c)
      ax_comp.append(ax_c)
      n_abs_err = np.abs(n_pred - n_true)
      ax_c.fill_between(x_km, n_true, n_pred, color=SEMANTIC_COLORS['error'], alpha=0.12, zorder=1)
      ax_c.plot(x_km, n_true, label='Ground Truth', **METHOD_STYLES['truth'])
      ax_c.plot(x_km, n_pred, label='FR-PINN', **METHOD_STYLES['fr_pinn'])
      ax_c.axvline(x=XC_KM, color=SEMANTIC_COLORS['guide'], ls=':', lw=0.5, alpha=0.6, zorder=1)
      ax_c.set_title(f'({chr(ord("c") + ci)}) {name}', loc='left', pad=3)
      ax_c.set_ylim(0.02, 0.10)
      ax_c.set_yticks([0.04, 0.06, 0.08, 0.10])
      if ci == 0:
          ax_c.set_ylabel("Manning's $n$" + UNIT)
      else:
          ax_c.set_yticklabels([])
          ax_c.tick_params(axis='y', length=0)
      plt.setp(ax_c.get_xticklabels(), visible=False)
      ax_c.tick_params(axis='x', length=2)

      ax_e.bar(x_km, n_abs_err, width=0.025, color=SEMANTIC_COLORS['error'], alpha=0.7, zorder=2)
      ax_e.axvline(x=XC_KM, color=SEMANTIC_COLORS['guide'], ls=':', lw=0.5, alpha=0.6, zorder=1)
      ax_e.set_title(f'({chr(ord("c") + n_cycles + ci)})', loc='left', pad=1)
      ax_e.set_ylim(0, err_lim)
      ax_e.set_yticks(err_ticks)
      ax_e.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.3f}'))
      if ci == 0:
          ax_e.set_ylabel(r'$|\hat{n} - n|$' + UNIT)
      else:
          ax_e.set_yticklabels([])
          ax_e.tick_params(axis='y', length=0)
      ax_e.set_xlim(0, 10)
      ax_e.set_xticks([0, 5, 10])

      for ax_cur in (ax_c, ax_e):
          for spine in ax_cur.spines.values():
              spine.set_linewidth(0.5)
          ax_cur.grid(True, which='major', axis='y', color='black', linewidth=0.5, alpha=0.05, zorder=0)

  ax_comp[0].legend(loc='upper right', frameon=False, handlelength=1.5)      # 位置(c) 内右上
  fig.text(0.5, 0.01, 'Distance (km)', ha='center')

  # --- 映射带：(a) 里各段 Step B 的全局 epoch 范围 ↔ (b) 的横轴 ---
  fig.canvas.draw()
  trans_a, trans_b = ax_a.get_xaxis_transform(), ax_b.get_xaxis_transform()
  inv_fig = fig.transFigure.inverted()
  for blk_idx, (o_start, o_end) in enumerate(blocks_original):
      m_start, m_end = blocks_mapped[blk_idx]
      p1 = inv_fig.transform(trans_a.transform((o_start, 0)))
      p2 = inv_fig.transform(trans_a.transform((o_end, 0)))
      p3 = inv_fig.transform(trans_b.transform((m_end, 1)))
      p4 = inv_fig.transform(trans_b.transform((m_start, 1)))
      band = Polygon([p1, p2, p3, p4], closed=True, facecolor=step_b_color, alpha=0.25,
                     edgecolor=SEMANTIC_COLORS['anomaly'], linewidth=0.5, linestyle='-',
                     transform=fig.transFigure, zorder=-50)
      fig.add_artist(band)

  r_ = fig.canvas.get_renderer()
  pad = fig.dpi / 72.0                                            # 1 pt 的显示单位数
  ok_a, lay_a = audit_panel(
      '(a)', fig, [(ax_a, True), (ax_a2, True), (ax_a3, False)],
      [('L_phys', ax_a, epochs, l_pde), ('L_data', ax_a2, epochs, l_data_total),
       ('L_kernel', ax_a2, epochs, l_kernel), ('L_reg', ax_a3, epochs, l_reg_total)],
      [('图例', leg1.get_window_extent(r_))]
      + [(f'耗时标注{k + 1}', t.get_window_extent(r_)) for k, t in enumerate(time_labels)])
  b_obs = []
  for t_r, t_n in b_labels:                                       # 标注自带 1 pt 的白底，白底同样会盖线
      for t in (t_r, t_n):
          bb = t.get_window_extent(r_)
          b_obs.append((t.get_text(), mtransforms.Bbox.from_bounds(bb.x0 - pad, bb.y0 - pad, bb.width + 2 * pad,
                                                                   bb.height + 2 * pad)))
  ok_b, lay_b = audit_panel(
      '(b)', fig, [(ax_b, False), (ax_b2, False)],
      [('RMSE', ax_b, np.array(plot_x), np.array(plot_rmse)), ('NSE', ax_b2, np.array(plot_x), np.array(plot_nse))],
      b_obs, pair=('RMSE', 'NSE'))
  ok = check_layout(fig, 'fig04_u2') and ok_a and ok_b
  stem = os.path.join(OUTDIR, 'fig04_convergence_u2')
  import json
  with open(stem + '.layout.json', 'w', encoding='utf-8') as fh:      # 供 check_wrr_figs.py 核对
    json.dump(dict(clear_mm_min=CLEAR_MM, panels={'a': lay_a, 'b': lay_b}), fh, indent=1, ensure_ascii=False)
  save_figure(fig, stem)
  SIGMA = '\u03c3'
  write_caption(stem, rf"""
Figure 4. Alternating training and inversion diagnostics for the standard Gaussian case (seed 42) under the
protocol of this study: nine stations with noisy depth and velocity series ({SIGMA}$_h$ = 3 mm,
{SIGMA}$_u$ = 0.01 m s$^{{-1}}$), a background initial field and the depth and velocity series at the two
ends. (a) Training-loss history over the full alternating schedule; the loss fluctuations are induced by RAR
resampling. The data loss has two parts on the same (right-hand inner) axis: $\mathcal{{L}}_{{data}}$ (w/o
$\mathcal{{L}}_{{\mathrm{{kernel}}}}$), the sum of the station, initial-condition, boundary and time-derivative terms (whitened by
the observation errors), is active in the forward phase; $\mathcal{{L}}_{{data}}$ ($\mathcal{{L}}_{{\mathrm{{kernel}}}}$), the kernel
data term, is active only in the inverse phase (dashed). $\mathcal{{L}}_{{phys}}$ is the physics-residual loss and
$\mathcal{{L}}_{{reg}}$ the regularization loss of the inverse phase. (b) RMSE (left axis) and NSE (right axis,
increasing downward) of the roughness after every 50 inverse-phase epochs. (c--e) Recovered roughness profiles after Cycles 1--3 and
(f--h) the corresponding absolute roughness errors. Manning's $n$, the absolute roughness error and the RMSE are
in s~m$^{{-1/3}}$; the RMSE axis is scaled by $10^{{-3}}$. The NSE of the recovered profile is
{nse_stages[0]:.3f}, {nse_stages[1]:.3f} and {nse_stages[2]:.3f} after Cycles 1--3. Training times are mean
$\pm$ standard deviation over the 32 timed runs of the eight cases (four seeds each, trained one at a time on
an NVIDIA GeForce RTX 4070 Ti), measured from the start of a run to the end of each cycle: {times[8000]},
{times[16000]} and {times[24000]}.
""")
  print('  版面自检通过' if ok else '  版面自检未通过')


if __name__ == '__main__':
  main()
