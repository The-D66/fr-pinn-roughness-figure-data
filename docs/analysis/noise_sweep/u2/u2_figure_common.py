"""U2 图件的公共部分（2026-11-25）：风格、AGU 尺寸合同、数据装载、指标、按画布原尺寸导出。

风格基线取 plot/nature_style.py：Times New Roman 8 pt、四边框、内向刻度、语义配色。
尺寸按 AGU Graphics Guidelines：整页宽 170 mm，高度不超过 228 mm，图内文字 8 pt，所有线不细于 0.5 pt。
矢量 PDF 是主文件；位图预览 600 ppi（170 mm 宽对应 4016 px，是 AGU 允许范围 2008–4016 px 的上限）。

指标口径与各汇总表相同，装载时逐格交叉核对：
  * 位置试验（E 轮）同 u2/make_u2e_table.py。FR 取 obsfit 后的 json 值，并用最终剖面重算核对；
    4D-Var 的估计场先过 conc 门控（阈值取 data/settings.txt 的 GATE）再算指标；
    pk = |pk_win − 1|，固定监测窗 3200–5200 m 内没有合格峰时取 |峰值误差| / A；loc = |argmax − μ|。
  * 架构消融（B 轮）同 u2/make_u2bc_table.py：obsfit 后的 json 值与剖面，监测窗同上，x_c = 4200 m。
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))              # .../noise_sweep/u2
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
DATA = os.path.join(HERE, 'data')
FIGDIR = os.path.join(HERE, 'figures_u2')
for _p in (os.path.join(ROOT, 'src'), os.path.join(ROOT, 'plot')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from noise_metrics import N_BASE, evaluate_profile  # noqa: E402
from nature_style import COLORS, SEMANTIC_COLORS, apply_style  # noqa: E402

# ── 尺寸合同（AGU）──────────────────────────────────────────────────────────
MM = 1 / 25.4
AGU_FULL_W = 170 * MM          # 整页宽 170 mm
AGU_MAX_H = 228 * MM           # 高度上限 228 mm
PREVIEW_DPI = 600              # 位图预览 600 ppi

# ── 配色（全部取自 nature_style 的语义配色）────────────────────────────────
C_FR = SEMANTIC_COLORS['fr_pinn']      # '#e24b32'
C_DA = SEMANTIC_COLORS['4dvar']        # '#59abc0'
C_ES = SEMANTIC_COLORS['esmda']        # '#42557a'
C_TRUTH = SEMANTIC_COLORS['truth']
C_GUIDE = SEMANTIC_COLORS['guide']     # '#8A8A8A'
C_NOFFE = COLORS['purple']             # '#AA3377'，消融图里"去掉 FFE 的状态网"
C_BASE = COLORS['blue']                # '#4477AA'


def tint(hex_color: str, f: float) -> str:
  """把颜色向白色混合，f 是白色的占比（0 = 原色，1 = 纯白）。"""
  h = hex_color.lstrip('#')
  r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
  mix = lambda c: int(round(c + (255 - c) * f))  # noqa: E731
  return f'#{mix(r):02X}{mix(g):02X}{mix(b):02X}'


C_FR_SEED = tint(C_FR, 0.58)           # 各 seed 的浅红
C_DA_SEED = tint(C_DA, 0.50)           # 各 seed 的浅青


def use_style() -> None:
  """nature_style 的 rcParams，外加 AGU 的线宽下限与可编辑 SVG 文字。"""
  apply_style()
  mpl.rcParams.update({
      'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
      'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
      'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,   # AGU：所有线不细于 0.5 pt
      'svg.fonttype': 'none',
  })


def save_figure(fig, stem: str, dpi_png: int = PREVIEW_DPI) -> None:
  """按画布原尺寸导出 PDF + SVG + PNG。

  nature_style 的 rcParams 里 savefig.bbox = 'tight'，导出时会被裁边或撑大，宽度就不再是 170 mm。
  这里显式传入画布本身的包围盒，保证成品的物理尺寸等于 figsize。
  """
  os.makedirs(os.path.dirname(stem), exist_ok=True)
  w, h = fig.get_size_inches()
  bbox = mtransforms.Bbox.from_bounds(0.0, 0.0, w, h)
  for ext in ('pdf', 'svg'):
      fig.savefig(f'{stem}.{ext}', bbox_inches=bbox, facecolor='white')
  fig.savefig(f'{stem}.png', dpi=dpi_png, bbox_inches=bbox, facecolor='white')
  print(f'  saved {os.path.relpath(stem, ROOT)}.pdf/.svg/.png  '
        f'canvas {w / MM:.1f} × {h / MM:.1f} mm, PNG {dpi_png} ppi')


def panel_label(ax, letter: str, x: float = 0.0, y: float = 1.01, **kw) -> None:
  """面板标号：左上角、轴框外，8 pt 粗体，AGU 的小写字母。"""
  ax.text(x, y, f'({letter})', transform=ax.transAxes, ha='left', va='bottom',
          fontsize=8, fontweight='bold', **kw)


def align_blocks(fig, blocks, extend=None) -> None:
  """把上下几行的图框竖直边缘对齐（constrained layout 排好版之后、save_figure 之前调用）。

  constrained layout 逐行计算留白，各行左侧刻度、轴标题的宽度不同，上下两行的图框就会错开一两毫米。
  blocks[行][段] = 该行该段里的坐标轴列表（段与段之间是列间空隙，如左侧面板组 | 右侧面板组）。
  每段的左右边缘在各行之间取平均，整体的最左、最右取各行的极值；每行每段内部的坐标轴按同一比例横向缩放、平移。
  挂在这些坐标轴上的图例（bbox_to_anchor 用坐标轴坐标）、色条（须一并列入）、轴外文字随坐标轴移动。
  extend[行][段] = 该段右侧还要算进宽度的文字对象（如右置的纵轴标题）的列表，可省略。调用后关闭自动排版。
  """
  fig.canvas.draw()
  fig.set_layout_engine('none')
  fw = fig.get_figwidth() * fig.dpi
  x0 = np.array([[min(ax.get_position().x0 for ax in seg) for seg in row] for row in blocks])
  x1 = np.array([[max(ax.get_position().x1 for ax in seg) for seg in row] for row in blocks])
  for r, row in enumerate(blocks):
    for b, seg in enumerate(row):
      for artist in ((extend or [[[] for _ in row] for row in blocks])[r][b]):
        x1[r, b] = max(x1[r, b], artist.get_window_extent().x1 / fw)
  t0, t1 = x0.mean(axis=0), x1.mean(axis=0)
  t0[0], t1[-1] = x0[:, 0].min(), x1[:, -1].max()
  for r, row in enumerate(blocks):
    for b, seg in enumerate(row):
      s = (t1[b] - t0[b]) / (x1[r, b] - x0[r, b])
      for ax in seg:
        p = ax.get_position()
        ax.set_position([t0[b] + (p.x0 - x0[r, b]) * s, p.y0, p.width * s, p.height])


# ── 网格与真值 ─────────────────────────────────────────────────────────────
XG = np.linspace(0.0, 10000.0, 500)    # 反演与评估用的 500 点全域网格（m）
SEEDS = (42, 43, 44, 48, 49)
XC = 4200.0

with open(os.path.join(DATA, 'settings.txt')) as _fh:
    FROZEN = dict(ln.strip().split('=', 1) for ln in _fh if '=' in ln)
GATE = float(FROZEN['GATE'])


def conc_of(n: np.ndarray) -> float:
  d = np.abs(np.diff(n))
  k = max(1, len(d) // 10)
  return float(np.sort(d)[-k:].sum() / d.sum())


def gate(n: np.ndarray) -> tuple[np.ndarray, bool]:
  """conc 门控（同 make_u2e_table.da_metrics）：conc < GATE 时做 σ_m = 300 m 的低通。"""
  n = np.asarray(n, float).ravel()
  g = conc_of(n) < GATE
  return (gaussian_filter1d(n, 300.0 / 20.0, mode='nearest') if g else n), bool(g)


def same_as_json(v: np.ndarray, j: np.ndarray) -> bool:
  """重算值与 json 值是否一致。json 存的是舍入后的数：NSE/KGE/pk 为 4 位有效数字，loc 保留 1 位小数。"""
  tol = np.array([1e-3, 1e-3, 1e-3, 0.06])
  return bool(np.all(np.abs(np.asarray(v) - np.asarray(j)) <= tol))


def four_metrics(n: np.ndarray, n_true: np.ndarray, amplitude: float, x_c: float) -> np.ndarray:
  """NSE / KGE / pk / loc，与各表同式：pk = |pk_win − 1|（监测窗 3200–5200 m 内没有合格峰时取
  |峰值误差| / A），loc = |argmax − x_c|。"""
  m = evaluate_profile(n, n_true, XG, amplitude)
  pk = abs(m['pk_win'] - 1) if not m['pk_win_nopeak'] else abs(m['dn_max_abs']) / amplitude
  return np.array([m['nse'], m['kge'], pk, abs(m['argmax_pred_m'] - x_c)])


# ── 位置试验（E 轮）─────────────────────────────────────────────────────────
A_POS, SIG_POS = 0.05, 300.0           # 高斯 standard：幅值 0.05，σ = 300 m
POSITIONS = [500.00, 901.70, 1000.00, 1150.00, 1400.00, 2360.68, 2500.00, 3000.00,
             4200.00, 4721.36, 5500.00, 6180.34, 8541.02, 8600.00, 9000.00, 9500.00]
REACH_OF = {500.00: '盲域', 901.70: '盲域', 9500.00: '盲域',
            1000.00: '边界带', 1150.00: '边界带', 1400.00: '边界带',
            8541.02: '边界带', 8600.00: '边界带', 9000.00: '边界带'}
POSITION_LABEL = ['0.5', '0.9', '1.0', '1.15', '1.4', '2.36', '2.5', '3.0',
                  '4.2', '4.72', '5.5', '6.18', '8.54', '8.6', '9.0', '9.5']


def mutag(mu: float) -> str:
  return 'mu' + f'{mu:.2f}'.replace('.', 'p')


def truth_position(mu: float, x: np.ndarray = XG) -> np.ndarray:
  return A_POS * np.exp(-((x - mu) ** 2) / (2 * SIG_POS ** 2)) + N_BASE


def load_position_experiment() -> dict:
  """16 位置 × 5 seeds × {FR-PINN, 4D-Var} 的四项指标与最终剖面（全部 320 个 run，不抽样）。

  返回：mu (16,)；fr、da (16, 5, 4) 指标；fr_prof、da_prof (16, 5, 500) 最终剖面；
  fr_meta (16, 5) 的 [conc, gated, s, route]；da_gated (16, 5)。
  """
  mu = np.array(POSITIONS)
  np_, ns = len(mu), len(SEEDS)
  fr = np.full((np_, ns, 4), np.nan); da = np.full((np_, ns, 4), np.nan)
  fr_prof = np.full((np_, ns, 500), np.nan); da_prof = np.full((np_, ns, 500), np.nan)
  fr_meta = np.full((np_, ns, 3), np.nan); fr_gate = np.zeros((np_, ns), bool)
  da_gated = np.zeros((np_, ns), bool); route = np.full((np_, ns), '', dtype=object)
  routing = {}
  rp = os.path.join(DATA, 'routing_e.tsv')
  if os.path.exists(rp):
      for ln in open(rp).read().splitlines()[1:]:
          p = ln.split('\t')
          routing[(p[1], int(p[2]))] = p[5]
  for i, m in enumerate(mu):
      t = mutag(m); nt = truth_position(m)
      for j, s in enumerate(SEEDS):
          jr = json.load(open(os.path.join(DATA, 'e', f'u2e_pos{t}_s{s}.json')))
          fr[i, j] = [jr['nse'][1], jr['kge'][1], jr['pk'][1], jr['loc'][1]]
          prof = np.load(os.path.join(DATA, 'e', f'u2e_pos{t}_s{s}_npred.npy')).ravel().astype(float)
          fr_prof[i, j] = prof
          fr_meta[i, j] = [jr['conc'], float(jr['gated']), jr['s']]
          fr_gate[i, j] = bool(jr['gated'])
          route[i, j] = routing.get((t, s), 'd42-reuse' if m == XC else '?')
          # 交叉核对：用最终剖面（FR 不再门控）重算，须与 json 一致
          v = four_metrics(prof, nt, A_POS, m)
          if not same_as_json(v, fr[i, j]):
              raise AssertionError(f'FR json 与剖面重算不一致: mu={m} s={s} json={fr[i, j]} re={v}')
          raw = np.load(os.path.join(DATA, 'e', 'da', f'u2eda_pos{t}_s{s}_npred.npy')).ravel().astype(float)
          g, was_gated = gate(raw)
          da_gated[i, j] = was_gated
          da_prof[i, j] = g
          da[i, j] = four_metrics(g, nt, A_POS, m)
  assert np.isfinite(fr).all() and np.isfinite(da).all(), 'E 轮数据不全'
  return dict(mu=mu, fr=fr, da=da, fr_prof=fr_prof, da_prof=da_prof,
              fr_meta=fr_meta, fr_gate=fr_gate, da_gated=da_gated, route=route)


# ── 架构消融（B 轮）─────────────────────────────────────────────────────────
# (标签, 状态网, 参数网, 优化方式)。标签 aXYZ：X = 状态网（0 FFE，1 raw），Y = 参数网（0 RBF，1 MLP），
# Z = 优化（0 交替，1 联合）。核项只在"RBF 参数网 + 交替"的格里构建。
ABLATION = [('base', 'FFE', 'RBF', 'alternating'), ('a100', 'raw', 'RBF', 'alternating'),
            ('a001', 'FFE', 'RBF', 'joint'), ('a101', 'raw', 'RBF', 'joint'),
            ('a010', 'FFE', 'MLP', 'alternating'), ('a110', 'raw', 'MLP', 'alternating'),
            ('a011', 'FFE', 'MLP', 'joint'), ('a111', 'raw', 'MLP', 'joint')]
ABLATION_SEED = 42
ABL_CASES = [('g_std', 'Gaussian standard'), ('sq_std', 'Square standard')]
A_STD, SIG_STD = 0.05, 300.0
ABL_PAR = {'std': (0.05, 300.0), 'sharp': (0.08, 100.0)}   # (A, σ)：standard 与 sharp 异常参数，中心都在 XC


def truth_ablation(case: str, x: np.ndarray = XG) -> np.ndarray:
  """B/C 轮工况的真值（500 点采样）：高斯 A·exp，方波半宽 2σ；standard A = 0.05、σ = 300 m，
  sharp A = 0.08、σ = 100 m（与 make_u2bc_table.py 的 PAR 相同）。"""
  fam, cm = case.split('_')
  A, sg = ABL_PAR[cm]
  if fam == 'sq':
      return N_BASE + A * (np.abs(x - XC) <= 2 * sg)
  return A * np.exp(-((x - XC) ** 2) / (2 * sg ** 2)) + N_BASE


def truth_curve_fine(case: str, n: int = 20001) -> tuple[np.ndarray, np.ndarray]:
  """真值的细网格折线（供绘制）：方波边缘各重复一次，画出精确的直角。"""
  x = np.linspace(0.0, 10000.0, n)
  fam, cm = case.split('_')
  A, sg = ABL_PAR[cm]
  if fam == 'g':
      return x, truth_ablation(case, x)
  xa, xb = XC - 2 * sg, XC + 2 * sg
  x = np.sort(np.concatenate([x, [xa, xa, xb, xb]]))
  v = np.full(x.shape, N_BASE)
  v[np.searchsorted(x, xa, side='left') + 1:np.searchsorted(x, xb, side='left') + 1] = N_BASE + A
  return x, v


def _abl_tag(tag: str, case: str) -> str:
  return f'u2b_base_{case}_s{ABLATION_SEED}' if tag == 'base' else f'u2b_b_{tag}_{case}_s{ABLATION_SEED}'


def load_ablation() -> dict:
  """2 工况 × 8 格（seed 42）的四项指标（obsfit 后）、obsfit 前的 NSE、最终剖面；另带 D 轮基线配置的 5-seed NSE。"""
  out = dict(metrics={}, raw_nse={}, prof={})
  for case, _ in ABL_CASES:
      nt = truth_ablation(case)
      for tag, *_ in ABLATION:
          t = _abl_tag(tag, case)
          j = json.load(open(os.path.join(DATA, 'b', t + '.json')))
          prof = np.load(os.path.join(DATA, 'b', t + '_npred.npy')).ravel().astype(float)
          v = np.array([j['nse'][1], j['kge'][1], j['pk'][1], j['loc'][1]])
          if not same_as_json(four_metrics(prof, nt, A_STD, XC), v):
              raise AssertionError(f'B 轮 json 与剖面重算不一致: {t}')
          out['metrics'][(case, tag)] = v
          out['raw_nse'][(case, tag)] = j['nse'][0]
          out['prof'][(case, tag)] = prof
  out['base_seed_nse'] = {
      case: np.array([json.load(open(os.path.join(DATA, 'd', f'u2d_{case}_s{s}.json')))['nse'][1]
                      for s in SEEDS]) for case, _ in ABL_CASES}
  return out


# ── 机制消融（C 轮）─────────────────────────────────────────────────────────
# (机制标签, 图内短名)。基线 = D 轮 seed 42；
# 门控那一行（C5）没有训练差别：同一个 sq_std base run，门限从冻结的 0.73 改回 U1 继承的 0.70 重新分支。
MECH = [('gnoff', 'GN off'), ('kw0', 'no kernel'), ('ss', 'single-scale'), ('ana', 'analytical')]
MECH_CASES = {'gnoff': ('g_sharp', 'sq_sharp'), 'kw0': ('g_std', 'sq_std'),
              'ss': ('g_std', 'g_sharp'), 'ana': ('g_std', 'g_sharp')}
MECH_FILE = {'gnoff': 'u2c_c1_gnoff_{case}_s42', 'kw0': 'u2c_c2_kw0_{case}_s42',
             'ss': 'u2c_c3_ss_{case}_s42', 'ana': 'u2c_c4_ana_{case}_s42'}


def load_mech_ablation() -> dict:
  """C 轮 8 个消融 run 与各自基线（D 轮 seed 42）的四项指标（obsfit 后）与最终剖面；
  另带门限 0.70 的 sq_std 后验（u2a_sq_std_s42：conc 0.702 ≥ 0.70 不门控，即未低通的 base 场）。

  返回：base_metrics[case]、base_prof[case]、metrics[(mech, case)]、prof[(mech, case)]、
  gate70 = dict(metrics(4,), prof(500,), conc)。
  """
  out: dict = dict(base_metrics={}, base_prof={}, metrics={}, prof={})
  cases = sorted({c for cs in MECH_CASES.values() for c in cs})
  for case in cases:
      nt = truth_ablation(case)
      amp = ABL_PAR[case.split('_')[1]][0]
      prof = np.load(os.path.join(DATA, 'd', f'u2d_{case}_s{ABLATION_SEED}_npred.npy')).ravel().astype(float)
      j = json.load(open(os.path.join(DATA, 'd', f'u2d_{case}_s{ABLATION_SEED}.json')))
      v = np.array([j['nse'][1], j['kge'][1], j['pk'][1], j['loc'][1]])
      if not same_as_json(four_metrics(prof, nt, amp, XC), v):
          raise AssertionError(f'C 轮基线 json 与剖面重算不一致: u2d_{case}_s{ABLATION_SEED}')
      out['base_metrics'][case] = v
      out['base_prof'][case] = prof
  for mech, cs in MECH_CASES.items():
      for case in cs:
          nt = truth_ablation(case)
          amp = ABL_PAR[case.split('_')[1]][0]
          t = MECH_FILE[mech].format(case=case)
          j = json.load(open(os.path.join(DATA, 'c', t + '.json')))
          prof = np.load(os.path.join(DATA, 'c', t + '_npred.npy')).ravel().astype(float)
          v = np.array([j['nse'][1], j['kge'][1], j['pk'][1], j['loc'][1]])
          if not same_as_json(four_metrics(prof, nt, amp, XC), v):
              raise AssertionError(f'C 轮 json 与剖面重算不一致: {t}')
          out['metrics'][(mech, case)] = v
          out['prof'][(mech, case)] = prof
  ja = json.load(open(os.path.join(DATA, 'a', f'u2a_sq_std_s{ABLATION_SEED}.json')))
  pa = np.load(os.path.join(DATA, 'a', f'u2a_sq_std_s{ABLATION_SEED}_npred.npy')).ravel().astype(float)
  v = np.array([ja['nse'][1], ja['kge'][1], ja['pk'][1], ja['loc'][1]])
  if not same_as_json(four_metrics(pa, truth_ablation('sq_std'), A_STD, XC), v):
      raise AssertionError(f'门限 0.70 后验 json 与剖面重算不一致: u2a_sq_std_s{ABLATION_SEED}')
  out['gate70'] = dict(metrics=v, prof=pa, conc=float(ja['conc']))
  return out


# ── FFE 权重（E 轮；extract_ffe_u2e_weights.py 从服务器 checkpoint 提取）────
L_DOMAIN = 10000.0                 # 归一化坐标 x ∈ [0, 1] 对应的渠道长度（m）
SPATIAL_THRESHOLD = 0.05           # 只取空间频率 |Bx| 不低于此值的特征（同原图）
N_PAIRS = 64                       # Fourier 特征对数
RBF_CENTRES_M = np.linspace(0.0, 1.0, 200) * L_DOMAIN   # MultiScaleRBFParamNet(n_centers=200)，间距 50.25 m
STATIONS_M = np.arange(1000.0, 9000.1, 1000.0)          # 9 个观测站


def peak_distance_m(bx: float, mu: float) -> float:
  """异常中心到该特征空间正弦波最近一个峰的距离（m）。

  同 plot/ffe_frequency_attribution/make_peak_distance_single_column.py 的
  nearest_sine_extremum_distance_m，只把异常中心从固定的 4200 m 换成各 run 自己的位置 mu。
  """
  f = abs(float(bx))
  phase = f * mu / L_DOMAIN
  k = int(np.rint(2.0 * (phase - 0.25)))
  return abs(L_DOMAIN * (0.25 + 0.5 * k) / f - mu)


def rbf_centre_offset_m(mu: float) -> float:
  """异常中心到最近一个 RBF-MS 中心的距离（m）；中心间距 50.25 m，所以最大 25.1 m。"""
  return float(np.min(np.abs(RBF_CENTRES_M - mu)))


def station_distance_m(mu: float) -> float:
  """异常中心到最近一个观测站的距离（m）。"""
  return float(np.min(np.abs(STATIONS_M - mu)))


def load_ffe_position() -> dict:
  """E 轮 75 个 run 的 FFE 数据与逐特征表（只含 |Bx| >= SPATIAL_THRESHOLD 的特征）。

  返回：
    mu (75,)、seed (75,)，按位置、seed 排序；
    B (75, 2, 64)：第 0 行空间频率、第 1 行时间频率（同一个 seed 在各位置上相同）；
    w (75, 64)：各特征对的权重 W1_norm[:64] + W1_norm[64:]，除以本 run 64 个特征对的均值；
    feat_mu、feat_seed、feat_pair、feat_w、feat_d：逐特征表的各列，d 是峰到异常的距离（m）。
  """
  path = os.path.join(DATA, 'ffe_u2e', 'ffe_u2e_weights.jsonl')
  runs = [json.loads(ln) for ln in open(path)]
  expected = {(mu, seed) for mu in POSITIONS if mu != 5500 for seed in SEEDS}
  assert len(runs) == len(expected) and {(r['mu'], r['seed']) for r in runs} == expected and all('B' in r for r in runs), \
      f'FFE 数据不全：{len(runs)} 条，其中缺 B 的 {sum("B" not in r for r in runs)} 条'
  runs.sort(key=lambda r: (r['mu'], r['seed']))
  mu = np.array([r['mu'] for r in runs]); seed = np.array([r['seed'] for r in runs])
  B = np.array([r['B'] for r in runs], dtype=float)
  W = np.array([r['W1_norm'] for r in runs], dtype=float)
  pair_w = W[:, :N_PAIRS] + W[:, N_PAIRS:]
  w = pair_w / pair_w.mean(axis=1, keepdims=True)
  fm, fs, fp, fw, fd = [], [], [], [], []
  for i in range(len(runs)):
    for j in range(N_PAIRS):
      if abs(B[i, 0, j]) < SPATIAL_THRESHOLD:
          continue
      fm.append(mu[i]); fs.append(seed[i]); fp.append(j); fw.append(w[i, j])
      fd.append(peak_distance_m(B[i, 0, j], mu[i]))
  return dict(mu=mu, seed=seed, B=B, w=w, feat_mu=np.array(fm), feat_seed=np.array(fs),
              feat_pair=np.array(fp), feat_w=np.array(fw), feat_d=np.array(fd))


# ── FFE：波峰位置、位置分组（两张 FFE 图共用）────────────────────────────────
def nearest_crest_m(bx, mu: float):
  """该特征空间正弦波离 mu 最近的一个峰的位置（m，可能在渠道之外）；bx 可以是数组。"""
  f = np.abs(np.asarray(bx, float))
  k = np.rint(2.0 * (f * mu / L_DOMAIN - 0.25))
  return L_DOMAIN * (0.25 + 0.5 * k) / f


def extrema_in_reach_m(bx: float) -> np.ndarray:
  """该特征空间正弦波 sin(2π f x/L) 落在渠道 [0, L] 内的全部极值点位置（m），由上游往下游排列。

  极值点在 x = L (0.25 + k/2)/f，k = 0, 1, …：k 为偶数是波峰（正弦 = +1），k 为奇数是波谷（正弦 = −1）。
  原图的"最近波峰"（make_peak_distance_single_column.nearest_sine_extremum_distance_m）取的就是这组点里离异常最近的一个，
  峰、谷不分。第一个极值点 λ/4 < L 要求 f ≥ 0.25；第二个 3λ/4 < L 要求 f ≥ 0.75。
  """
  f = abs(float(bx))
  k = np.arange(0, np.floor(2.0 * f - 0.5) + 1.0 - 1e-9) if f >= 0.25 else np.array([])   # 0 ≤ 0.25 + 0.5k ≤ f；k = 0 … floor(2f − 0.5)
  return L_DOMAIN * (0.25 + 0.5 * k) / f


BANDS = ((0.0, 6180.34, r'$x_c$ ≤ 6.18 km'), (8541.02, 9500.00, r'$x_c$ ≥ 8.54 km'))   # 两组异常位置（m）及名称
C_BAND = (C_BASE, COLORS['orange'])                 # 两组的配色：蓝、橙


def band_of(mu: float) -> int:
  """位置属于哪一组：0 = x_c ≤ 6.18 km，1 = x_c ≥ 8.54 km。"""
  return 0 if mu <= BANDS[0][1] else 1


def load_depth_response() -> dict:
  """16 个位置的水深响应 Δh(x, t = 7200 s) = 真值解减 A = 0 基态解的终时刻水深（m，100 m 采样），连同基态的水深 h0、流速 u0。

  数据由 extract_depth_response.py 从服务器真值缓存算出（与 U2 E 轮用的是同一批文件）。
  返回：mu (16,) 升序、x (101,) m、dh (16, 101) m、h0 (101,) m、u0 (101,) m/s。
  """
  base = np.loadtxt(os.path.join(DATA, 'ffe_u2e', 'depth_response_base.csv'), delimiter=',', skiprows=1)
  rec = np.loadtxt(os.path.join(DATA, 'ffe_u2e', 'depth_response_dh.csv'), delimiter=',', skiprows=1)
  mu, x = np.unique(rec[:, 0]), base[:, 0]
  assert rec.shape[0] == len(POSITIONS) * len(x) and np.allclose(mu, sorted(POSITIONS)) \
      and np.allclose(np.unique(rec[:, 1]), x), '水深响应数据不全'
  return dict(mu=mu, x=x, dh=rec[:, 2].reshape(len(mu), len(x)), h0=base[:, 1], u0=base[:, 2])
