"""
Nature 期刊统一绘图样式模块 v2
所有绘图脚本应 import 本模块以获得一致的学术出版风格。

v2 变更:
  - 四面 spines 全部显示（top/right/left/bottom）
  - ticks 四面显示，方向朝内
  - 新增 snap_axis_limits(): 将坐标轴首尾对齐到 major tick
  - 新增 style_twin_axis(): 双 Y 轴着色（ticks/labels 不同色，spines 保持黑色）
  - 新增 dual_save(): 同时输出 PDF + PNG (1000 DPI)

用法：
    from nature_style import apply_style, COLORS, SINGLE_COL, DOUBLE_COL
    from nature_style import snap_axis_limits, dual_save
    apply_style()
"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np
import os

# ============================================================
# 图幅尺寸（Nature 规范）
# ============================================================
SINGLE_COL = 89 / 25.4  # 89 mm → 3.504 inch（单栏）
ONE_HALF_COL = 140 / 25.4  # 140 mm → 5.512 inch（1.5 栏）
DOUBLE_COL = 183 / 25.4  # 183 mm → 7.205 inch（双栏）

# ============================================================
# 色盲友好调色板（Tol Bright，经 Nature 推荐）
# ============================================================
COLORS = {
    'blue': '#4477AA',
    'cyan': '#66CCEE',
    'green': '#228833',
    'yellow': '#CCBB44',
    'red': '#EE6677',
    'purple': '#AA3377',
    'grey': '#BBBBBB',
    'black': '#000000',
    'orange': '#EE7733',
    # 辅助色（用于渐变/填充）
    'light_blue': '#88CCEE',
    'light_red': '#FFAABB',
    'light_green': '#AADDAA',
    'dark_blue': '#004488',
    'dark_red': '#BB4444',
}

# Semantic palette used across manuscript figures. Keep method colors here
# instead of redefining them in individual plotting scripts.
SEMANTIC_COLORS = {
    'truth': '#000000',
    'fr_pinn': '#e24b32',
    'pinn': '#169482',
    'pure_pinn': '#169482',
    '4dvar': '#59abc0',
    'esmda': '#42557a',
    'error': '#AA3377',
    'sensor': '#8A8A8A',
    'guide': '#8A8A8A',
    'anomaly': '#CCBB44',
    'inactive': '#D9D9D9',
}

METHOD_ZORDER = {
    'fr_pinn': 10,
    'truth': 9,
    'pinn': 7,
    'pure_pinn': 7,
    '4dvar': 6,
    'esmda': 5,
    'guide': 1,
    'fill': 0,
}

METHOD_STYLES = {
    'truth':
        dict(
            color=SEMANTIC_COLORS['truth'],
            ls='-',
            lw=2,
            alpha=1.0,
            zorder=METHOD_ZORDER['truth']
        ),
    'fr_pinn':
        dict(
            color=SEMANTIC_COLORS['fr_pinn'],
            ls='-',
            lw=1.95,
            alpha=0.95,
            zorder=METHOD_ZORDER['fr_pinn']
        ),
    'pinn':
        dict(
            color=SEMANTIC_COLORS['pinn'],
            ls='--',
            lw=1.3,
            alpha=0.9,
            zorder=METHOD_ZORDER['pinn']
        ),
    'pure_pinn':
        dict(
            color=SEMANTIC_COLORS['pure_pinn'],
            ls=':',
            lw=1.3,
            alpha=0.9,
            zorder=METHOD_ZORDER['pure_pinn']
        ),
    '4dvar':
        dict(
            color=SEMANTIC_COLORS['4dvar'],
            ls='-.',
            lw=1.3,
            alpha=0.9,
            zorder=METHOD_ZORDER['4dvar']
        ),
    'esmda':
        dict(
            color=SEMANTIC_COLORS['esmda'],
            ls='--',
            lw=1.3,
            alpha=0.9,
            zorder=METHOD_ZORDER['esmda']
        ),
}

# 有序颜色列表，用于多系列循环
COLOR_CYCLE = [
    COLORS['blue'],
    COLORS['red'],
    COLORS['green'],
    COLORS['orange'],
    COLORS['purple'],
    COLORS['cyan'],
    COLORS['yellow'],
]

# ============================================================
# 标记样式循环
# ============================================================
MARKERS = ['o', 's', '^', 'D', 'v', '<', '>']

# ============================================================
# rcParams 统一设置
# ============================================================
NATURE_RC = {
    # 字体
    'font.family': 'Times New Roman',
    'mathtext.fontset': 'stix',
    'font.size': 8,
    # 轴标签与标题
    'axes.labelsize': 8,
    'axes.titlesize': 10,
    'axes.titleweight': 'normal',
    # 图例
    'legend.fontsize': 8,
    'legend.frameon': False,
    'legend.fancybox': False,
    'legend.borderpad': 0.3,
    'legend.handlelength': 1.5,
    # 刻度 — 四面显示，方向朝内
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'xtick.minor.size': 1.5,
    'ytick.minor.size': 1.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.minor.width': 0.4,
    'ytick.minor.width': 0.4,
    'xtick.major.pad': 2,
    'ytick.major.pad': 2,
    'xtick.top': True,
    'ytick.right': True,
    # 轴线 — 四面 spines 全部显示
    'axes.linewidth': 0.5,
    'axes.spines.top': True,  # v2: 显示上方 spine
    'axes.spines.right': True,  # v2: 显示右侧 spine
    # 线条与标记
    'lines.linewidth': 1.0,
    'lines.markersize': 3,
    # 网格
    'grid.linewidth': 0.3,
    'grid.alpha': 0.3,
    'grid.color': '#CCCCCC',
    'grid.linestyle': '--',
    # 输出
    'figure.dpi': 1000,
    'savefig.dpi': 1000,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    # 数学字体
    'mathtext.default': 'regular',
}


def apply_style():
  """应用 Nature 期刊统一样式到 matplotlib rcParams。"""
  rcParams.update(NATURE_RC)


def snap_axis_limits(ax, axis='both'):
  """
    将坐标轴的 xlim/ylim 扩展到最近的 major tick 首尾对齐。

    例如数据范围 [0.243, 3.433]，major tick 步长为 1 时，
    会自动调整 lim 为 [0, 4]；步长为 0.5 时调整为 [0, 3.5]。

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    axis : str, 'x', 'y', 或 'both'
    """
  def _snap_one(lim, ticks):
    """根据 major ticks 计算对齐的 lim。"""
    ticks = np.array([t for t in ticks if np.isfinite(t)])
    if len(ticks) < 2:
      return lim
    step = ticks[1] - ticks[0]
    if step <= 0:
      return lim
    lo = np.floor(lim[0] / step) * step
    hi = np.ceil(lim[1] / step) * step
    # 确保上下限至少包含一个 major tick 的余量
    if lo > lim[0]:
      lo -= step
    if hi < lim[1]:
      hi += step
    return (lo, hi)

  if axis in ('x', 'both'):
    # 先触发自动调整再获取 ticks
    ax.figure.canvas.draw_idle()
    xticks = ax.get_xticks()
    xlim = ax.get_xlim()
    new_xlim = _snap_one(xlim, xticks)
    ax.set_xlim(new_xlim)

  if axis in ('y', 'both'):
    ax.figure.canvas.draw_idle()
    yticks = ax.get_yticks()
    ylim = ax.get_ylim()
    new_ylim = _snap_one(ylim, yticks)
    ax.set_ylim(new_ylim)


def style_twin_axis(ax_left, ax_right, left_color, right_color):
  """
    为双 Y 轴设置不同颜色的 ticks 和 labels，spines 保持黑色。

    Parameters
    ----------
    ax_left : matplotlib.axes.Axes
        左侧 Y 轴
    ax_right : matplotlib.axes.Axes
        右侧 Y 轴（通常由 ax_left.twinx() 创建）
    left_color : str
        左侧轴的 tick/label 颜色
    right_color : str
        右侧轴的 tick/label 颜色
    """
  # 左轴
  ax_left.tick_params(axis='y', colors=left_color, which='both')
  ax_left.yaxis.label.set_color(left_color)

  # 右轴
  ax_right.tick_params(axis='y', colors=right_color, which='both')
  ax_right.yaxis.label.set_color(right_color)

  # 所有 spines 保持黑色
  for ax in (ax_left, ax_right):
    for spine in ax.spines.values():
      spine.set_color('black')


def dual_save(fig, path_stem, dpi_png=1000, **kwargs):
  """
    同时保存 PDF 和 PNG 格式。

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    path_stem : str
        不含扩展名的文件路径，例如 'docs/paper/figures/fig_setup_nx'
    dpi_png : int
        PNG 输出分辨率，默认 1000
    **kwargs
        传递给 fig.savefig 的额外参数
    """
  defaults = dict(bbox_inches='tight', facecolor='white')
  defaults.update(kwargs)

  # 确保目录存在
  os.makedirs(os.path.dirname(path_stem) or '.', exist_ok=True)

  pdf_path = path_stem + '.pdf'
  png_path = path_stem + '.png'

  fig.savefig(pdf_path, **defaults)
  fig.savefig(png_path, dpi=dpi_png, **defaults)
  fig.savefig(path_stem + ".svg", **defaults)

  print(f"  📄 {os.path.basename(pdf_path)}")
  print(f"  📷 {os.path.basename(png_path)} ({dpi_png} DPI)")


def add_panel_label(ax, label, x=0.02, y=0.95, **kwargs):
  """在子图左上角添加面板标号，Nature 风格（粗体，7pt）。"""
  defaults = dict(
      fontsize=7,
      fontweight='normal',
      va='top',
      ha='left',
      transform=ax.transAxes
  )
  defaults.update(kwargs)
  ax.text(x, y, label, **defaults)
