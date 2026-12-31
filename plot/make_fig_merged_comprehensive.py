#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Figure 6. Four-method comparison on the eight prescribed profiles.

Use scripts/reproduce.py with the paired data in this release. Its input reader
provides five runs per method and case. It also supplies the archived smoothed
assimilation estimates. The historical standalone input branches predate the
paired experiment. The plot shows mean profiles and per-run scores. The marker
at a scale limit can represent several scores beyond the displayed range.
Ranking and selection use unclipped scores, including ties.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, ConnectionPatch, FancyArrowPatch
from matplotlib.ticker import FormatStrFormatter
from matplotlib.transforms import ScaledTranslation
from matplotlib.colors import to_rgba
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "src"))
sys.path.insert(0, SCRIPT_DIR)
from noise_metrics import evaluate_profile  # noqa: E402  (U2 轮统一指标函数)

# ── U2-D 数据与口径（与 u2/make_u2d_table.py 相同） ──────────────────────────
ARM = os.environ.get("FIG_ARM", "si")
U2D = os.path.join(SCRIPT_DIR, "..", "docs", "analysis", "noise_sweep",
                   "u2", "data")
XG = np.linspace(0.0, 10000.0, 500)             # 500 点全域网格，m
SEEDS = (42, 43, 44, 48, 49)
PAR = {"standard": (0.05, 300.), "sharp": (0.08, 100.),       # (A, σ)
       "extreme": (0.12, 20.), "flat": (0.02, 1000.)}
LAM = {"standard": 30, "sharp": 10, "extreme": 10, "flat": 30}   # 冻结 λ 表
X_C, N_BASE = 4200.0, 0.03
with open(os.path.join(U2D, "settings.txt")) as _fh:
    FROZEN = dict(ln.strip().split("=", 1) for ln in _fh if "=" in ln)
GATE = float(FROZEN["GATE"])
USE_GATE = True             # U2 主比较：FR、4D-Var、ES-MDA 使用冻结门控规则。

SCALES = ["flat", "standard", "sharp", "extreme"]
TYPES = ["gaussian", "square"]
DETAIL_LETTERS = "cdefghijklmnopqr"
COL_LABEL = {"flat": "Flat", "standard": "Standard", "sharp": "Sharp",
             "extreme": "Extreme"}
METHODS = ["FR-PINN", "4D-Var", "ES-MDA", "NSGA-II"]
_SHORT = {"standard": "std"}            # FR 的文件名用缩写，DA/ES 用全名

# ── NSGA-II 基线：冻结协议主批（50 m × 10k 前向）、L1 情景 ───────────────────
NSGA_OUTS = os.path.join(SCRIPT_DIR, "..", "src", "outs")
NSGA_SEEDS = (42, 43, 44)               # 预注册协议的三个算法 seed（45–47 封存）

C_TRUTH, C_FR = "#000000", "#e24b32"
C_4D, C_ES, C_GUIDE = "#714042", "#42557a", "#8A8A8A"
C_NSGA = "#59abc0"
MCOLOR = {"FR-PINN": C_FR, "4D-Var": C_4D, "ES-MDA": C_ES, "NSGA-II": C_NSGA}
CURVE_STYLE = {
    "truth": dict(color=C_TRUTH, ls="-", lw=1.7, zorder=9, solid_joinstyle="miter"),
    "FR-PINN": dict(color=C_FR, ls="-", lw=1.4, zorder=10),
    "4D-Var": dict(color=C_4D, ls="-.", lw=1.1, zorder=6),
    "ES-MDA": dict(color=C_ES, ls=":", lw=1.3, zorder=5),
    "NSGA-II": dict(color=C_NSGA, ls="--", lw=1.1, zorder=4),
}
SEED_TICK_ALPHA = 0.55

# 剖面面板 y 轴：同一行的四个面板共用一个范围（两行取值相同），便于横向对比。
# 范围以展示主要结果为准，个别过冲的曲线允许超出上限 0.16：NSGA-II 在 Flat 到
# 0.090 / 0.077、Standard 到 0.135 / 0.141、高斯 Sharp 到 0.161；ES-MDA 方波
# Sharp 到 0.250。FR-PINN、4D-Var 全部在范围内。
YLIM = ((0.00, 0.16), 0.04)              # ((y0, y1), 刻度步长)
# 内嵌放大窗：是否共用父图的 y 轴，以及窗显示的 y 范围（四个窗相同）。位置与尺寸见下面的 INS_* 常量
INS_SHARED_Y = False
INS_Y0, INS_Y1 = (0.02, 0.156) if INS_SHARED_Y else (0.02, 0.152)   # 自带 y 轴时上沿取 0.152：虚线框的上边
                                                                    # 离面板外框 4.4 pt，不和外框重合
# (x0, x1, y0, y1)：内嵌放大窗的范围。放大虚线框就是被放大的那块区域，与窗的范围完全一致
ZOOM = {
    ("sharp", "gaussian"): (3.8, 4.6, INS_Y0, INS_Y1),
    ("sharp", "square"): (3.8, 4.6, INS_Y0, INS_Y1),
    ("extreme", "gaussian"): (4.1, 4.3, INS_Y0, INS_Y1),
    ("extreme", "square"): (4.00, 4.40, INS_Y0, INS_Y1),
}
ZOOM_RECT = ZOOM
# AGU（WRR 所属）对图的要求：双栏图 105–170 mm 宽、高度不超过 228 mm，宽度按整个 PDF
# 页面计；文字 8 pt、上下标 6 pt。这里页面 = 图（导出时不加 bbox_inches="tight"），
# 所以页面宽就是图宽，取上限 170 mm。文字尺寸见文件头的说明：这张图用 5–6 pt 的尺度，
# 没有达到 8 pt。
DOUBLE_COL = 170 / 25.4  # 6.693 in
# ── 版式：一律用 pt 定尺寸，再换算成 gridspec 的比例 ──────────────────────────
FIG_W_PT = DOUBLE_COL * 72.0                    # 170 mm = 481.9 pt
ROW_H_PT = (88.0, 86.3)
GAP_PT, TOP_PT, BOTTOM_PT = 29.0, 43.0, 6.0     # 行间空隙、图例+列标题区、底边距
FIG_H_CORE_PT = 2 * sum(ROW_H_PT) + 3 * GAP_PT + TOP_PT + BOTTOM_PT   # 不含汇总带
# 横向版式（pt）：左边距里放旋转的行名、纵轴标题、刻度数字和指标行名（最宽的是
# "×10⁻³ s·m⁻¹ᐟ³"，从标尺左端向左伸约 39 pt）；列间距里放第 2–4 列剖面的纵轴刻度数字（约 13 pt）。
# 右边距 9.5 pt：最右列标尺右端的数字（"1000" 半宽 5.6 pt）悬在面板右边框之外，原先 6 pt 时
# 墨迹离页面右缘只剩 1.9 pt（左缘是 3.6 pt）；9.5 pt 让两侧的留白对齐
GS_LEFT_PT, GS_RIGHT_PT, COL_GAP_PT = 54.0, 9.5, 19.0
PANEL_W_PT = (FIG_W_PT - GS_LEFT_PT - GS_RIGHT_PT - 3 * COL_GAP_PT) / 4
GS_LEFT_FRAC = GS_LEFT_PT / FIG_W_PT
GS_RIGHT_FRAC = 1.0 - GS_RIGHT_PT / FIG_W_PT
GS_WSPACE = COL_GAP_PT / PANEL_W_PT
ROW_NAME_X_PT = 7.5                     # 旋转的 Gaussian / Square 行名的中心离图左缘
# 列标题中心离剖面行上沿 19.5 pt：标题顶边离图例底边 3.5 pt（再高就会贴到图例上），
# 标题底边离子图编号顶边约 6 pt；图例的锚点离图顶 5.5 pt
TITLE_DY_PT, LEGEND_DY_PT = 19.5, 2.0

SUMMARY_STYLE = "seed-boxjitter"
BAND_TOP_PT = 28.0                     # 页顶到汇总带坐标轴上沿（编号位于轴外）
BAND_GAP_PT = 14.0                     # 除汇总带本身外，给上下两组标题新增的高度
BAND_TILE_PT, BAND_PX_PT, BAND_PY_PT = 9.0, 20.0, 11.0    # 方格边长、列间距、行间距
BAND_STACK_ROW_PT, BAND_STACK_GAP_PT = 8.75, 16.0   # 上下两个形态块的行距与间距
BAND_BLOCK_GAP_PT = 30.0               # 高斯块与方波块之间（两块之间净空 21 pt，块内相邻两列净空 11 pt；
BAND_HEAD_PT = 15.0
BAND_TITLE_DX = 3.0                    # 汇总带的子图名与编号之间的空隙（pt）
BAND_SPLIT_GAP_PT = 14.0               # (q) 方格图右缘到 (r) 面板左缘的空隙
BAND_R_MARKER_DX, BAND_R_LABEL_W = 14.0, 52.0   # (r) 内：方法标记离面板左缘的距离；标记 + 方法名这一列的宽度
BAND_R_TRACK_RIGHT = 22.0              # 轨道右端到面板右缘的距离（放格数）
BAND_R_BAR_H = 7.0                     # 条高
BAND_R_COMPACT = False                 # True：四根条收成竖向居中的紧凑块；False：上下沿与方格图对齐
BAND_LABEL_W_PT = 48.0                 # 汇总带坐标原点（= 标尺左端）左侧留给行名的宽度
RMSE_UNIT = "10$^{-3}$ s·m$^{-1/3}$"
BAND_ROW_LABEL = ["NSE", "KGE", f"RMSE ({RMSE_UNIT})", "Amp. acc.", "Loc. err. (m)"]
BAND_ROW_LABEL_SHORT = ["NSE", "KGE", "RMSE", "Amp. acc.", "Loc. err."]
BAND_CASE_LABEL = ["Flat", "Std", "Sharp", "Ext"]
SEED_RATIO_HI = 1000.0                # seed-ratio 的对数轴：1× … 1000×
SEED_DOT = dict(ms=1.8, s=2.1, d=2.0, alpha=0.75)   # seed-ratio-v 的点：直径、并排间距、错行间距、不透明度
# seed-raincloud（雨云图）每列里的位置与尺寸（pt）：半个小提琴以 RC_BOX_X 为平边向左鼓，最大宽 RC_VIOLIN_W；
# 细箱线画在 RC_BOX_X 上；点云中心在 RC_DOT_DX、两侧最多 RC_DOT_HALF。密度低于最大值 RC_TRIM 倍的
# 地方小提琴宽度记 0（收掉细长的尾巴，范围由点云表示）
RC_VIOLIN_W, RC_BOX_X = 14.0, -6.0
RC_DOT_DX, RC_DOT_HALF = 11.0, 12.0
RC_TRIM = 0.04
RC_LABEL_Y = 5.5                         # 列下方"方法标记 + 名称"这一行的中心（带坐标，pt）
RC_PLOT_Y0 = 13.0                        # 雨云图 / 箱线-抖动点图绘图区的下沿（1× 基线），下面留给组名
RC_DOT = dict(ms=1.7, s=2.0, d=2.0, alpha=0.75)      # 雨云图的点：直径、并排间距、错行间距、不透明度
SEED_V_MODE = {"seed-ratio-v": "dots", "seed-raincloud": "raincloud", "seed-boxjitter": "boxjitter"}
BJ_DOT_DX, BJ_JITTER = -7.5, 5.0
BJ_BOX_DX, BJ_BOX_W = 8.0, 12.0
BJ_DOT = dict(ms=1.8, alpha=0.65)        # 抖动点：直径、不透明度
BJ_FILL_ALPHA = 0.30                     # 箱体的填充：方法色按这个不透明度
BJ_SEED = 20261128                       # 抖动用的随机数种子（固定，出图可复现）
BAND_TITLE_COLOR = "#666666"


def band_geometry():
    """汇总面板的印刷尺寸（pt）。正式图的两种形态上下排列，历史备选图左右排列。"""
    gx, gy = BAND_PX_PT - BAND_TILE_PT, BAND_PY_PT - BAND_TILE_PT
    block_w = 3 * BAND_PX_PT + BAND_TILE_PT
    grid_w = 2 * block_w + BAND_BLOCK_GAP_PT
    split = grid_w + BAND_SPLIT_GAP_PT
    x1 = (GS_RIGHT_FRAC - GS_LEFT_FRAC) * FIG_W_PT
    stacked = SUMMARY_STYLE == "seed-boxjitter"
    row_pitch = BAND_STACK_ROW_PT if stacked else BAND_PY_PT
    tile_size = BAND_TILE_PT * row_pitch / BAND_PY_PT
    block_h = (len(BAND_ROW_LABEL) - 1) * row_pitch + tile_size
    grid_h = len(TYPES) * block_h + (len(TYPES) - 1) * BAND_STACK_GAP_PT if stacked else block_h
    return dict(stacked=stacked, row_pitch=row_pitch, tile_size=tile_size, block_h=block_h, grid_h=grid_h,
                block_w=block_w, grid_w=grid_w, gap_x=gx, gap_y=gy,
                split_x=split,
                r_marker_x=split + BAND_R_MARKER_DX,
                r_name_x=split + BAND_R_MARKER_DX + 5.0,
                r_track_x0=split + BAND_R_MARKER_DX + BAND_R_LABEL_W,
                r_track_x1=x1 - BAND_R_TRACK_RIGHT,
                x0=0.0, x1=x1)


def band_recompute():
    """按当前的汇总带参数重算带高与图高。改了任何 BAND_* 参数之后调一次。"""
    global BAND_GEO, BAND_H_PT, BAND_EXTRA_PT, FIG_H_PT
    BAND_GEO = band_geometry()
    BAND_H_PT = BAND_GEO["grid_h"] + BAND_HEAD_PT
    BAND_EXTRA_PT = (BAND_GAP_PT + BAND_H_PT) if SUMMARY_STYLE else 0.0
    FIG_H_PT = FIG_H_CORE_PT + BAND_EXTRA_PT


band_recompute()

INS_X_KM, INS_X1_KM = 6.4, 9.8           # 自带 y 轴时的左右缘（km）；右缘离面板边框 1.8 pt
INS_X_KM_SHARED = 5.0                    # 共用 y 轴时的左缘（km）
INS_TOP_LABEL_DY = 3.5                   # 窗左上角的 y 数字比窗的上沿低多少（pt）
C_CONN = "#666666"                       # 放大框 → 窗的连接线
INS_OWN_Y0, INS_OWN_Y1 = 0.44, 0.965     # 自带 y 轴时窗的上下沿（面板高度的比例）：下沿 44% 是窗下
                                        # 右端 x 数字让开 (c) 里 ES-MDA seed 线尖峰的最低位置（见上面的沿革）
INS_IN_PAD = 2.0                         # 窗内刻度数字离框的距离（pt）
_XK = XG[-1] / 1000.0                   # 父图 x 轴的右端（km）
if INS_SHARED_Y:
    INS_X, INS_W = INS_X_KM_SHARED / _XK, f"{(INS_X1_KM - INS_X_KM_SHARED) / _XK:.0%}"
    INS_Y, INS_H = INS_Y0 / YLIM[0][1], f"{(INS_Y1 - INS_Y0) / (YLIM[0][1] - YLIM[0][0]):.0%}"
else:
    INS_X, INS_W = INS_X_KM / _XK, f"{(INS_X1_KM - INS_X_KM) / _XK:.0%}"
    INS_Y, INS_H = INS_OWN_Y0, f"{INS_OWN_Y1 - INS_OWN_Y0:.3%}"     # 百分比给足位数，上沿才是准的
INS_PAD_X = 2.5                          # 窗下 x 数字离框的距离（pt；刻度线长 1.5）
INS_XLAB_RIGHT_SHIFT = 3.5               # 右端 x 数字再往右挪多少（pt）：(k) 里 ES-MDA 的淡 seed 线
                                        # 在 8.8 km 处穿过数字左缘（0.0 pt），右挪后让开约 1.8 pt
INS_PAD_Y = 2.2                          # 自带 y 轴的小窗：左侧两个 y 数字离框的距离（pt；刻度线长 1.5）。
                                        # 取大了 ("0.02" 左移) 在 (l) 里会压到窗左边的 seed 细线，取小了贴着刻度线

METRIC_ROWS = [
    dict(key="NSE", label="NSE", kind="linear", vmin=0.0, vmax=1.0,
         invert=False, ticks=[0.5], clamp=("≤0", None), ideal=None),
    dict(key="KGE", label="KGE", kind="linear", vmin=0.0, vmax=1.0,
         invert=False, ticks=[0.5], clamp=(None, None), ideal=None),
    dict(key="RMSE", label=f"RMSE\n({RMSE_UNIT})", kind="log",
         vmin=1.0, vmax=12.0, invert=True, ticks=[3],
         clamp=("≥12", None), ideal=None),
    dict(key="Amp. acc.", label="Amp. acc.", kind="linear", vmin=0.0, vmax=1.0,
         invert=False, ticks=[0.5], clamp=("≤0", None), ideal=None),
    dict(key="Loc. err.", label="Loc. err. (m)", kind="log", vmin=8.0,
         vmax=1000.0, invert=True, ticks=[30, 100, 300],
         clamp=(None, None), ideal=None),
]

# 汇总带的行名必须与指标行一一对应（行数、顺序、名称）；8 = 两种形态 × 4 个工况
assert len(BAND_ROW_LABEL) == len(METRIC_ROWS)
assert BAND_ROW_LABEL == [sp["label"].replace("\n", " ") for sp in METRIC_ROWS], "汇总带与指标面板的行名要一致"

# 最优方向箭头（画在标尺下方的刻度数字行上）：每行一支指向右端（最优端）。细杆 +
# 小实心三角头。2026-11-26 美工：48 支黑箭头比数据还抢眼，改成中灰、再细一点。
# ARROW_GAP / ARROW_LEN 只用于"理想值在标尺中间"的行（两支相向），目前没有这样的行。
ARROW_COLOR, ARROW_LW = "#777777", 0.5
ARROW_HEAD = (2.3, 1.5)                 # 箭头头部长、宽（pt）
# 普通行：杆尾、尖端在标尺上的位置。标尺宽 90.35 pt，尖端离右端 6.5% = 5.9 pt，
# 让开右端数字 "100"（半宽约 4.2 pt）
ARROW_TAIL, ARROW_TIP = 0.80, 0.935
ARROW_GAP, ARROW_LEN = 0.045, 0.095     # 理想值居中的行：尖端离理想值的距离、杆长

# 固定各方法的标记形状、直径与空心标记描边宽度，单位为 pt。
MARKER = {"FR-PINN": "o", "4D-Var": "s", "ES-MDA": "^", "NSGA-II": "D"}
MS = {m: v * 0.68 for m, v in zip(METHODS, (7.0, 6.2, 7.6, 5.9))}
MS_FILLED = {m: v * 0.68 for m, v in zip(METHODS, (7.8, 6.9, 8.5, 6.6))}
MEW_OPEN = {m: v * 0.8 for m, v in zip(METHODS, (1.5, 1.4, 1.3, 1.4))}
# 刻度/端点标签相对标尺线的纵向偏移：须大于标记半高（≈0.15 行单位），
# 否则落在行最优端点上的标记会压住标签（遮挡问题的根源）
LABEL_DY = -0.32
# 标记描边：实心（行最优）/ 空心（其余）
MEW_FILLED = 0.5


def marker_h_pt(m, filled):
    """标记的可见高度（pt），即彩色部分的上下跨度。系数取自 measure_markers.py
    的 600dpi 实测。空心：彩色描边全可见 —— 圆/方 ms+描边；三角 ms+1.5×描边
    （顶角斜接）；菱形 (ms+描边)×√2（沿对角线量）。
    实心：白边以轮廓为中心、画在彩色区域之上，会吃掉内侧半圈白边宽，
    白边本身在白底上不可见 —— 圆/方 ms−描边；三角 ms−1.5×描边（顶角处
    斜接，吃得更深）；菱形 (ms−描边)×√2。"""
    sh = MARKER[m]
    if filled:
        ms, ew = MS_FILLED[m], MEW_FILLED
        if sh == "^":
            return ms - 1.5 * ew
        if sh == "D":
            return (ms - ew) * 1.414
        return ms - ew
    ms, ew = MS[m], MEW_OPEN[m]
    if sh == "^":
        return ms + 1.5 * ew
    if sh == "D":
        return (ms + ew) * 1.414
    return ms + ew


# per-seed 竖线：全图所有竖线同高、同宽。高度基准取标定过的最高标记（空心菱形
# 7.26 pt）的 SEED_TICK_H_RATIO 倍 ≈ 8.0 pt，比图中每一种标记都高出一小截。
# 要调高度只改这一个比值。
SEED_TICK_LW = 0.5
SEED_TICK_H_RATIO = 1.10
SEED_TICK_H_PT = SEED_TICK_H_RATIO * max(
    marker_h_pt(m, f) for m in MS for f in (False, True))


# ── 数据 ───────────────────────────────────────────────────────────────────
def truth(scale, atype):
    A, sg = PAR[scale]
    if atype == "square":              # 方波：半宽 2σ
        return np.where((XG >= X_C - 2 * sg) & (XG <= X_C + 2 * sg),
                        N_BASE + A, N_BASE)
    return A * np.exp(-((XG - X_C) ** 2) / (2 * sg ** 2)) + N_BASE


# 真值的绘制网格（0.5 m）。前向求解器里的真值是连续函数（在 16000 格、0.625 m 的格心
# 上取值，见 src/pyclaw_solver.py 的 get_manning_array），500 点网格 XG 只是反演与
# 评估用的采样。图上的真值按定义细采样：高斯是光滑的钟形，方波在 x_c ± 2σ 处是竖直边。
# 若只在 500 点上取值再连线，Extreme 工况的高斯只剩 3–5 个点、方波的直角被画成
# 20 m 宽的斜边（网格上只有 4 个节点高于基值，4168–4228 m，而定义是 4160–4240 m）。
N_FINE = 20001


def truth_curve(scale, atype):
    """真值的细网格折线 (x, n)（m），供绘制用。评估指标仍用 truth() 的 500 点采样。"""
    A, sg = PAR[scale]
    x = np.linspace(0.0, 10000.0, N_FINE)
    if atype == "square":              # 方波：半宽 2σ；边缘点各重复一次以画出精确的直角
        xa, xb = X_C - 2 * sg, X_C + 2 * sg
        x = np.sort(np.concatenate([x, [xa, xa, xb, xb]]))
        n = np.full(x.shape, N_BASE)
        ia = np.searchsorted(x, xa, side="left")      # xa 的第一个拷贝
        ib = np.searchsorted(x, xb, side="left")      # xb 的第一个拷贝
        n[ia + 1:ib + 1] = N_BASE + A                 # xa 的第二个拷贝 … xb 的第一个拷贝
        return x, n
    return x, A * np.exp(-((x - X_C) ** 2) / (2 * sg ** 2)) + N_BASE


def conc_of(n):
    d = np.abs(np.diff(n))
    k = max(1, len(d) // 10)
    return float(np.sort(d)[-k:].sum() / d.sum())


def pass_gate(n):
    """按冻结阈值判断是否对剖面进行高斯平滑。"""
    if not USE_GATE:
        return n, False
    g = conc_of(n) < GATE
    if g:
        n = gaussian_filter1d(n, float(FROZEN["SIGMAM"]) / 20.0, mode="nearest")
    return n, g


def nsga_path(scale, atype, seed):
    return os.path.join(NSGA_OUTS, f"nsga2_baseline_L1_s{seed}",
                        f"{atype}_{scale}_n_pred.npy")


def method_seeds(scale, atype, method):
    """旧目录读取器。复现图 6 和 S5 时，paper_figures.benchmark_reader 从配对数据读取种子。"""
    if method == "NSGA-II":
        have = [sd for sd in NSGA_SEEDS if os.path.exists(nsga_path(scale, atype, sd))]
        if 42 not in have:
            raise FileNotFoundError(nsga_path(scale, atype, 42))
        return tuple(have)
    return SEEDS


def final_profiles(scale, atype, method):
    """该方法该工况各 seed 的最终剖面 (k, 500)，以及各自是否被门控 (k,)。"""
    sq = "_sqmu4200" if atype == "square" else ""
    fam = "sq" if atype == "square" else "g"
    seeds = method_seeds(scale, atype, method)
    sifam = "g" if atype == "gaussian" else "s"      # 同规则臂的文件名用 g / s
    if method == "NSGA-II":                           # 另一套协议（11 站、50 m 网格），不随臂变
        paths = [nsga_path(scale, atype, seed) for seed in seeds]
    elif ARM == "si":
        if method == "FR-PINN":       # 原始剖面不变，obsfit 的前向换成同规则前向
            # 无门控时读 fr_nogate/
            paths = [os.path.join(U2D, "si", "fr" if USE_GATE else "fr_nogate",
                                  f"obsfit_si_{sifam}_{scale}_s{seed}_npred.npy")
                     for seed in seeds]
        elif method == "4D-Var":      # 臂 B：两端 h、u 序列进代价函数
            paths = [os.path.join(U2D, "si", f"sib_{sifam}_{scale}_s{seed}_npred.npy") for seed in seeds]
        else:                         # ES-MDA：臂 B，全部 721 个时刻
            paths = [os.path.join(U2D, "si", "c50", f"{sifam}_{scale}_s{seed}_c50.npy") for seed in seeds]
    elif method == "FR-PINN":
        # FR 的终稿：无门控时读 d/nogate/
        paths = [os.path.join(U2D, "d", "" if USE_GATE else "nogate",
                              f"u2d_{fam}_{_SHORT.get(scale, scale)}_s{seed}_npred.npy")
                 for seed in seeds]
    elif method == "4D-Var":
        paths = [os.path.join(U2D, "d", "da",
                              f"lamt_{scale}{sq}_c400_l{LAM[scale]}_s{seed}_fx_npred.npy")
                 for seed in seeds]
    else:
        paths = [os.path.join(U2D, "d", "es",
                              f"esmda_u2_{fam}_{scale}_s{seed}_npred.npy")
                 for seed in seeds]
    out, gated = [], []
    for f in paths:
        if not os.path.exists(f):        # 缺文件直接报错，不悄悄少画一个 seed
            raise FileNotFoundError(f)
        n = np.load(f).astype(float).ravel()
        if n.shape != XG.shape:
            raise ValueError(f"{os.path.basename(f)}: 应为 {XG.size} 点，实际 {n.size}")
        if method in ("4D-Var", "ES-MDA"):
            n, g = pass_gate(n)
            gated.append(bool(g))
        out.append(n)
    return np.array(out), np.array(gated, dtype=bool)


def per_seed_metrics(n, scale, atype):
    """按 METRIC_ROWS 的顺序返回 NSE、KGE、RMSE、峰值幅值准确度和定位误差。"""
    A, _ = PAR[scale]
    m = evaluate_profile(n, truth(scale, atype), XG, A, x_c=X_C)
    # 定位：flat 用主动区中心，其余用 argmax（终表口径）
    loc = abs(m["loc_center_m"] - X_C) if scale == "flat" else m["dx_c_abs_m"]
    # 峰值幅值准确度：a = 监测窗内合格峰高出基值的高度（窗内无合格峰时退回全局峰值），
    # GT = 真值峰高出基值的高度；取 1 − |a/GT − 1|（= 1 − pk，pk 是 U2 终表的 |pk_win − 1|）
    ratio = m["pk_win"] if not m["pk_win_nopeak"] else (
        (m["peak_pred"] - N_BASE) / (m["peak_true"] - N_BASE))
    amp_acc = 1.0 - abs(ratio - 1.0)
    return np.array([m["nse"], m["kge"], m["rmse"] * 1e3, amp_acc, loc])


def load_results():
    """返回 (profiles, vals, offscale)：
    profiles[(atype, scale)][method] = (k, 500) 最终剖面（k = 该方法该工况的 seed 数）；
    vals[行][(atype, scale)][method] = (k,) 逐 seed 指标；
    offscale = 超出剖面 y 轴范围的 (形态, 工况, 方法, seed, 最小值, 最大值)。"""
    profiles, vals, offscale = {}, [dict() for _ in METRIC_ROWS], []
    n_gated = {"4D-Var": 0, "ES-MDA": 0}
    n_run = {m: 0 for m in METHODS}
    for atype in TYPES:
        for scale in SCALES:
            key = (atype, scale)
            profiles[key] = {}
            y0, y1 = YLIM[0]
            for method in METHODS:
                prof, gated = final_profiles(scale, atype, method)
                profiles[key][method] = prof
                seeds = method_seeds(scale, atype, method)
                n_run[method] += len(prof)
                if method in n_gated:
                    n_gated[method] += int(gated.sum())
                # y 轴以主要结果为准，个别剖面允许出界——但逐条记下来，不悄悄裁掉
                for seed, n in zip(seeds, prof):
                    if n.min() < y0 or n.max() > y1:
                        offscale.append((atype, scale, method, seed,
                                         float(n.min()), float(n.max())))
                per_seed = [per_seed_metrics(n, scale, atype) for n in prof]
                for ri in range(len(METRIC_ROWS)):
                    vals[ri].setdefault(key, {})[method] = np.array(
                        [v[ri] for v in per_seed])
    print(f"数据：{len(profiles)} 工况；各方法的 run 数 "
          + "，".join(f"{m} {k}" for m, k in n_run.items())
          + ("；门控：未使用（全部 raw 结果）" if not USE_GATE
             else "；被门控：" + "，".join(f"{m} {k}/{n_run[m]}" for m, k in n_gated.items())))
    print("NSGA-II 已有的算法 seed（按工况）："
          + "，".join(f"{'g' if ty == 'gaussian' else 'sq'}_{sc} "
                     f"{list(method_seeds(sc, ty, 'NSGA-II'))}" for ty in TYPES for sc in SCALES))
    return profiles, vals, offscale


# ── 绘制 ───────────────────────────────────────────────────────────────────
def pos(v, kind, vmin, vmax, invert):
    t = np.log10 if kind == "log" else (lambda x: x)
    p = (t(v) - t(vmin)) / (t(vmax) - t(vmin))
    return 1.0 - p if invert else p


def minors(kind, vmin, vmax, majors):
    vals = []
    if kind == "linear":
        s = sorted(majors)
        vals = [(a + b) / 2 for a, b in zip(s, s[1:])]
    else:
        d = 10 ** np.floor(np.log10(vmin))
        while d <= vmax:
            vals += [d * k for k in (2, 3, 4, 5, 7)]
            d *= 10
    return [v for v in vals if vmin < v < vmax]


def draw_profile(ax, col, atype, scale, letter, profiles):
    x_km = XG / 1000.0
    prof = profiles[(atype, scale)]

    def plot_curve_set(target, win=None):
        """画一套曲线到 target。win=(x0, x1)（km）时真值只取窗口附近的一段（内嵌窗用，
        减少 PDF 里的点数）。预测剖面只有 500 点，按节点线性连接，不插值加密。"""
        xt, nt = truth_curve(scale, atype)
        if win is not None:
            keep = (xt >= win[0] * 1e3 - 50.0) & (xt <= win[1] * 1e3 + 50.0)
            xt, nt = xt[keep], nt[keep]
        target.plot(xt / 1000.0, nt, **CURVE_STYLE["truth"])   # 米 → km
        for m in METHODS:       # 均值线 = 逐点平均
            target.plot(x_km, prof[m].mean(axis=0), **CURVE_STYLE[m])

    plot_curve_set(ax)
    (y0, y1), step = YLIM
    ax.set_xlim(0, 10)
    ax.set_ylim(y0, y1)
    ax.set_yticks(np.arange(y0, y1 + 1e-9, step))
    ax.grid(True, axis="both", which="major", color="#B0B0B0", alpha=0.5, ls="-", lw=0.4)
    ax.tick_params(labelsize=5.0, length=2, pad=1.2)
    panel_letter(ax, letter)
    if col == 0:
        ax.set_ylabel("Manning's $n$  (s·m$^{-1/3}$)", fontsize=5.5)
    zoom = ZOOM.get((scale, atype))
    if zoom is not None:
        zx0, zx1, zy0, zy1 = zoom
        # 四个窗位置相同（位置与尺寸的依据见 INS_* 常量的说明）。
        # 注意：width/height 的百分比是相对 bbox_to_anchor 这个框算的，所以框取
        # (INS_X, INS_Y, 1, 1)，尺寸只由百分比控制。borderpad 默认 0.5（单位是坐标轴
        # 字号，这里约 3.5 pt），会在窗四周先垫一圈再贴锚点，必须显式置 0，否则位置不准
        axins = inset_axes(ax, width=INS_W, height=INS_H, loc="lower left",
                           bbox_to_anchor=(INS_X, INS_Y, 1.0, 1.0),
                           bbox_transform=ax.transAxes, borderpad=0)
        axins.set_zorder(20)
        plot_curve_set(axins, win=(zx0, zx1))
        axins.set_xlim(zx0, zx1)
        axins.set_ylim(zy0, zy1)
        # 白底不透明 + 细边框：父图曲线/网格不再透入
        axins.patch.set_alpha(1.0)
        axins.set_facecolor("white")
        for sp in axins.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.5)
            sp.set_color("#555555")
        xt = [zx0, (zx0 + zx1) / 2, zx1]
        # 刻度数字都放在窗子外侧（窗内不压曲线）。x 数字在窗下，取一位小数，用手放的 Text：
        # 左端左对齐、中间居中、右端右对齐；右端再往右挪 INS_XLAB_RIGHT_SHIFT，让开 (k) 里 ES-MDA
        # 在 8.8 km 处的淡 seed 线。raw 数据的 ES seed 线还会从数字中间穿过（(k) 的 9.47 km，0.0 pt），
        # 给字加一圈很紧的白底把线遮住（pad 0.12 em ≈ 0.6 pt，看不出来，只盖住穿过字的那一小段）
        axins.set_xticks(xt)
        axins.tick_params(axis="x", labelsize=5.0, length=1.5, direction="out", labelbottom=False)
        for xf, lab_, ha_, dx_ in ((0.0, f"{zx0:.1f}", "left", INS_PAD_X),
                                   (0.5, f"{(zx0 + zx1) / 2:.1f}", "center", 0.0),
                                   (1.0, f"{zx1:.1f}", "right", -INS_PAD_X + INS_XLAB_RIGHT_SHIFT)):
            axins.text(xf, 0.0, lab_, transform=axins.transAxes
                       + ScaledTranslation(dx_ / 72.0, -INS_PAD_X / 72.0, ax.figure.dpi_scale_trans),
                       ha=ha_, va="top", fontsize=5.0, color="#333333", gid="insxl",
                       bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none"))
        if INS_SHARED_Y:
            # y 轴与父图共用：窗的 y 范围在父图里占多高，窗就画多高，纵向比例与父图相同；
            # 窗内横向网格线取父图的 y 刻度，与父图的网格线一一对齐，y 值读父图左轴。
            # 网格样式也与父图相同，看起来是父图的网格线延伸进了窗里
            axins.set_yticks([v for v in ax.get_yticks() if zy0 < v < zy1])
            axins.tick_params(axis="y", left=False, labelleft=False, right=False, labelright=False)
            axins.grid(True, axis="both", which="major", color="#B0B0B0", alpha=0.5, lw=0.4)
        else:
            # 自带 y 轴：窗的上下沿各一个刻度（朝外的小短线），数字放在窗左侧——下端的数字底边与窗的
            # 下沿齐平，上端的数字比窗的上沿低 INS_TOP_LABEL_DY（让开从左上方引到窗左上角的连接线）。
            # 数字用手放的 Text（刻度数字的位置在下笔时会被坐标轴重置，不好挪）。窗内横向网格线与
            # 父图同一组刻度
            axins.set_yticks([zy0, zy1])
            axins.set_yticks([v for v in ax.get_yticks() if zy0 < v < zy1], minor=True)
            axins.tick_params(axis="y", which="major", length=1.5, direction="out", labelleft=False)
            axins.tick_params(axis="y", which="minor", length=0)
            axins.grid(True, axis="both", which="both", color="#B0B0B0", alpha=0.3, lw=0.25)
            off = ScaledTranslation(-INS_PAD_Y / 72.0, 0.0, ax.figure.dpi_scale_trans)
            axins.text(0.0, 0.0, f"{zy0:.2f}", transform=axins.transAxes + off, ha="right", va="bottom",
                       fontsize=5.0, color="#333333", gid="insyl:0")
            axins.text(0.0, 1.0, f"{zy1:.2f}",
                       transform=axins.transAxes + off
                       + ScaledTranslation(0.0, -INS_TOP_LABEL_DY / 72.0, ax.figure.dpi_scale_trans),
                       ha="right", va="top", fontsize=5.0, color="#333333", gid="insyl:1")
        rx0, rx1, ry0, ry1 = ZOOM_RECT[(scale, atype)]
        ax.add_patch(Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0, fill=False,
                               ec=C_GUIDE, lw=0.5, ls="--", zorder=20))
        for ry, corner_y in [(ry1, 1.0), (ry0, 0.0)]:
            conn = ConnectionPatch(
                xyA=(rx1, ry), coordsA=ax.transData,
                xyB=(0, corner_y), coordsB=axins.transAxes,
                color=C_CONN, lw=0.5, ls="-", zorder=19)
            ax.figure.add_artist(conn)


PANEL_LETTER_STYLE = dict(fontsize=7.5, fontweight="bold", color="#222222")   # 2026-11-26：6 → 7.5，与列标题、行名同级


def panel_letter(ax, letter, x=0.0, transform=None):
    """子图编号。所有面板同一位置（面板左上角外沿：x 在面板左边缘，基线在面板上沿以上
    4%）、同一字体，见检查清单 VI-6。x/transform 只在汇总带里用：带内两个编号各在自己
    那块的左边缘（带的 x 轴是 pt 坐标，用 get_xaxis_transform：x 取数据、y 取面板比例）。"""
    ax.text(x, 1.04, f"({letter})", ha="left", va="baseline",
            transform=ax.transAxes if transform is None else transform, **PANEL_LETTER_STYLE)


def best_methods(means, sp):
    """一行的行最优方法集合。右端为优（误差类行 invert 后右端就是最小值）；有理想值的行
    取最接近理想值者。均值完全相等算并列。汇总带用的也是这个函数，保证两处一致。"""
    if sp["ideal"] is not None:
        d = min(abs(v - sp["ideal"]) for v in means.values())
        return {m for m, v in means.items() if abs(v - sp["ideal"]) <= d + 1e-12}
    pick = (min if sp["invert"] else max)(means, key=means.get)
    return {m for m, v in means.items() if v == means[pick]}


def end_label(sp, row, side):
    """标尺一端的标注文字。side 0 = 左端（标尺位置 0），1 = 右端。该端配有 ≥/≤ 且本面板
    本行确有 seed 落在标尺之外时印 ≥/≤，否则印端点数值。"""
    vmin, vmax, invert = sp["vmin"], sp["vmax"], sp["invert"]
    v_end = (vmax, vmin)[side] if invert else (vmin, vmax)[side]
    clamp = sp["clamp"][side]
    if clamp is None:
        return f"{v_end:g}"
    beyond = (lambda v: v > vmax) if (invert == (side == 0)) else (lambda v: v < vmin)
    has_off = any(beyond(v) for m in METHODS for v in row[m])
    return clamp if has_off else f"{v_end:g}"


def summary_cells(vals):
    """汇总带的 5×8 个"行 × 工况"格各自的行最优方法：cells[行][工况序号] = set。
    工况顺序对应指标面板 (g–j)、(o–r)。"""
    keys = [(ty, sc) for ty in TYPES for sc in SCALES]
    return [[best_methods({m: float(np.mean(vals[ri][k][m])) for m in METHODS}, sp)
             for k in keys] for ri, sp in enumerate(METRIC_ROWS)]


def seed_sd_table(vals):
    """seed 敏感性用的表：sdt[指标行][工况序号][方法序号] = 该方法在该工况下、跨 seed 的样本
    标准差（ddof=1）。FR-PINN / 4D-Var / ES-MDA 各 5 个 seed，NSGA-II 3 个；工况顺序同
    summary_cells。用标准差而不是极差：极差会随 seed 个数变大，对只有 3 个 seed 的 NSGA-II 不公平。"""
    keys = [(ty, sc) for ty in TYPES for sc in SCALES]
    return [[[float(np.std(vals[ri][k][m], ddof=1)) for m in METHODS] for k in keys]
            for ri in range(len(METRIC_ROWS))]


def seed_ratio(sdt):
    """每个方法在每一格的跨 seed 标准差 ÷ 这一格里最稳（标准差最小）的方法的标准差。
    返回 {method: [(比值, 指标行, 工况序号), …]}；最稳方法的标准差为 0 的格无法相除，不计。"""
    out = {m: [] for m in METHODS}
    for ri, row in enumerate(sdt):
        for ci, s in enumerate(row):
            if min(s) > 0.0:
                for mi, m in enumerate(METHODS):
                    out[m].append((s[mi] / min(s), ri, ci))
    return out


def dot_cloud(values, ypos, center, half_w, ms=SEED_DOT["ms"], s=SEED_DOT["s"], d=SEED_DOT["d"]):
    """点云摆位（seed-ratio-v 用）：一列点各有一个真实竖直位置 ypos(v)，把它们摆成互不压叠的点云。
    逐点避让：按真实位置从低到高放，每个点先试列中心，再试两侧（间距 s），取离中心最近、且不与
    已放的点压叠的位置（压叠 = 横向距离 < s 且纵向距离 < d）；一整行都占满就上移 d 再试，所以
    点只会比真实位置高、最多高几行。返回 [(x, y), …]，顺序与 values 相同。同值的点（最稳方法在
    每一格都是 1×）完全重合，不这样摆就只看得到一个。（第一版按固定纵向格子分组，相邻格子的点
    会落到同一高度、同一横向位置，核验查出 55 对压叠，才改成逐点避让。）"""
    y = np.asarray([ypos(v) for v in values], float)
    out = np.empty((len(y), 2))
    placed = []
    n_off = int(half_w // s)                     # 一侧最多放几个点
    for k in np.argsort(y, kind="stable"):
        row = 0
        while True:
            yy = y[k] + row * d
            for j in range(2 * n_off + 1):       # 0, +s, −s, +2s, −2s, …
                xx = center + (((j + 1) // 2) * s * (1 if j % 2 else -1) if j else 0.0)
                if all(abs(xx - px) >= s - 1e-9 or abs(yy - py) >= d - 1e-9 for px, py in placed):
                    break
            else:
                row += 1
                continue
            placed.append((xx, yy))
            out[k] = (xx, yy)
            break
    return out


def _text_w_pt(ax, text, **kw):
    """一段文字按给定字体渲染出来的宽度（pt）。"""
    t = ax.text(0.0, 0.0, text, **kw)
    w = t.get_window_extent(ax.figure.canvas.get_renderer()).width * 72.0 / ax.figure.dpi
    t.remove()
    return w


def half_violin(values, y0, y1, e1, w_max, trim=RC_TRIM, n=121):
    """半个小提琴（seed-raincloud 的"云"）：对 log10(比值) 做核密度，在纵轴范围 [0, e1]（log10）上
    取 n 个等距点，密度按各自的最大值归一到 w_max——四种方法的最大宽度相同，只表示分布的形状；
    密度不到最大值 trim 倍的地方宽度记 0（收掉细长的尾巴，范围由点云表示）。下界 0（1×）处做镜像
    再估计，免得 1× 附近的密度被截掉一半。返回 (ys, ws)：各点的纵坐标和宽度（pt）。"""
    t = np.log10(np.asarray(values, float))
    kde = gaussian_kde(np.concatenate([t, -t]))
    v = np.linspace(0.0, e1, n)
    rel = kde(v)
    rel = rel / rel.max()
    rel[rel < trim] = 0.0
    keep = np.flatnonzero(rel)                 # 只保留密度够高的那一段，两头都截掉
    v, rel = v[keep[0]:keep[-1] + 1], rel[keep[0]:keep[-1] + 1]
    return y0 + (y1 - y0) * v / e1, rel * w_max


def draw_seed_vertical(ax, sdt, geo, band_title, mode="boxjitter"):
    """(r) 的转置版：四个方法沿横轴排成四组，纵轴 = 各格的跨 seed 标准差 ÷ 同格最稳方法的标准差
    （对数 1×–1000×）。画在汇总带的 pt 坐标系里。
      mode="boxjitter"：每组左侧为各有效工况和指标的比值，右侧为四分位箱体和 1.5 IQR 须，
        上方标出中位数，散点包含超出须端的观测。
      mode="raincloud"（seed-raincloud，2026-11-26 用过）：每组左边半个小提琴、平边上细箱线、
        右边是点；组名在下方，中位数一行在上方。
      mode="dots"（seed-ratio-v）：只画点云（同值的点左右错开），每列左缘放方法标记、高度对准
        中位数；列头是"方法标记 + 名称 + 中位数"。
    各元素带 gid "vdot:方法:指标:工况""vmed:方法""vlab:方法""vbox:方法""vwhisk:方法""vcloud:方法"等。"""
    ratio = seed_ratio(sdt)
    x0r, x1r = geo["split_x"], geo["x1"]
    px0 = x0r + 24.0                         # 纵轴数字（最宽 "1000×" 11.2 pt）占的宽度
    col_w = (x1r - px0) / len(METHODS)
    gh = geo["grid_h"]
    framed = mode == "boxjitter"
    y0_, y1_ = (RC_PLOT_Y0 if mode != "dots" else 3.0), gh - 2.5   # 1× 基线；上沿给列头留位置
    y_head = gh + 3.4                        # 列头（或中位数数字）这一行的中心，与 (q) 的工况名同一行
    max_ratio = max(r for entries in ratio.values() for r, _, _ in entries)
    e1 = np.log10(max(SEED_RATIO_HI, max_ratio * 1.12))

    def _ypos(r):
        return y0_ + (y1_ - y0_) * float(np.clip(np.log10(r) / e1, 0.0, 1.0))

    for e in range(int(round(e1)) + 1):      # 纵轴：每个十进位一道横线 + 刻度 + 数字
        v = 10.0 ** e
        if framed:
            ax.plot([px0, x1r], [_ypos(v)] * 2, color="#E6E6E6" if e else "#FFFFFF", lw=0.4, zorder=1.5)
            ax.plot([px0 - 2.0, px0], [_ypos(v)] * 2, color="#444444", lw=0.5, zorder=6)
        else:
            ax.plot([px0, x1r], [_ypos(v)] * 2, color="#B0B0B0" if e == 0 else "#DDDDDD",
                    lw=0.6 if e == 0 else 0.4)
        ax.text(px0 - 3.0, _ypos(v), "1×" if e == 0 else f"{v:g}×", ha="right", va="center",
                fontsize=5.0, color="#333333")
    if framed:                               # 绘图区外框
        ax.add_patch(Rectangle((px0, y0_), x1r - px0, y1_ - y0_, fill=False, ec="#444444", lw=0.5,
                               zorder=6, gid="vframe"))
    else:
        ax.plot([px0, px0], [y0_, y1_], color="#B0B0B0", lw=0.5)
    band_title(geo["r_marker_x"] - 5.0, "Across-seed variability")
    ax.text(geo["r_marker_x"] - 5.0, gh + 11.0, "SD relative to the minimum for each case and metric"
            + ("; marker and number = median" if mode == "dots" else ""),
            ha="left", va="center", fontsize=5.0, color=BAND_TITLE_COLOR)
    for i, m in enumerate(METHODS):
        xc = px0 + (i + 0.5) * col_w
        cells = ratio[m]
        rs = [r for r, _, _ in cells]
        med = float(np.median(rs))
        w_name = _text_w_pt(ax, m, fontsize=5.0)
        if framed:                           # 组中心的刻度线（朝外）
            ax.plot([xc, xc], [y0_ - 2.0, y0_], color="#444444", lw=0.5, zorder=6)
        if mode == "boxjitter":
            # 抖动的点：每格一个，横向在 ±BJ_JITTER 内均匀抖动（种子固定）
            jx = np.random.default_rng(BJ_SEED).uniform(-1.0, 1.0, len(rs))
            for dx, (r, ri, ci) in zip(jx, cells):
                ax.plot([xc + BJ_DOT_DX + dx * BJ_JITTER], [_ypos(r)], marker="o", ms=BJ_DOT["ms"],
                        ls="none", mfc=MCOLOR[m], mec="none", alpha=BJ_DOT["alpha"], zorder=3,
                        gid=f"vdot:{m}:{ri}:{ci}")
            # 在原始比值上计算四分位数和须端，再映射到对数纵轴。
            q1, q3 = (float(x) for x in np.percentile(rs, [25, 75]))
            iqr = q3 - q1
            lo_w = min(r for r in rs if r >= q1 - 1.5 * iqr)
            hi_w = max(r for r in rs if r <= q3 + 1.5 * iqr)
            art = ax.bxp([dict(med=_ypos(med), q1=_ypos(q1), q3=_ypos(q3), whislo=_ypos(lo_w),
                               whishi=_ypos(hi_w), label=m)],
                         positions=[xc + BJ_BOX_DX], widths=BJ_BOX_W, patch_artist=True,
                         showfliers=False, shownotches=False, manage_ticks=False,
                         capwidths=BJ_BOX_W / 2, zorder=4.5,
                         boxprops=dict(facecolor=to_rgba(MCOLOR[m], BJ_FILL_ALPHA), edgecolor=MCOLOR[m],
                                       linewidth=0.6),
                         whiskerprops=dict(color=MCOLOR[m], linewidth=0.6),
                         capprops=dict(color=MCOLOR[m], linewidth=0.6),
                         medianprops=dict(color=MCOLOR[m], linewidth=1.3, solid_capstyle="butt", zorder=6.1))
            for key, gids in (("boxes", ["vbox"]), ("medians", ["vmed"]), ("whiskers", ["vwhisk1", "vwhisk2"]),
                              ("caps", ["vcap1", "vcap2"])):
                for art_, gid in zip(art[key], gids):
                    art_.set_gid(f"{gid}:{m}")
            ax.text(xc, y_head, f"{med:.1f}×", ha="center", va="center", fontsize=6.0, fontweight="bold",
                    color="#222222", gid=f"vlab:{m}")
        elif mode == "raincloud":
            ys, ws = half_violin(rs, y0_, y1_, e1, RC_VIOLIN_W)
            x_v = xc + RC_BOX_X
            # 多边形：弧形一侧自下而上，再沿平边回到起点（ys、ws 已在密度太低的两头截断）
            ax.fill(np.concatenate([x_v - ws, [x_v, x_v]]), np.concatenate([ys, [ys[-1], ys[0]]]),
                    color=MCOLOR[m], alpha=0.25, lw=0, zorder=2, gid=f"vcloud:{m}")
            ax.plot(x_v - ws, ys, color=MCOLOR[m], lw=0.6, zorder=2.5)        # 只描弧形那一侧
            q1, q3 = (float(x) for x in np.percentile(rs, [25, 75]))
            iqr = q3 - q1
            lo_w = min(r for r in rs if r >= q1 - 1.5 * iqr)
            hi_w = max(r for r in rs if r <= q3 + 1.5 * iqr)
            ax.plot([x_v, x_v], [_ypos(lo_w), _ypos(hi_w)], color=MCOLOR[m], lw=0.6,
                    zorder=4, gid=f"vwhisk:{m}")
            ax.add_patch(Rectangle((x_v - 1.6, _ypos(q1)), 3.2, max(_ypos(q3) - _ypos(q1), 0.8),
                                   fc="white", ec=MCOLOR[m], lw=0.6, zorder=4.5, gid=f"vbox:{m}"))
            ax.plot([x_v - 3.2, x_v + 3.2], [_ypos(med)] * 2, color=MCOLOR[m], lw=1.3,
                    solid_capstyle="butt", zorder=5, gid=f"vmed:{m}")
            xy = dot_cloud(rs, _ypos, xc + RC_DOT_DX, RC_DOT_HALF, s=RC_DOT["s"], d=RC_DOT["d"])
            for (x_, y_), (r, ri, ci) in zip(xy, cells):
                ax.plot([x_], [y_], marker="o", ms=RC_DOT["ms"], ls="none", mfc=MCOLOR[m],
                        mec="none", alpha=RC_DOT["alpha"], gid=f"vdot:{m}:{ri}:{ci}")
            ax.text(xc, y_head, f"{med:.1f}×", ha="center", va="center", fontsize=6.0, fontweight="bold",
                    color="#222222", gid=f"vlab:{m}")
        else:                                # dots
            ax.plot([xc - col_w / 2 + 3.0], [_ypos(med)], marker=MARKER[m], ms=4.6, ls="none",
                    mfc=MCOLOR[m], mec="white", mew=0.5, zorder=6, gid=f"vmed:{m}")
            xy = dot_cloud(rs, _ypos, xc, col_w / 2 - 7.6)
            for (x_, y_), (r, ri, ci) in zip(xy, cells):
                ax.plot([x_], [y_], marker="o", ms=SEED_DOT["ms"], ls="none", mfc=MCOLOR[m],
                        mec="none", alpha=SEED_DOT["alpha"], gid=f"vdot:{m}:{ri}:{ci}")
            num = f"{med:.1f}×"
            w_num = _text_w_pt(ax, num, fontsize=6.0, fontweight="bold")
            x_ = xc - (4.6 + 3.0 + w_name + 4.0 + w_num) / 2
            ax.plot([x_ + 2.3], [y_head], marker=MARKER[m], ms=4.6, ls="none", mfc=MCOLOR[m],
                    mec="white", mew=0.4, gid=f"vmark:{m}")
            ax.text(x_ + 4.6 + 3.0, y_head, m, ha="left", va="center", fontsize=5.0,
                    color="#333333", gid=f"vname:{m}")
            ax.text(x_ + 4.6 + 3.0 + w_name + 4.0, y_head, num, ha="left", va="center", fontsize=6.0,
                    fontweight="bold", color="#222222", gid=f"vlab:{m}")
        if mode != "dots":
            x_ = xc - (4.6 + 3.0 + w_name) / 2
            ax.plot([x_ + 2.3], [RC_LABEL_Y], marker=MARKER[m], ms=4.6, ls="none", mfc=MCOLOR[m],
                    mec="white", mew=0.4, gid=f"vmark:{m}")
            ax.text(x_ + 4.6 + 3.0, RC_LABEL_Y, m, ha="left", va="center", fontsize=5.0,
                    color="#333333", gid=f"vname:{m}")
    return ratio


def _count_bars(ax, count, geo, n_cells, head, x_left=None):
    """各方法的行最优格数：四根纵向柱，名字在柱下，格数在柱顶。柱块放在 x_left（默认是
    方格图右侧剩余宽度）居中的位置。"""
    pitch, bw, hmax, base = 48.0, 24.0, 36.0, 9.0
    span = 4 * pitch - (pitch - bw)
    if x_left is None:
        x_left = geo["grid_w"]           # 默认：方格图右侧的剩余宽度
    bx0 = x_left + (geo["x1"] - x_left - span) / 2
    top = max(count.values())
    ax.plot([bx0 - 8, bx0 + span + 8], [base, base], color="#999999", lw=0.5, clip_on=False)
    for i, m in enumerate(METHODS):
        h = count[m] / top * hmax
        x = bx0 + i * pitch
        ax.add_patch(Rectangle((x, base), bw, h, fc=MCOLOR[m], ec="none"))
        ax.text(x + bw / 2, base + h + 1.6, f"{count[m]}", ha="center", va="bottom",
                fontsize=5.5, color="#333333")
        ax.text(x + bw / 2, base - 3.2, m, ha="center", va="center", fontsize=5.0, color="#333333")
    head(bx0, base + hmax + 9.5, f"Row-best count (of {n_cells})")


def _winner_marker(ax, x, y, size, m):
    """在格心用图例中的实心符号标出最优方法。"""
    ax.plot(x + size / 2, y + size / 2, marker=MARKER[m], ms=0.75 * size,
            ls="none", mfc=MCOLOR[m], mec="none")


def draw_summary_band(fig, vals, letters="ab"):
    """顶部的汇总带：左侧方格图（每格 = 该工况该指标的行最优方法）、右侧统计图（画法由
    SUMMARY_STYLE 定；现行是 seed 敏感性），两个独立编号的面板，画在同一个坐标系里。
    坐标单位是 pt：x = 0 在标尺左端（与下方指标面板对齐），y = 0 在带的下沿。带的坐标系是
    (BAND_LABEL_W_PT + 标尺宽) × BAND_H_PT pt，与它在图上的实际尺寸相同。letters 是这两个
    面板的字母（默认 a、b）。"""
    geo, T = BAND_GEO, BAND_GEO["tile_size"]
    n_row = len(METRIC_ROWS)
    cells = summary_cells(vals)
    n_cells = n_row * 8
    count = {m: sum(1 for r in range(n_row) for c in range(8) if m in cells[r][c]) for m in METHODS}
    ax = fig.add_axes([(GS_LEFT_FRAC * FIG_W_PT - BAND_LABEL_W_PT) / FIG_W_PT,
                       1.0 - (BAND_TOP_PT + BAND_H_PT) / FIG_H_PT,
                       (BAND_LABEL_W_PT + geo["x1"]) / FIG_W_PT, BAND_H_PT / FIG_H_PT])
    ax.set_xlim(-BAND_LABEL_W_PT, geo["x1"])
    ax.set_ylim(0.0, BAND_H_PT)
    ax.axis("off")
    # 两个编号各在自己面板的左缘，第一个编号与下方的指标标尺左端对齐。
    panel_letter(ax, letters[0], x=0.0, transform=ax.get_xaxis_transform())

    def right_letter():
        # (r) 的编号放在方法名那一列的上方，离条形图近一些
        panel_letter(ax, letters[1], x=geo["r_marker_x"] - 5.0, transform=ax.get_xaxis_transform())

    def band_title(x_letter, text):
        # 按当前编号的印刷宽度排子图名，带内 x 坐标的单位是 pt。
        letter = letters[0] if x_letter == 0.0 else letters[1]
        w_letter = _text_w_pt(ax, f"({letter})", **PANEL_LETTER_STYLE)
        ax.text(x_letter + w_letter + BAND_TITLE_DX, 1.04, text, ha="left", va="baseline",
                transform=ax.get_xaxis_transform(), **PANEL_LETTER_STYLE)

    def head(x, y, text, ha="left"):
        ax.text(x, y, text, ha=ha, va="center", fontsize=5.0, color=BAND_TITLE_COLOR)

    if SUMMARY_STYLE == "wins-by-metric":
        # 左：每个指标行里，各方法在 8 个工况中拿了几次行最优（一个点一个方法）；
        # 同一方法计数相同的点上下错开一点，免得完全重叠
        ax0, span = 22.0, 150.0
        off = dict(zip(METHODS, (2.25, 0.75, -0.75, -2.25)))
        for v in (0, 2, 4, 6, 8):
            x = ax0 + v / 8 * span
            ax.plot([x, x], [-1.5, geo["grid_h"] + 1.5], color="#BBBBBB", lw=0.4 if v in (0, 8) else 0.25,
                    ls="-" if v in (0, 8) else (0, (2, 2)), clip_on=False)
            ax.text(x, geo["grid_h"] + 2.6, f"{v}", ha="center", va="bottom", fontsize=5.0, color="#333333")
        head(ax0, geo["grid_h"] + 11.0, "Cases where each method is row-best (of 8)")
        for r in range(n_row):
            yc = (n_row - 1 - r) * BAND_PY_PT + T / 2
            ax.text(-10.0, yc, BAND_ROW_LABEL[r], ha="right", va="center", fontsize=5.0, color="#222222")
            for m in METHODS:
                c_ = sum(1 for c in range(8) if m in cells[r][c])
                ax.plot([ax0 + c_ / 8 * span], [yc + off[m]], marker=MARKER[m], ms=3.1, ls="none",
                        mfc=MCOLOR[m], mec="white", mew=0.4, zorder=4)
        right_letter()
        _count_bars(ax, count, geo, n_cells, head, x_left=ax0 + span + 24.0)
        print(f"汇总带 ({SUMMARY_STYLE})：行最优格数（共 {n_cells}）"
              + "，".join(f"{m} {count[m]}" for m in METHODS))
        return count

    # 正式图按下方剖面与指标图的相同顺序排，列头中的两个字母分别指向剖面和指标图。
    n_scales = len(SCALES)
    for group, atype in enumerate(TYPES):
        if geo["stacked"]:
            pitch = geo["grid_w"] / n_scales
            x0 = pitch / 2
            y0 = (len(TYPES) - 1 - group) * (geo["block_h"] + BAND_STACK_GAP_PT)
            heading_y = y0 + geo["block_h"] + 4.5
            ax.text(2.0, heading_y, atype.capitalize(), ha="right", va="center",
                    fontsize=5.5, fontweight="bold", color="#222222")
        else:
            pitch = BAND_PX_PT
            x0 = group * (geo["block_w"] + BAND_BLOCK_GAP_PT) + T / 2
            y0 = 0.0
            heading_y = geo["grid_h"] + 4.0
            ax.text(x0 + (n_scales - 1) * pitch / 2, geo["grid_h"] + 11.0, atype.capitalize(),
                    ha="center", va="center", fontsize=5.5, fontweight="bold", color="#222222")
        for col, scale in enumerate(SCALES):
            x = x0 + col * pitch
            case_index = group * n_scales + col
            if geo["stacked"]:
                profile = 2 * group * n_scales + col
                heading = f"{COL_LABEL[scale]} ({DETAIL_LETTERS[profile]}, {DETAIL_LETTERS[profile + n_scales]})"
            else:
                heading = BAND_CASE_LABEL[col]
            ax.text(x, heading_y, heading, ha="center", va="center", fontsize=5.0, color="#333333")
            for r, label in enumerate(BAND_ROW_LABEL):
                y = y0 + (n_row - 1 - r) * geo["row_pitch"]
                if col == 0 and (geo["stacked"] or group == 0):
                    ax.text(2.0 if geo["stacked"] else -4.0, y + T / 2, label,
                            ha="right", va="center", fontsize=5.0, color="#222222")
                winners = sorted(cells[r][case_index])
                size = T / len(winners)
                for k, method in enumerate(winners):
                    _winner_marker(ax, x - T / 2 + k * size, y + (T - size) / 2, size, method)
    if SUMMARY_STYLE in ("seed-ratio", "seed-ratio-v", "seed-raincloud", "seed-boxjitter"):
        band_title(0.0, "Best method by case and metric")

    # ── 右侧的统计图 ──
    gh = geo["grid_h"]
    order = sorted(METHODS, key=lambda m: (-count[m], METHODS.index(m)))
    if SUMMARY_STYLE == "count-bars":          # 各方法的行最优格数，四根纵向柱
        right_letter()
        _count_bars(ax, count, geo, n_cells, head)
    elif SUMMARY_STYLE == "count-stacked":     # 横向堆叠条
        right_letter()
        bx0, bh = 130.0, 9.0
        by = (gh - bh) / 2
        x = bx0
        for m in order:
            w = count[m] / n_cells * (geo["x1"] - bx0)
            ax.add_patch(Rectangle((x, by), w, bh, fc=MCOLOR[m], ec="none"))
            if w >= 55:
                ax.text(x + w / 2, by + bh / 2, f"{m} {count[m]}", ha="center", va="center",
                        fontsize=5.0, color="white")
            elif w >= 24:
                ax.text(x + w / 2, by + bh + 1.6, f"{m} {count[m]}", ha="center", va="bottom",
                        fontsize=5.0, color="#333333")
            elif w >= 12:                    # 放不下居中的标签：印在这一段的右端上方
                ax.text(x + w, by + bh + 1.6, f"{m} {count[m]}", ha="right", va="bottom",
                        fontsize=5.0, color="#333333")
            else:                             # 最窄的一段：印在条的下方右端
                ax.text(geo["x1"], by - 1.6, f"{m} {count[m]}", ha="right", va="top",
                        fontsize=5.0, color="#333333")
            x += w
        head(bx0, by + bh + 4.2, f"Row-best count (of {n_cells})")
    elif SUMMARY_STYLE == "pairwise":          # FR-PINN 优于各基线的格数
        right_letter()
        keys = [(ty, sc) for ty in TYPES for sc in SCALES]
        wins = {}
        for b in METHODS[1:]:
            wins[b] = 0
            for ri, sp in enumerate(METRIC_ROWS):
                for k in keys:
                    a_ = float(np.mean(vals[ri][k]["FR-PINN"]))
                    b_ = float(np.mean(vals[ri][k][b]))
                    if (-1.0 if sp["invert"] else 1.0) * (a_ - b_) > 0:
                        wins[b] += 1
        bx0, span, bh, pitch = 170.0, 230.0, 6.0, 12.5
        by0 = gh / 2 - pitch
        for i, b in enumerate(METHODS[1:]):
            y = by0 + (2 - i) * pitch
            ax.text(bx0 - 6, y + bh / 2, f"vs {b}", ha="right", va="center", fontsize=5.0, color="#333333")
            ax.add_patch(Rectangle((bx0, y), wins[b] / n_cells * span, bh, fc=MCOLOR["FR-PINN"], ec="none"))
            ax.text(bx0 + wins[b] / n_cells * span + 3, y + bh / 2, f"{wins[b]}/{n_cells}", ha="left",
                    va="center", fontsize=5.0, color="#333333")
        for v in (0, n_cells // 2, n_cells):
            x = bx0 + v / n_cells * span
            ax.plot([x, x], [by0 - 2.5, by0 - 0.5], color="#777777", lw=0.6, clip_on=False)
            ax.text(x, by0 - 3.5, f"{v}", ha="center", va="top", fontsize=5.0, color="#333333")
        head(bx0, by0 + 3 * pitch + 4.0, f"Cells where FR-PINN beats each baseline (of {n_cells})")
    elif SUMMARY_STYLE == "mean-rank":         # 各方法的平均名次（每格按指标排序，1 = 最好）
        right_letter()
        keys = [(ty, sc) for ty in TYPES for sc in SCALES]
        ranks = {m: [] for m in METHODS}
        for ri, sp in enumerate(METRIC_ROWS):
            for k in keys:
                mu = {m: float(np.mean(vals[ri][k][m])) for m in METHODS}
                # 最好（名次 1）在前：右端为优的行按均值降序，误差类行按均值升序
                for i, m in enumerate(sorted(METHODS, key=lambda mm: (1.0 if sp["invert"] else -1.0) * mu[mm])):
                    ranks[m].append(i + 1)
        mr = {m: float(np.mean(ranks[m])) for m in METHODS}
        bx0, span = 170.0, 230.0
        yc = gh / 2
        ax.plot([bx0, bx0 + span], [yc, yc], color="#777777", lw=0.5, clip_on=False)
        for v in (1, 2, 3, 4):                # 刻度数字紧贴轴线上方
            x = bx0 + (v - 1) / 3 * span
            ax.plot([x, x], [yc - 2.0, yc + 2.0], color="#777777", lw=0.6, clip_on=False)
            ax.text(x, yc + 2.2, f"{v}", ha="center", va="bottom", fontsize=5.0, color="#333333")
        # 4D-Var、NSGA-II 的标签放轴线下方，FR-PINN、ES-MDA 放上方（避开刻度数字）
        for m in METHODS:
            x = bx0 + (mr[m] - 1) / 3 * span
            ax.plot([x], [yc], marker=MARKER[m], ms=5.0, ls="none", mfc=MCOLOR[m], mec="white",
                    mew=0.5, zorder=5)
            up = m in ("FR-PINN", "ES-MDA")
            ax.plot([x, x], [yc + (2.5 if up else -2.5), yc + (8.5 if up else -4.5)], color="#999999",
                    lw=0.4, clip_on=False)
            ax.text(x, yc + (9.0 if up else -5.0), f"{m} {mr[m]:.2f}", ha="center",
                    va="bottom" if up else "top", fontsize=5.0, color="#333333")
        head(bx0, yc + 18.0, f"Mean rank (1 = best, {n_cells} cells)")
    elif SUMMARY_STYLE == "twin-grid":         # 右：同样 5×8 的方格，按方法排好序；再右：带计数的图例
        right_letter()
        gx = geo["grid_w"] + 48.0
        seq = [m for m in sorted(METHODS, key=lambda mm: (-count[mm], METHODS.index(mm)))
               for _ in range(count[m])]
        for k, m in enumerate(seq[:n_row * 8]):
            r, c = divmod(k, 8)
            b, cc = divmod(c, 4)
            _winner_marker(ax, gx + b * (geo["block_w"] + BAND_BLOCK_GAP_PT) + cc * BAND_PX_PT,
                  (n_row - 1 - r) * BAND_PY_PT, T, m)
        ax.text(gx + geo["grid_w"] / 2, geo["grid_h"] + 11.0, "Sorted by method", ha="center",
                va="center", fontsize=5.5, fontweight="bold", color="#222222")
        lx = gx + geo["grid_w"] + 60.0
        for i, m in enumerate(METHODS):
            y = gh / 2 + (1.5 - i) * 9.5 - T / 2
            _winner_marker(ax, lx, y, T, m)
            ax.text(lx + T + 4.0, y + T / 2, m, ha="left", va="center", fontsize=5.0, color="#333333")
            ax.text(lx + 70.0, y + T / 2, f"{count[m]}", ha="right", va="center", fontsize=6.5,
                    fontweight="bold", color="#222222")
        head(lx, geo["grid_h"] + 11.0, f"Row-best count (of {n_cells})")
    elif SUMMARY_STYLE == "segmented-bars":     # (r) 正式版：每个方法一根横条，条长 = 行最优格数
        right_letter()
        tx, x1r, bh = geo["r_track_x0"], geo["r_track_x1"], BAND_R_BAR_H
        tw = x1r - tx                              # 轨道全长 = 满分
        for v in (0, n_cells // 2, n_cells):        # 与左侧工况名同高
            ax.text(tx + v / n_cells * tw, gh + 1.6, f"{v}", ha="center", va="bottom",
                    fontsize=5.0, color="#333333")
        ax.text(tx, gh + 11.0, f"Row-best (of {n_cells})", ha="left", va="center", fontsize=5.5,
                fontweight="bold", color="#222222")
        for i, m in enumerate(METHODS):
            if BAND_R_COMPACT:                     # 竖向居中的紧凑块
                yc = gh / 2 + ((len(METHODS) - 1) / 2 - i) * (bh + 6.0)
            else:                                  # 均匀排开，上下沿与左边方格图的上下沿对齐
                yc = T / 2 + (len(METHODS) - 1 - i) * (gh - T) / (len(METHODS) - 1)
            ax.plot([geo["r_marker_x"]], [yc], marker=MARKER[m], ms=4.6, ls="none", mfc=MCOLOR[m],
                    mec="white", mew=0.4)
            ax.text(geo["r_name_x"], yc, m, ha="left", va="center", fontsize=5.0, color="#333333")
            ax.add_patch(Rectangle((tx, yc - bh / 2), tw, bh, fc="#EDEDED", ec="none"))
            ax.add_patch(Rectangle((tx, yc - bh / 2), count[m] / n_cells * tw, bh,
                                   fc=MCOLOR[m], ec="none"))
            for u in range(1, count[m]):           # 彩色段里每格一道白色刻痕
                ax.plot([tx + u / n_cells * tw] * 2, [yc - bh / 2, yc + bh / 2], color="white",
                        lw=0.35, solid_capstyle="butt")
            ax.text(geo["x1"], yc, f"{count[m]}", ha="right", va="center", fontsize=6.0,
                    fontweight="bold", color="#222222")
    elif SUMMARY_STYLE in ("seed-ratio-v", "seed-raincloud", "seed-boxjitter"):
        right_letter()
        sdt = seed_sd_table(vals)
        ratio = draw_seed_vertical(ax, sdt, geo, band_title,
                                mode=SEED_V_MODE[SUMMARY_STYLE])
        print(f"汇总带 ({SUMMARY_STYLE})：跨 seed 标准差 ÷ 同格最稳方法的中位数 → "
              + "，".join(f"{m} {np.median([r for r, _, _ in ratio[m]]):.2f}×" for m in METHODS))
        return count
    elif SUMMARY_STYLE in ("seed-forest", "seed-forest-norm"):
        # (r) 备选：seed 敏感性。行 = 方法，列 = 指标；每格 = 该方法在该指标上 8 个工况的
        # 跨 seed 标准差：彩色线段 = 最小到最大，细竖线 = 各工况，实心标记 = 中位数，对数轴。
        #   seed-forest       每列各自的轴（指标自己的单位，轴的两端标数值）
        #   seed-forest-norm  各指标共用一条轴，值 = sd ÷ 该指标全部 run（4 方法 × 8 工况）的 sd
        # sd = 0（5 个 seed 的值完全相同）落在轴的左端。各元素带 gid "seed:方法:指标:…" 供核验
        right_letter()
        sdt = seed_sd_table(vals)
        norm = SUMMARY_STYLE.endswith("-norm")
        keys = [(ty, sc) for ty in TYPES for sc in SCALES]
        pool = [float(np.std(np.concatenate([np.ravel(vals[ri][k][m]) for k in keys for m in METHODS]),
                            ddof=1)) for ri in range(n_row)]
        x0, x1r = geo["r_name_x"] + 33.0, geo["x1"]    # 方法名最宽 29.8 pt，留 3.2 pt
        pitch = (x1r - x0) / n_row
        cw = pitch if norm else pitch - 2.6
        ax_y = 8.0                                       # 底部留给轴线和它的数字

        def _val(ri, v):
            return v / pool[ri] if norm else v

        def _dec(v, up):
            return 10.0 ** (np.ceil(np.log10(v)) if up else np.floor(np.log10(v)))

        allv = [[_val(ri, sdt[ri][ci][mi]) for ci in range(8) for mi in range(len(METHODS))]
                for ri in range(n_row)]
        if norm:
            lim = [(_dec(min(x for v in allv for x in v if x > 0), False),     # sd = 0 的格不参与定轴
                    _dec(max(max(v) for v in allv), True))] * n_row
        else:
            lim = [(_dec(min(v for v in allv[ri] if v > 0), False), _dec(max(allv[ri]), True))
                   for ri in range(n_row)]

        def _pos(ri, v):
            lo_, hi_ = lim[ri]
            return float(np.clip((np.log10(max(v, lo_)) - np.log10(lo_))
                                 / (np.log10(hi_) - np.log10(lo_)), 0.0, 1.0))

        # 底部的轴线：各自轴时每列一条、两端标数值；共用轴时整条一条、每个十进位标数值
        if norm:
            ax.plot([x0, x1r], [ax_y - 1.0] * 2, color="#777777", lw=0.5)
            e0, e1 = np.log10(lim[0][0]), np.log10(lim[0][1])
            for e in np.arange(e0, e1 + 1e-9, 1.0):
                x = x0 + (e - e0) / (e1 - e0) * (x1r - x0)
                ax.plot([x, x], [ax_y - 2.0, ax_y - 1.0], color="#777777", lw=0.5)
                # 两端的数字朝内对齐，不伸出面板右缘
                ax.text(x, ax_y - 4.4, f"{10.0 ** e:g}", ha="left" if e == e0 else ("right" if e >= e1 - 1e-9 else "center"),
                        va="center", fontsize=5.0, color="#333333")
            for j in range(1, n_row):                  # 列与列之间的浅分隔线
                ax.plot([x0 + j * pitch] * 2, [ax_y - 1.0, gh], color="#DDDDDD", lw=0.4)
        else:
            for j in range(n_row):                      # 每列一条轴，下面居中标"左端–右端"
                cx0 = x0 + j * pitch
                lo_, hi_ = lim[j]
                ax.plot([cx0, cx0 + cw], [ax_y - 1.0] * 2, color="#777777", lw=0.5)
                for e in np.arange(np.log10(lo_) + 1.0, np.log10(hi_) - 1e-9, 1.0):
                    ax.plot([cx0 + (e - np.log10(lo_)) / (np.log10(hi_) - np.log10(lo_)) * cw] * 2,
                            [ax_y - 1.8, ax_y - 1.0], color="#777777", lw=0.5)
                ax.text(cx0 + cw / 2, ax_y - 4.4, f"{lo_:g}–{hi_:g}", ha="center", va="center",
                        fontsize=5.0, color="#333333")
        names = BAND_ROW_LABEL_SHORT
        for j in range(n_row):                         # 列名，与 (q) 的工况名同一行
            ax.text(x0 + (j + 0.5) * pitch, gh + 1.6, names[j], ha="center", va="bottom",
                    fontsize=5.0, color="#333333")
        ax.text(geo["r_marker_x"] - 5.0, gh + 11.0, "Seed sensitivity", ha="left", va="center",
                fontsize=5.5, fontweight="bold", color="#222222")
        ax.text(x0 + 3.0, gh + 11.0, "across-seed sd / overall sd of the metric; 8 cases: range, median (marker)"
                if norm else "across-seed sd (log scale); 8 cases: range, median (marker)",
                ha="left", va="center", fontsize=5.0, color=BAND_TITLE_COLOR)
        for i, m in enumerate(METHODS):
            yc = ax_y + T / 2 + (len(METHODS) - 1 - i) * (gh - ax_y - T) / (len(METHODS) - 1)
            ax.plot([geo["r_marker_x"]], [yc], marker=MARKER[m], ms=4.6, ls="none", mfc=MCOLOR[m],
                    mec="white", mew=0.4)
            ax.text(geo["r_name_x"], yc, m, ha="left", va="center", fontsize=5.0, color="#333333")
            for j in range(n_row):
                cx0 = x0 + j * pitch
                v = [_val(j, sdt[j][ci][i]) for ci in range(8)]
                p = [_pos(j, x) for x in v]
                ax.add_patch(Rectangle((cx0, yc - 2.2), cw, 4.4, fc="#EDEDED", ec="none"))
                if (max(p) - min(p)) * cw > 1.0:
                    ax.plot([cx0 + min(p) * cw, cx0 + max(p) * cw], [yc, yc], color=MCOLOR[m], lw=1.1,
                            solid_capstyle="butt", gid=f"seed:{i}:{j}:range")
                for ci, q in enumerate(p):
                    ax.plot([cx0 + q * cw] * 2, [yc - 3.4, yc + 3.4], color=MCOLOR[m], lw=0.5, alpha=0.8,
                            gid=f"seed:{i}:{j}:tick:{ci}")
                med = float(np.median(v))
                ax.plot([cx0 + _pos(j, med) * cw], [yc], marker=MARKER[m], ms=4.6, ls="none",
                        mfc=MCOLOR[m], mec="white", mew=0.5, zorder=6, gid=f"seed:{i}:{j}:med")
        for j, sp in enumerate(METRIC_ROWS):
            print(f"汇总带 ({SUMMARY_STYLE}) {sp['key']:10s} 跨 seed 标准差在 8 个工况上的中位数 → "
                  + "  ".join(f"{m} {np.median([sdt[j][ci][i] for ci in range(8)]):.3g}"
                              for i, m in enumerate(METHODS)))
        return count
    elif SUMMARY_STYLE == "seed-ratio":
        # (r) 备选：seed 敏感性。每个方法一行；每根细竖线 = 一个"指标 × 工况"格，位置 = 该方法在
        # 这一格的跨 seed 标准差 ÷ 这一格最稳方法的标准差（1× = 最稳）。同值的竖线会完全重合
        # （4D-Var 有 34 格都在 1×），所以上面再画一个箱：色块 = 四分位距、细线 = 最小到最大、
        # 实心标记与右端数字 = 中位数
        right_letter()
        sdt = seed_sd_table(vals)
        tx, x1r = geo["r_track_x0"], geo["r_track_x1"]
        tw = x1r - tx
        pad0 = 3.0                                       # 1× 的位置离轨道左端的距离（标记不出头）
        e1 = np.log10(SEED_RATIO_HI)

        def _pos(r):
            return pad0 + float(np.clip(np.log10(r) / e1, 0.0, 1.0)) * (tw - pad0)

        ratio = seed_ratio(sdt)
        band_title(geo["r_marker_x"] - 5.0, "Seed sensitivity")
        ax.text(tx, gh + 11.0, "across-seed sd, × the most stable in each cell",
                ha="left", va="center", fontsize=5.0, color=BAND_TITLE_COLOR)
        ax.text(geo["x1"], gh + 11.0, "median", ha="right", va="center", fontsize=5.0,
                color=BAND_TITLE_COLOR)
        for e in range(int(round(e1)) + 1):
            ax.text(tx + _pos(10.0 ** e), gh + 1.6, "1×" if e == 0 else f"{10 ** e}×", ha="center",
                    va="bottom", fontsize=5.0, color="#333333")
        for i, m in enumerate(METHODS):
            yc = T / 2 + (len(METHODS) - 1 - i) * (gh - T) / (len(METHODS) - 1)
            ax.plot([geo["r_marker_x"]], [yc], marker=MARKER[m], ms=4.6, ls="none", mfc=MCOLOR[m],
                    mec="white", mew=0.4)
            ax.text(geo["r_name_x"], yc, m, ha="left", va="center", fontsize=5.0, color="#333333")
            ax.add_patch(Rectangle((tx, yc - BAND_R_BAR_H / 2), tw, BAND_R_BAR_H, fc="#EDEDED", ec="none"))
            r_all = [r for r, _, _ in ratio[m]]
            q1, med, q3 = (float(np.percentile(r_all, q)) for q in (25, 50, 75))
            ax.plot([tx + _pos(min(r_all)), tx + _pos(max(r_all))], [yc, yc], color=MCOLOR[m], lw=0.6,
                    solid_capstyle="butt", zorder=5, gid=f"ratio:{m}:whisk")
            ax.add_patch(Rectangle((tx + _pos(q1), yc - 2.5), max(_pos(q3) - _pos(q1), 0.4), 5.0,
                                   fc=MCOLOR[m], ec="none", alpha=0.9, zorder=5.2, gid=f"ratio:{m}:box"))
            for r, ri, ci in ratio[m]:
                ax.plot([tx + _pos(r)] * 2, [yc - 3.5, yc + 3.5], color=MCOLOR[m], lw=SEED_TICK_LW,
                        alpha=SEED_TICK_ALPHA, zorder=5, gid=f"ratio:{m}:{ri}:{ci}")
            ax.plot([tx + _pos(med)], [yc], marker=MARKER[m], ms=4.6, ls="none", mfc=MCOLOR[m],
                    mec="white", mew=0.5, zorder=6, gid=f"ratio:{m}:med")
            ax.text(geo["x1"], yc, f"{med:.1f}×", ha="right", va="center", fontsize=6.0, fontweight="bold",
                    color="#222222", gid=f"ratio:{m}:label")
        print("汇总带 (seed-ratio)：跨 seed 标准差 ÷ 同格最稳方法的中位数 → "
              + "，".join(f"{m} {np.median([r for r, _, _ in ratio[m]]):.2f}×" for m in METHODS))
        return count
    elif SUMMARY_STYLE == "seed-grids":
        # (r) 备选：seed 敏感性。每个方法一张与 (q) 同构的 5×8 小方格图（行 = 指标、列 = 工况），
        # 灰度 = 该方法在这一格的跨 seed 标准差；每个指标行内按对数映到白 → 深灰
        # （该行 32 个格的最大值最深，最大值的 1/300 最浅；sd = 0 记最浅）
        right_letter()
        sdt = seed_sd_table(vals)
        cs, cg = 5.6, 1.2                               # 小方格边长、间距
        gw, gh_ = 8 * cs + 7 * cg, n_row * cs + (n_row - 1) * cg
        gx0 = geo["split_x"] + 11.0
        gap = (geo["x1"] - gx0 - len(METHODS) * gw) / (len(METHODS) - 1)
        gy0 = gh - 2.5 - gh_
        dmax = [max(max(v) for v in sdt[ri]) for ri in range(n_row)]
        cmap = LinearSegmentedColormap.from_list("seed_sd", ["#FFFFFF", "#262626"])
        span = np.log10(300.0)
        r_ = ax.figure.canvas.get_renderer()
        for i, m in enumerate(METHODS):
            gx = gx0 + i * (gw + gap)
            for ri in range(n_row):
                for ci in range(8):
                    t = float(np.clip(np.log10(max(sdt[ri][ci][i], 1e-300) / (dmax[ri] / 300.0)) / span, 0.0, 1.0))
                    ax.add_patch(Rectangle((gx + ci * (cs + cg), gy0 + (n_row - 1 - ri) * (cs + cg)),
                                           cs, cs, fc=cmap(t), ec="none", gid=f"grid:{i}:{ri}:{ci}"))
            t_ = ax.text(gx + gw / 2 + 2.4, gh + 4.0, m, ha="center", va="center", fontsize=5.0, color="#333333")
            w_txt = t_.get_window_extent(r_).width * 72.0 / ax.figure.dpi
            ax.plot([gx + gw / 2 + 2.4 - w_txt / 2 - 3.0], [gh + 4.0], marker=MARKER[m], ms=4.2, ls="none",
                    mfc=MCOLOR[m], mec="white", mew=0.4)
        cb_y, cb_h = 9.0, 3.5                           # 色标
        ax.imshow(np.linspace(0, 1, 256)[None, :], extent=(gx0, gx0 + gw, cb_y, cb_y + cb_h),
                  aspect="auto", cmap=cmap, interpolation="bilinear", zorder=2)
        ax.add_patch(Rectangle((gx0, cb_y), gw, cb_h, fc="none", ec="#777777", lw=0.4))
        ax.text(gx0 - 2.0, cb_y + cb_h / 2, "low", ha="right", va="center", fontsize=5.0, color="#333333")
        ax.text(gx0 + gw + 2.0, cb_y + cb_h / 2, "high", ha="left", va="center", fontsize=5.0, color="#333333")
        ax.text(gx0 + gw + 14.0, cb_y + cb_h / 2, f"across-seed sd; rows = metric, columns = case, as in ({letters[0]})",
                ha="left", va="center", fontsize=5.0, color=BAND_TITLE_COLOR)
        ax.text(geo["r_marker_x"] - 5.0, gh + 11.0, "Seed sensitivity", ha="left", va="center",
                fontsize=5.5, fontweight="bold", color="#222222")
        ax.text(gx0 + gw + 14.0, gh + 11.0, "one grid per method; each metric row on its own log scale",
                ha="left", va="center", fontsize=5.0, color=BAND_TITLE_COLOR)
        print("汇总带 (seed-grids)：每方法一张 5×8 灰度图，格 = 跨 seed 标准差")
        return count
    elif SUMMARY_STYLE == "unit-rows":          # 备选：一格 = 一次行最优，铺在 40 格的浅灰轨道上
        right_letter()
        tx, up, ut, pitch = 150.0, 6.0, 5.5, 9.5
        tw = n_cells * up
        for v in (0, n_cells // 2, n_cells):
            ax.text(tx + v * up - (up - ut) / 2, gh + 1.6, f"{v}", ha="center", va="bottom",
                    fontsize=5.0, color="#333333")
        head(tx - (up - ut) / 2, gh + 11.0, f"Row-best count (of {n_cells} cells)")
        for i, m in enumerate(METHODS):
            yc = gh / 2 + (1.5 - i) * pitch
            ax.plot([116.0], [yc], marker=MARKER[m], ms=4.2, ls="none", mfc=MCOLOR[m], mec="white", mew=0.4)
            ax.text(146.0, yc, m, ha="right", va="center", fontsize=5.0, color="#333333")
            for u in range(n_cells):
                ax.add_patch(Rectangle((tx + u * up, yc - ut / 2), ut, ut,
                                       fc=MCOLOR[m] if u < count[m] else "#F0F0F0", ec="none"))
            ax.text(geo["x1"], yc, f"{count[m]}", ha="right", va="center", fontsize=6.5,
                    fontweight="bold", color="#222222")
    elif SUMMARY_STYLE == "kpi":               # 右：不画图，四个带方法颜色的大数字
        right_letter()
        x0 = geo["grid_w"] + 24.0
        head(x0, geo["grid_h"] + 11.0, f"Row-best count (of {n_cells} cells)")
        for i, m in enumerate(METHODS):
            xc = x0 + (i + 0.5) * (geo["x1"] - x0) / 4
            ax.text(xc, gh / 2 + 7.0, f"{count[m]}", ha="center", va="center", fontsize=10,
                    fontweight="bold", color=MCOLOR[m])
            ax.plot([xc - 14.5], [gh / 2 - 4.5], marker=MARKER[m], ms=4.2, ls="none",
                    mfc=MCOLOR[m], mec="white", mew=0.4)
            ax.text(xc + 1.5, gh / 2 - 4.5, m, ha="center", va="center", fontsize=5.0, color="#333333")
    print(f"汇总带 ({SUMMARY_STYLE})：行最优格数（共 {n_cells}）"
          + "，".join(f"{m} {count[m]}" for m in METHODS))
    return count


def _arrow(ax, x_tail, x_tip, y):
    """刻度数字行上的小箭头：细杆 + 小实心三角头，尖端落在 x_tip。"""
    hl, hw = ARROW_HEAD
    ax.annotate("", xy=(x_tip, y), xytext=(x_tail, y), zorder=3,
                annotation_clip=False,
                arrowprops=dict(
                    arrowstyle=f"-|>,head_length={hl},head_width={hw}",
                    lw=ARROW_LW, color=ARROW_COLOR, mutation_scale=1,
                    shrinkA=0, shrinkB=0, capstyle="butt"))


def draw_metrics(ax, atype, scale, left_col, vals, letter):
    n_rows = len(METRIC_ROWS)
    y_lo, y_hi = -0.58, n_rows - 1 + 0.68
    # 1 行单位等于多少 pt（按面板实际高度换算，用于把 pt 尺寸换成数据单位）
    pt_per_unit = (ax.get_position().height * ax.figure.get_figheight() * 72.0
                   / (y_hi - y_lo))
    tick_hh = 0.5 * SEED_TICK_H_PT / pt_per_unit      # 竖线半高，全图同一个值
    key = (atype, scale)
    for ri, sp in enumerate(METRIC_ROWS):
        y = n_rows - 1 - ri
        kind, vmin, vmax, invert = sp["kind"], sp["vmin"], sp["vmax"], sp["invert"]

        def xpos(v):
            """指标值 → 标尺位置 [0, 1]；越界值落在端点（端点有 ≥/≤ 标注）。"""
            return pos(min(max(v, vmin), vmax), kind, vmin, vmax, invert)

        ax.plot([0, 1], [y, y], color="#9E9E9E", lw=1.0, zorder=3,
                clip_on=False)
        if kind == "log":
            # log 行以 subtick 暗示对数间距（线性行间距均匀，无需暗示）
            for tv in minors(kind, vmin, vmax, sp["ticks"]):
                p = pos(tv, kind, vmin, vmax, invert)
                ax.plot([p, p], [y, y - 0.10], color="#9E9E9E", lw=0.6,
                        zorder=3, clip_on=False)
        # 两端标注：本面板本行确有 seed 越界的一端才印 ≥/≤，否则印端点数值
        row = vals[ri][key]                 # 本行各方法的逐 seed 值
        ends = [(0.0, end_label(sp, row, 0)), (1.0, end_label(sp, row, 1))]
        majors = [(pos(tv, kind, vmin, vmax, invert), f"{tv:g}")
                  for tv in sp["ticks"]]
        for p, _ in majors + ends:
            ax.plot([p, p], [y, y - 0.16], color="#444444", lw=1.0,
                    zorder=3, clip_on=False)
        # 四列共用标尺：中间刻度的数字每组标一次，端点和越界符号逐例保留。
        labels = majors + ends if left_col else ends
        for p, txt in labels:
            ax.text(p, y + LABEL_DY, txt, ha="center", va="top",
                    fontsize=5.0, color="#333333", zorder=3)
        # 最优方向箭头（画在刻度数字行上）：一支指向右端（最优端）；
        # 理想值居中的行（目前没有）两支相向
        y_arr = y - 0.51
        if left_col and sp["ideal"] is None:
            _arrow(ax, ARROW_TAIL, ARROW_TIP, y_arr)
        elif left_col:
            p_ideal = pos(sp["ideal"], kind, vmin, vmax, invert)
            _arrow(ax, p_ideal - ARROW_GAP - ARROW_LEN, p_ideal - ARROW_GAP, y_arr)
            _arrow(ax, p_ideal + ARROW_GAP + ARROW_LEN, p_ideal + ARROW_GAP, y_arr)
        # 行名置于框外左侧（仅首列；x=-0.105 让开最宽的左端标注 "≥100"）
        if left_col:
            ax.text(-0.105, y, sp["label"], ha="right", va="center", fontsize=5.0,
                    color="#222222", linespacing=0.85)

        # 标记 = 各 seed 指标的均值；行最优见 best_methods
        means = {m: float(np.mean(row[m])) for m in METHODS}
        best = best_methods(means, sp)
        xs = {m: xpos(means[m]) for m in METHODS}
        # per-seed 细竖线：每个 seed 一条，画在它自己的指标值上（重合就重合）。
        # 高度、线宽全图统一（SEED_TICK_H_PT / SEED_TICK_LW）；zorder 5.5：在
        # 连线（3.5）之上、空心标记白底（6）与实心标记（7）之下，不露进标记内部
        for m in METHODS:
            for v in row[m]:
                pj = xpos(v)
                ax.plot([pj, pj], [y - tick_hh, y + tick_hh], color=MCOLOR[m],
                        lw=SEED_TICK_LW, alpha=SEED_TICK_ALPHA, zorder=5.5,
                        clip_on=False,
                        solid_capstyle="butt")

        # 连接线：从最左标记到最右标记的一整段，颜色 = 行最优。
        # 越界值与标记同样截断在标尺端点（不截断会画到标尺之外）
        lo, hi = min(xs.values()), max(xs.values())
        if hi - lo > 0.04:
            # Use legend order for the connector. All tied methods keep their filled markers.
            first = next(method for method in METHODS if method in best)
            ax.plot([lo, hi], [y, y], color=MCOLOR[first],
                    lw=1.3, alpha=0.8, zorder=3.5, clip_on=False)
        for m in METHODS:
            filled = m in best
            pj = xs[m]
            if filled:
                # 行最优：实心大标记，最上层
                ax.plot([pj], [y], marker=MARKER[m],
                        ms=MS_FILLED[m], ls="none",
                        markerfacecolor=MCOLOR[m], markeredgecolor="white",
                        markeredgewidth=MEW_FILLED, zorder=7, clip_on=False)
            else:
                # 其余：白底空心（白底挡住 seed 竖线不进入标记内部），
                # 在实心之下
                ax.plot([pj], [y], marker=MARKER[m], ms=MS[m],
                        ls="none", markerfacecolor="white",
                        markeredgecolor=MCOLOR[m],
                        markeredgewidth=MEW_OPEN[m], zorder=6, clip_on=False)
    panel_letter(ax, letter)
    # xlim 收成 (0,1)：标尺两端刻度与上排剖面面板的左右框线像素级对齐
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(y_lo, y_hi)
    ax.axis("off")


def main():
    plt.rcParams.update({
        "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.unicode_minus": False,
        "axes.linewidth": 0.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica",
        "mathtext.it": "Helvetica:italic",
        "mathtext.bf": "Helvetica:bold",
        # 字体嵌入：TrueType 42；svg 文字转路径留 None
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    profiles, vals, offscale = load_results()
    if offscale:
        print(f"超出剖面 y 轴范围的剖面 {len(offscale)} 条：")
        for atype, scale, method, seed, lo, hi in offscale:
            print(f"  {atype}-{scale} {method} s{seed}: [{lo:.4f}, {hi:.4f}]，"
                  f"y 轴 {YLIM[0]}")
    fig = plt.figure(figsize=(DOUBLE_COL, FIG_H_PT / 72.0))
    gs = fig.add_gridspec(4, 4, height_ratios=[ROW_H_PT[0], ROW_H_PT[1],
                                               ROW_H_PT[0], ROW_H_PT[1]],
                          hspace=GAP_PT / (sum(ROW_H_PT) / len(ROW_H_PT)),
                          wspace=GS_WSPACE, top=1.0 - (TOP_PT + BAND_EXTRA_PT) / FIG_H_PT,
                          bottom=BOTTOM_PT / FIG_H_PT,
                          left=GS_LEFT_FRAC, right=GS_RIGHT_FRAC)
    if SUMMARY_STYLE:
        draw_summary_band(fig, vals)
    letters = DETAIL_LETTERS if SUMMARY_STYLE else "abcdefghijklmnop"
    prof_axes, met_axes = {}, {}
    for ti, atype in enumerate(TYPES):
        prof_row, met_row = 2 * ti, 2 * ti + 1
        for col, scale in enumerate(SCALES):
            axp = fig.add_subplot(gs[prof_row, col])
            draw_profile(axp, col, atype, scale, letters[prof_row * 4 + col],
                         profiles)
            axp.set_xlabel("Distance (km)", fontsize=5.5, labelpad=1.5)
            axm = fig.add_subplot(gs[met_row, col])
            draw_metrics(axm, atype, scale, col == 0, vals,
                         letters[met_row * 4 + col])
            prof_axes[(ti, col)], met_axes[(ti, col)] = axp, axm
    for j, scale in enumerate(SCALES):
        p = prof_axes[(0, j)].get_position()
        fig.text(p.x0 + p.width / 2, p.y1 + TITLE_DY_PT / FIG_H_PT, COL_LABEL[scale],
                 ha="center", va="center", fontsize=7.5, fontweight="bold",
                 color="#222222")
    flat = prof_axes[(0, 0)].get_position()
    extreme = prof_axes[(0, len(SCALES) - 1)].get_position()
    guide_y = flat.y1 + 12 / FIG_H_PT
    guide_end = extreme.x0 + extreme.width / 2
    fig.add_artist(FancyArrowPatch(
        (flat.x0 + flat.width / 2, guide_y), (guide_end, guide_y),
        transform=fig.transFigure, arrowstyle="-|>", mutation_scale=5.5,
        linewidth=.55, color="#626262", shrinkA=0, shrinkB=0))
    fig.text(guide_end + 3 / FIG_W_PT, guide_y, "hard", va="center",
             fontsize=6.5, fontstyle="italic", color="#555555")
    for ti, name in enumerate(["Gaussian", "Square"]):
        p_top = prof_axes[(ti, 0)].get_position()
        p_bot = met_axes[(ti, 0)].get_position()
        fig.text(ROW_NAME_X_PT / FIG_W_PT, (p_top.y1 + p_bot.y0) / 2, name, rotation=90,
                 ha="center", va="center", fontsize=7.5, fontweight="bold",
                 color="#222222")
    # 图例：线型 + 标记符号同时描述（模型标记与指标面板一致）

    def _lh(key, label):
        stl = CURVE_STYLE[key]
        d = dict(label=label, color=stl["color"], ls=stl["ls"], lw=stl["lw"])
        if key in METHODS:
            d.update(marker=MARKER[key], ms=5.5, markerfacecolor=stl["color"],
                     markeredgecolor="white", markeredgewidth=0.5)
        return Line2D([0], [0], **d)

    handles = [_lh("truth", "Ground Truth")] + [_lh(m, m) for m in METHODS]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               frameon=False, fontsize=6,
               bbox_to_anchor=(0.5, 1.0 - LEGEND_DY_PT / FIG_H_PT),
               handlelength=3.2, handletextpad=0.6, columnspacing=1.2)
    save_cns_figure(fig, os.path.join(SCRIPT_DIR, "merged_fig06_metrics"))


def save_cns_figure(fig, base, dpi=300):
    """矢量 + 300 dpi 栅格双导出；不用 bbox_inches='tight'，页面就是图，保持 170.00 mm 精确宽。"""
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=dpi)
    # AGU 对 170 mm 宽的栅格图要求 2008–4016 px：300 dpi 的 PNG 是 2007 px，差 1 px。
    # 线条图优先投矢量 PDF；必须投栅格图时用这份 600 dpi 的 TIFF（LZW 压缩）
    # 用 PIL 转成不带透明通道的 RGB 再存（matplotlib 直接存 TIFF 是 RGBA，投稿系统一般不收）
    import io
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, dpi=600, format="png", facecolor="white")
    Image.open(buf).convert("RGB").save(base + "_600dpi.tiff", compression="tiff_lzw", dpi=(600, 600))
    print("saved:", base + ".pdf", "/", base + ".png", "/", base + "_600dpi.tiff")


if __name__ == "__main__":
    main()
