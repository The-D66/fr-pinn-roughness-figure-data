#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""图 5 的八个预设糙率剖面。

Extreme 工况的峰值增量为 0.12，方形异常的半宽为 2σ。
运行 python -B scripts/reproduce.py scratch/profiles --figures 5 核对并绘图。"""
import glob
import os

import numpy as np

from wrr_fig_common import (
    OUTDIR, REPO, SEMANTIC_COLORS, check_layout, new_fig, save_figure, use_style, write_caption,
)

use_style()

N_BASE = 0.03
XC = 4200.0
# (名称, A, σ, 颜色, 线型)：A 与 σ 是八个实验的真值参数，cross_check() 用落盘真值核对
CASES = [
    ('Flat', 0.02, 1000.0, SEMANTIC_COLORS['pinn'], '--'),
    ('Standard', 0.05, 300.0, SEMANTIC_COLORS['4dvar'], '-'),
    ('Sharp', 0.08, 100.0, SEMANTIC_COLORS['fr_pinn'], '-.'),
    ('Extreme', 0.12, 20.0, SEMANTIC_COLORS['esmda'], '-'),
]
UNIT = ' (s m$^{-1/3}$)'
W_MM, H_MM = 170.0, 58.0


def gaussian(x, A, sigma):
    """正文式 (22)：n_b + A exp[−(x − x_c)² / (2σ²)]。"""
    return A * np.exp(-((x - XC) ** 2) / (2 * sigma ** 2))


def square(x, A, sigma):
    """与 src/pyclaw_solver.py::get_manning_array 的方形异常相同：[x_c − 2σ, x_c + 2σ] 内抬高 A。"""
    w = 2.0 * sigma
    y = np.zeros_like(x)
    y[(x >= XC - w) & (x <= XC + w)] = A
    return y


def cross_check():
    """用八个 v4 实验落盘的真值（inverse_results_annotated.npy 的 n_true）逐条核对八条曲线。"""
    worst = 0.0
    n_checked = 0
    for d in sorted(glob.glob(os.path.join(REPO, 'src', 'outs', '20260702-*_fr_pinn_*_v4'))):
        res = np.load(os.path.join(d, 'data', 'inverse_results_annotated.npy'), allow_pickle=True).item()
        shape, case = os.path.basename(d).split('_fr_pinn_')[1].replace('_v4', '').split('_')
        name, A, sigma = next((c[0], c[1], c[2]) for c in CASES
                              if c[0].lower().startswith(case[:4]))
        fn = gaussian if shape == 'gaussian' else square
        diff = np.max(np.abs(N_BASE + fn(res['x'], A, sigma) - res['n_true']))
        worst = max(worst, diff)
        n_checked += 1
        print(f'  核对 {shape:8s} {name:9s} A={A:.2f} σ={sigma:5.0f} m：对落盘真值的最大差 {diff:.1e}')
    print(f'  共核对 {n_checked} 个实验，最大差 {worst:.1e}')
    assert n_checked == 8 and worst < 1e-12, (n_checked, worst)


def main():
    cross_check()
    x = np.linspace(0, 10000, 2000)
    fig = new_fig(W_MM, H_MM, layout='constrained')
    panels = [(gaussian, '(a) Gaussian Anomalies'), (square, '(b) Square Anomalies')]
    for i, (fn, title) in enumerate(panels):
        ax = fig.add_subplot(1, 2, i + 1)
        for name, A, sigma, color, ls in CASES:
            ax.plot(x / 1000, N_BASE + fn(x, A, sigma), ls=ls, color=color, lw=1.2,
                    label=rf'{name} ($A$={A:.2f})')
        ax.axhline(y=N_BASE, color=SEMANTIC_COLORS['guide'], ls='-', lw=0.6, alpha=0.7)
        ax.axvline(x=XC / 1000, color=SEMANTIC_COLORS['guide'], ls=':', lw=0.5, alpha=0.6)
        ax.set_xlabel(r'Distance $x$ (km)')
        ax.set_ylabel(r"Manning's $n$" + UNIT)
        ax.set_xlim(0, 10)
        ax.set_yticks([0.05, 0.10, 0.15])          # 固定刻度，避免面板高度改变时自动加密
        ax.legend(loc='upper right', ncol=1, handlelength=1.6)
        ax.set_title(title, loc='left')
    ok = check_layout(fig, 'fig05')
    stem = os.path.join(OUTDIR, 'fig05_anomaly_profiles')
    save_figure(fig, stem)
    write_caption(stem, r"""
Figure 5. Eight roughness anomalies with $n_b(x)=0.03$ and $x_c=4{,}200$~m: (a) Gaussian and
(b) square, each with four realizations. The amplitude $A$ is 0.02, 0.05, 0.08 and 0.12 for the
Flat ($\sigma=1{,}000$~m), Standard (300~m), Sharp (100~m) and Extreme (20~m) cases; a square
anomaly is raised by $A$ over $x_c\pm2\sigma$, i.e. a total width of 4$\sigma$ (4000, 1200, 400 and
80~m). Manning's $n$ is in s~m$^{-1/3}$.
""")
    print('  版面自检通过' if ok else '  版面自检未通过')


if __name__ == '__main__':
    main()
