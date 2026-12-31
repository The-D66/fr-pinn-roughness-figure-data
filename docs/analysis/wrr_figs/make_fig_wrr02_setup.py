#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""图 2 的渠道、入流过程和时间窗口。

在仓库根目录运行 python -B scripts/reproduce.py scratch/setup --figures 2。"""
import os

import numpy as np

from wrr_fig_common import (
    OUTDIR, SEMANTIC_COLORS, check_layout, new_fig, save_figure, use_style, write_caption,
)
import config  # noqa: E402 （wrr_fig_common 已把 src/ 放进 sys.path）

use_style()

# 正文式 (22)：A=0.05、x_c=4200 m、σ=300 m；n_b=0.03。正文式 (23)：T_sim=3 h；训练窗 t'∈[1,3] h
BUMP = (0.05, 4200.0, 300.0)
N_BASE = 0.03
T_SIM = 10800.0
T_USED = (3600.0, 10800.0)
assert config.MANNING_BASE == N_BASE, config.MANNING_BASE
assert [tuple(map(float, b)) for b in config.MANNING_BUMPS] == [BUMP], config.MANNING_BUMPS

W_MM, H_MM = 170.0, 62.0


def main():
    fig = new_fig(W_MM, H_MM, layout='constrained')

    # ===== (a) 糙率异常分布 n(x) =====
    ax1 = fig.add_subplot(1, 2, 1)
    x = np.linspace(0, 10000, 2000)
    amp, mu, sigma = BUMP
    n_profile = N_BASE + amp * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

    ax1.plot(x / 1000, n_profile, color=SEMANTIC_COLORS['truth'], lw=1.2)
    ax1.axhline(y=N_BASE, color=SEMANTIC_COLORS['guide'], ls='--', lw=0.5,
                label=rf'$n_b(x)={N_BASE:.2f}$')
    ax1.annotate(
        f'$A={amp}$\n$x_c={int(mu)}$ m\n$\\sigma={int(sigma)}$ m',
        xy=(mu / 1000, N_BASE + amp),
        xytext=(mu / 1000 + 1.5, 0.055),
        arrowprops=dict(arrowstyle='->', color=SEMANTIC_COLORS['fr_pinn'], lw=0.8),
        color=SEMANTIC_COLORS['truth'],
        bbox=dict(boxstyle='round,pad=0.2', fc='white',
                  ec=SEMANTIC_COLORS['fr_pinn'], alpha=0.9, lw=0.5),
    )
    ax1.axvspan((mu - 3 * sigma) / 1000, (mu + 3 * sigma) / 1000,
                alpha=0.12, color=SEMANTIC_COLORS['fr_pinn'])

    ax1.set_xlabel('Distance $x$ (km)')
    ax1.set_ylabel("Manning's Roughness $n$ (s m$^{-1/3}$)")
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0.02, 0.09)
    ax1.set_yticks([0.02, 0.04, 0.06, 0.08])    # 固定刻度，避免面板高度改变时自动加密
    ax1.legend(loc='upper right')
    ax1.set_title('(a) Roughness Field', loc='left')

    # ===== (b) 入流过程 Q_in(t) =====
    ax2 = fig.add_subplot(1, 2, 2)
    t_full = np.linspace(0, T_SIM, 1000)
    Q_in = 20 + 10 * np.sin(2 * np.pi * t_full / T_SIM) * (T_SIM - t_full) / T_SIM

    ax2.plot(t_full / 3600, Q_in, color=SEMANTIC_COLORS['esmda'], lw=1.2, label='$Q_{in}(t)$')
    ax2.axhline(y=20, color=SEMANTIC_COLORS['guide'], ls='--', lw=0.5,
                label='$Q_0=20$ m$^3$/s')
    ax2.axvspan(T_USED[0] / 3600, T_USED[1] / 3600, alpha=0.35,
                color=SEMANTIC_COLORS['inactive'], label='Study Window')

    peak_idx = np.argmax(Q_in)
    ax2.annotate(
        f'Peak: {Q_in[peak_idx]:.1f} m$^3$/s',
        xy=(t_full[peak_idx] / 3600, Q_in[peak_idx]),
        xytext=(t_full[peak_idx] / 3600 + 0.5, Q_in[peak_idx] - 3),
        arrowprops=dict(arrowstyle='->', color=SEMANTIC_COLORS['esmda'], lw=0.8),
        color=SEMANTIC_COLORS['esmda'],
    )

    ax2.set_xlabel("Time $t'$ (hr)")
    ax2.set_ylabel('Discharge $Q$ (m$^3$/s)')
    ax2.set_xlim(0, T_SIM / 3600)
    ax2.set_ylim(8, 32)
    ax2.legend(loc='lower left')
    ax2.set_title('(b) Upstream Discharge', loc='left')

    ok = check_layout(fig, 'fig02')
    stem = os.path.join(OUTDIR, 'fig02_setup')
    save_figure(fig, stem)
    write_caption(stem, r"""
Figure 2. Numerical setup. (a) The channel has background roughness $n_b(x)=0.03$ and a Gaussian
anomaly ($A=0.05$, $x_c=4{,}200$~m, $\sigma=300$~m); the shaded band is $x_c\pm3\sigma$. (b) The
shaded portion of the inflow hydrograph marks the training window, $t'\in[1,3]$~h. Manning's $n$ is
in s~m$^{-1/3}$.
""")
    print('  版面自检通过' if ok else '  版面自检未通过')


if __name__ == '__main__':
    main()
