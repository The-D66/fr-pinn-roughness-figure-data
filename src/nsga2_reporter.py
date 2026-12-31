"""检查点实时汇报线程（driver 侧；独立 daemon 线程，不阻塞优化主循环）。

监视 nsga2_baseline 原子写出的 ckpt_<tag>.npz；每次更新即：
  1. 对最新膝点 / min-cost 剖面计算 NSE / RMSE（对照真值——仅用于汇报；
     反演与选点仍全程 truth-blind，与终态 metrics 的诊断列同口径）；
  2. 追加 progress_<tag>.csv 一行；
  3. 重绘 live 图 fig_live_<tag>.png（真值 + 各代膝点轨迹 + 当前解）。

matplotlib Agg 渲染 ~0.5s/次（每 10 代一次 ≈ 6 分钟一更），在 daemon 线程内
执行；优化主线程此时只在做 pool 结果归集（GIL 争用可忽略，前向全部在进程池）。
"""
import os
import threading
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm


class LiveReporter(threading.Thread):
    """轮询检查点文件并汇报；driver 在 run 结束后调用 stop()。"""

    def __init__(self, ckpt_path, truth, x_ctrl, out_csv, out_fig, poll=15.0):
        super().__init__(daemon=True)
        self.ckpt_path = ckpt_path
        self.truth = np.asarray(truth, dtype=float)          # 500 点真值
        self.x_ctrl = np.asarray(x_ctrl, dtype=float)        # 201 控制点坐标
        self.out_csv = out_csv
        self.out_fig = out_fig
        self.poll = float(poll)
        self._halt = threading.Event()
        self.last_gen = -1
        self.x500 = np.linspace(0.0, 10000.0, 500)

    # ---- NSE/RMSE（与 run_da_eight_cases.metrics 同定义） ----
    def _nse(self, n_ctrl_profile):
        p = np.interp(self.x500, self.x_ctrl, n_ctrl_profile)
        return float(1.0 - np.mean((p - self.truth) ** 2) / np.var(self.truth))

    def _rmse(self, n_ctrl_profile):
        p = np.interp(self.x500, self.x_ctrl, n_ctrl_profile)
        return float(np.sqrt(np.mean((p - self.truth) ** 2)))

    def _report(self):
        d = np.load(self.ckpt_path)
        gens = d['snap_gens']
        if len(gens) == 0 or int(gens[-1]) == self.last_gen:
            return
        self.last_gen = int(gens[-1])
        knee_n, mincost_n = d['snap_knee_n'], d['snap_mincost_n']
        knee_f = d['snap_knee_f']
        nse_k, nse_m = self._nse(knee_n[-1]), self._nse(mincost_n[-1])
        rmse_k = self._rmse(knee_n[-1])
        new_file = not os.path.exists(self.out_csv)
        with open(self.out_csv, 'a') as f:
            if new_file:
                f.write('ts,gen,nse_knee,rmse_knee,nse_mincost,'
                        'knee_f1,knee_f2,n_fwd\n')
            f.write(f'{time.strftime("%F %T")},{self.last_gen},'
                    f'{nse_k:.4f},{rmse_k:.5f},{nse_m:.4f},'
                    f'{knee_f[-1][0]:.4f},{knee_f[-1][1]:.4f},{int(d["n_fwd"])}\n')

        # live 图：真值 + 膝点轨迹（冷→暖）+ 当前解
        fig, ax = plt.subplots(figsize=(8.2, 4.4))
        ax.axvspan(0, 1000, color='0.94', zorder=0)
        ax.axvspan(9000, 10000, color='0.94', zorder=0)
        colors = cm.viridis(np.linspace(0.05, 0.95, max(len(gens), 1)))
        for c, kn in zip(colors, knee_n):
            ax.plot(self.x_ctrl, kn, color=c, lw=1.1, alpha=0.85)
        ax.plot(self.x500, self.truth, 'k--', lw=2.0, label='Truth', zorder=6)
        ax.plot(self.x_ctrl, knee_n[-1], color='#D95F02', lw=1.8,
                label=f'knee gen {self.last_gen} (NSE {nse_k:.3f})', zorder=5)
        ax.plot(self.x_ctrl, mincost_n[-1], color='#7570B3', lw=1.2, ls=':',
                label=f'min-cost (NSE {nse_m:.3f})', zorder=4)
        ax.set_xlabel('x [m]')
        ax.set_ylabel("Manning's n")
        ax.set_ylim(0.02, 0.12)
        ax.legend(loc='upper right', fontsize=8.5)
        ax.set_title('live: knee n(x) by checkpoint (cold=early)')
        fig.tight_layout()
        fig.savefig(self.out_fig, dpi=140)
        plt.close(fig)
        print(f'[live] gen {self.last_gen}: knee NSE {nse_k:.4f} '
              f'(min-cost {nse_m:.4f}, f1 {knee_f[-1][0]:.2f}, '
              f'f2 {knee_f[-1][1]:.2f})', flush=True)

    def run(self):
        mtime = -1.0
        while not self._halt.is_set():
            try:
                m = os.path.getmtime(self.ckpt_path)
                if m != mtime:
                    mtime = m
                    self._report()
            except (FileNotFoundError, OSError, ValueError, KeyError):
                pass  # 半写文件/首帧未到：下一轮再试（原子写在多数情况下已规避）
            self._halt.wait(self.poll)

    def stop(self):
        self._halt.set()
        self.join(timeout=10)
        try:  # 终帧补报（若 stop 前最后一拍未轮询到）
            self._report()
        except Exception:
            pass
