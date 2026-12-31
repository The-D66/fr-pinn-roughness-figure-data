"""
噪声稳健性扫描：在 L1/L2/L3 三档观测噪声下复现 v4 核心 8 算例对比。

- 噪声为绝对单位（sigma_h [m], sigma_u [m/s]），注入协议见 obs_noise.py；
- 实验配置与 run_all_v4.py 的 v4 完全一致（cycles=3, 6000/2000, w_tv=0.005 …），
  仅追加 noise_sigma_h / noise_sigma_u / noise_seed / grad_time_smooth_window；
- 实验命名 <model>_<atype>_<shape>_v4_L{level}_s{seed}，支持断点续跑
  （仅复用 v2 目录中配置、代码、真值、产物校验一致的完整训练）；
- L0（无噪）不在此驱动中：按计划复用归档 src/outs/*_v4 结果。

用法（在 src/ 下运行）：
  ../.venv/bin/python run_noise_sweep.py --level L1 --dry-run
  ../.venv/bin/python run_noise_sweep.py --level L1
  ../.venv/bin/python run_noise_sweep.py --level L3 --models fr_pinn \
      --cases gaussian:standard --no-grad-time   # grad_time 消融
"""
import argparse
import json
import time
from pathlib import Path
import wrr_archive as archive
from utils.logger import setup_output_dir
from obs_noise import PROTOCOL
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch

import pyclaw_solver
import config

# ── PyClaw 网格数 monkeypatch（与 run_all_v4.py 相同）──
import clawpack.pyclaw as pyclaw_mod

_orig_dim = pyclaw_mod.Dimension
_ncells_global = [8000]


def _patched_dim(*args, **kwargs):
    if len(args) >= 3 and args[2] == 8000:
        args = list(args)
        args[2] = _ncells_global[0]
    elif kwargs.get('num_cells') == 8000:
        kwargs['num_cells'] = _ncells_global[0]
    return _orig_dim(*args, **kwargs)


pyclaw_mod.Dimension = _patched_dim

# 噪声档（与 run_da_eight_cases.NOISE_LEVELS 一致）：
# L1 雷达+平均 ADCP（h 0.3% / u 0.9%），L2 压力式+单次声学，L3 严苛。
# grad_time_smooth_window: L1 不平滑（噪声可忽略），L2/L3 差分前 SG 预平滑。
# L0 仅用于重构后的回归验证（应复现归档 *_v4 结果），不参与稳健性扫描。
NOISE_LEVELS = {
    'L0': dict(sigma_h=0.0, sigma_u=0.0, grad_window=0),
    'L1': dict(sigma_h=0.003, sigma_u=0.01, grad_window=0),
    'L2': dict(sigma_h=0.01, sigma_u=0.03, grad_window=11),
    'L3': dict(sigma_h=0.05, sigma_u=0.05, grad_window=21),
}

SHAPES = [
    ('standard', (0.05, 4200.0, 300.0)),
    ('sharp', (0.08, 4200.0, 100.0)),
    ('extreme', (0.12, 4200.0, 20.0)),
    ('flat', (0.02, 4200.0, 1000.0)),
]
TYPES = ['gaussian', 'square']

BASE_EXP = {
    "n_sensors": 9,
    "cross_training": True,
    "loss_vol": True,
    "loss_grad_time": True,
    "adaptive_weights": True,
    "rar": True,
    "viscosity": False,
    "ic": True,
    "noise_level": 0.0,
    "cycles": 3,
    "epochs_per_step_A": 6000,
    "epochs_per_step_B": 2000,
    "w_tv_stepA": 0.0,
    "w_tv": 0.005,
    "huber_tv_eps": 0.05,
    "n_bound_min": 0.01,
    "n_bound_max": 0.25,
    "es_patience": 5,
    "es_delta": 0.03,
    "es_min_epochs": 200,
    "w_tv_w": 0.005,
    "w_sparse_w": 0.001,
}
MODEL_EXPS = {
    'fr_pinn': dict(BASE_EXP, fourier=True, param_net="RBF", n_rbf_centers=200),
    'pure_pinn': dict(BASE_EXP, fourier=False, param_net="MLP"),
}


def find_completed(exp, root):
    # Reuse only verified pre-GN training data from the same inputs and code.
    if not exp.get("data_path"):
        return None
    for d in sorted(Path(root).glob("*_"+exp["name"]), reverse=True):
        try:
            if json.loads((d/"train_status.json").read_text())["status"] != "complete":
                continue
            m = json.loads((d/"data/run_manifest.json").read_text())
            if (m["config"] == json.loads(json.dumps(exp)) and
                    m["source_sha256"] == archive.sources() and
                    m["truth_sha256"] == archive.digest(exp["data_path"])):
                archive.verify(d)
                return d
        except (OSError, KeyError, ValueError):
            continue


def train_config(exp, root, force=False):
    """Run a single resolved config. Relative readers see only this run's truth."""
    root = Path(root).resolve()
    if exp.get("data_path"):
        exp["data_path"] = str(Path(exp["data_path"]).absolute())
    existing = None if force else find_completed(exp, root)
    if existing:
        print("[reuse]", existing)
        return existing
    from train_curriculum import Trainer
    started = time.monotonic()
    dirs = setup_output_dir(exp['name'], base_dir=root)
    folder = Path(dirs['root'])
    initial = Path.cwd()
    try:
        with archive.stage(folder, 'prepare'):
            work = folder/'work'
            work.mkdir()
            os.chdir(work)
            _ncells_global[0] = 16000
            pyclaw_solver.ANOMALY_TYPE = exp['anomaly_type']
            config.MANNING_BUMPS = exp['physics_bumps']
            truth = work/'pyclaw_solution.npy'
            if exp.get('data_path'):
                truth.symlink_to(Path(exp['data_path']).resolve(strict=True))
            else:
                pyclaw_solver.run_simulation(override_bumps=exp['physics_bumps'])
                exp['data_path'] = str(truth)
            print('truth:', truth.resolve(strict=True))
            np.random.seed(exp['seed'])
            torch.manual_seed(exp['seed'])
        diag = exp.pop('diag_newton', None)
        trainer = Trainer(exp, output_dirs=dirs, run_started=started)
        if diag:
            from wrr_newton_diag import run
            trainer.exp_config['diag_newton'] = diag
            with archive.stage(folder, 'diagnostic'):
                run(trainer)
        else:
            trainer.train()
    finally:
        os.chdir(initial)
    return folder


def run_one(model_tag, exp_base, shape_name, bumps, atype, level_cfg, args, tag):
    exp = dict(exp_base)
    if args.n_sensors is not None:      # 观测密度覆盖
        exp['n_sensors'] = args.n_sensors
    if args.noise_sigma_h is not None:  # 噪声覆盖
        exp['noise_sigma_h'] = args.noise_sigma_h
    if args.noise_sigma_u is not None:
        exp['noise_sigma_u'] = args.noise_sigma_u
    exp.update(
        noise_sigma_h=(args.noise_sigma_h if args.noise_sigma_h is not None
                       else level_cfg['sigma_h']),
        noise_sigma_u=(args.noise_sigma_u if args.noise_sigma_u is not None
                       else level_cfg['sigma_u']),
        noise_seed=args.noise_seed if args.noise_seed is not None else args.seed,
        noise_protocol=PROTOCOL, anomaly_type=atype, case=shape_name,
        grad_time_smooth_window=args.grad_window
        if args.grad_window is not None else level_cfg['grad_window'],
        # 协议：观测以原始噪声形式进入 data loss（与 DA 对称，不做预滤波）；
        # 时间导数目标单独用 SG 平滑（grad_time_smooth_window）
        denoise=False,
        seed=args.seed,
    )
    exp['noise_scope'] = args.scope
    # sealed 必须传入 Trainer（train_curriculum 读 exp_config['sealed'] 控制
    # 真值诊断/评估抑制）。
    exp['sealed'] = bool(args.sealed)
    if args.no_ic:
        exp['ic'] = False
    else:
        exp['ic_mode'] = args.ic_mode
        if args.ic_mode == 'stations_smooth':
            exp['ic_smooth_window'] = args.ic_window
        if args.ic_mode == 'background_oi':
            exp['bg_num_cells'] = args.bg_num_cells
            if args.w_ic is None:
                exp['w_ic'] = 100.0  # bg-OI 目标场误差大，默认降权
    # 统一信息协议：BC 来源（truth=历史；station_extrap=观测外推；none=消融）
    exp['bc_mode'] = args.bc_mode
    # 2b proxy 粗糙度惩罚（预注册 λ=0.01，不扫参）；2c LOO 时间划分
    exp['proxy_tv_lam'] = args.proxy_tv
    exp['time_split'] = args.time_split
    if args.rbf_ms:
        exp['param_net'] = 'RBF-MS'
        exp['w_group'] = args.w_group
    if args.hat_net:                # G3 阶跃感知 hat 基（方台工况，2026-11-13）
        exp['param_net'] = 'HAT'
        exp['hat_spacing_m'] = args.hat_spacing
    if args.bank_net:               # U1 两族基库（B-库路径，2026-11-16）
        exp['param_net'] = 'BANK'
        exp['bank_spacing_m'] = args.bank_spacing
    if args.no_fourier:             # 消融:状态网 FFE→raw
        exp['fourier'] = False
    if args.padded_raw:             # 消融:raw 输入零填充到 128 维
        exp['fourier'] = False
        exp['state_input_mode'] = 'padded_raw'
    if args.state_layers is not None:
        exp['state_layers'] = args.state_layers
    if args.state_width is not None:
        exp['state_width'] = args.state_width
    if args.param_net:              # 消融:参数网显式选择
        exp['param_net'] = args.param_net
    if args.joint_training:         # 消融:全程联合训练
        exp['cross_training'] = False
    if args.q_storage_corr:
        # v3.3：Q_est 蓄量修正估计器（与 DA --q-storage-corr 同实现）
        exp['q_storage_corr'] = True
    if args.ic_mode == 'background_oi':
        # v3.2 共享结构先验：真值族 = n_b + 非负凸起。显式覆盖 BASE_EXP 的
        # 0.01——此前 'not in exp' 是死代码（BASE_EXP 已含该键），v3.2/v3.3
        # 的协议臂实际运行在 [0.01,0.25]，与 DA 的 [n_b,0.25] 不对称
        # （审计，manifest 证实）
        exp['n_bound_min'] = 0.03
        # v3.4：协议臂似然白化（truth-blind 固定开启，与 DA 的 R 白化对齐）
        exp['whiten_data'] = True
    if args.w_tv is not None:
        exp['w_tv'] = args.w_tv
    if args.w_sparse_w is not None:
        exp['w_sparse_w'] = args.w_sparse_w
    if args.epochs_a is not None:
        exp['epochs_per_step_A'] = args.epochs_a
    if args.epochs_b is not None:
        exp["epochs_per_step_B"] = args.epochs_b
    if args.cycles is not None:
        exp['cycles'] = args.cycles
    if args.w_ic is not None:
        exp['w_ic'] = args.w_ic
    if args.w_grad is not None:
        exp['w_grad'] = args.w_grad
    if args.joint_epochs is not None:
        exp['joint_epochs'] = args.joint_epochs
        exp['joint_lr'] = 2e-4
        exp['W_DATA_J'] = 20.0
        exp['W_IC_J'] = 100.0
        exp['W_BC_J'] = 20.0
        exp['W_PDE_J'] = 200.0
        exp['W_TV_J'] = 0.005
    if args.rbf_sigma_m is not None:
        exp['rbf_sigma_init_m'] = args.rbf_sigma_m
        exp['rbf_freeze_sigma'] = args.freeze_sigma
    if args.rbf_ms_scales:
        exp['rbf_ms_scales'] = args.rbf_ms_scales
    if args.group_scales_w:
        exp['group_scales_w'] = args.group_scales_w
    if args.no_grad_time:
        exp['loss_grad_time'] = False
    # P1a 核数据项 / volume-BC 消融 / 真值复用
    if args.kernel:
        exp['kernel_weight'] = args.kernel_weight
        exp['kernel_sigma_eff'] = args.kernel_sigma_eff
        exp['kernel_num_cells'] = args.kernel_num_cells
        exp['kernel_num_workers'] = args.kernel_num_workers
        exp['step_b_ds2_sigma'] = .060
        if args.kernel_nuisance != 'none':
            exp['kernel_nuisance'] = args.kernel_nuisance
        if args.kernel_u:
            exp['kernel_u'] = True
            exp['kernel_sigma_u_eff'] = args.kernel_sigma_u_eff
        if args.kernel_windows:
            exp['kernel_windows'] = args.kernel_windows
        if args.kernel_numerical:
            exp['kernel_numerical'] = True
            if args.kernel_loss != 'huber':
                exp['kernel_loss'] = args.kernel_loss
            exp['kernel_num_spacing'] = args.kernel_num_spacing
            exp['kernel_num_zone'] = tuple(args.kernel_num_zone)
            if args.kernel_num_grid != 'zone':   # U1 S1 去位置化网格
                exp['kernel_num_grid'] = args.kernel_num_grid
    # L-M 局部逆 Manning / joint 保留核项(D-kernel)
    if args.lm:
        exp['lm'] = True
        exp['lm_sigma'] = args.lm_sigma
    if args.joint_kernel:
        exp['joint_kernel'] = True
    if args.diag_newton:
        exp['diag_newton'] = os.path.abspath(args.diag_newton)
    if args.kernel_ds2_sigma:
        exp['kernel_ds2_sigma'] = args.kernel_ds2_sigma
    if args.w_vol is not None:
        exp['w_vol'] = args.w_vol
    if args.w_bc is not None:
        exp['w_bc'] = args.w_bc
    if args.data_path:
        exp['data_path'] = os.path.abspath(args.data_path)
    exp["name"] = f"{model_tag}_{atype}_{shape_name}_v4_{tag}"
    exp["physics_bumps"] = [bumps]

    if args.dry_run:
        print("[dry]",json.dumps(exp,ensure_ascii=False))
        return
    run = train_config(exp, args.output_root, args.force)
    if not args.diag_newton and (args.gn_final_step is not None or args.fit):
        from wrr_gn import process
        process(run, args.gn_final_step or 0., args.gn_conc_thr if args.gn_conc_route else None,
                args.kernel_num_workers, fit=args.fit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--level', choices=sorted(NOISE_LEVELS), required=True)
    parser.add_argument('--models', default='fr_pinn,pure_pinn',
                        help='comma-separated: fr_pinn,pure_pinn')
    parser.add_argument('--cases', default=None,
                        help='comma list like gaussian:standard,square:extreme; default all 8')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--grad-window', type=int, default=None,
                        help='override grad_time Savitzky-Golay window')
    parser.add_argument('--no-grad-time', action='store_true',
                        help='disable grad_time loss (noise ablation)')
    parser.add_argument('--joint-epochs', type=int, default=None,
                        help='D1: joint fine-tune epochs after cycles (default off)')
    parser.add_argument('--rbf-ms-scales', type=lambda s: tuple(
        float(x) for x in s.split(',')), default=None,
                        help='RBF-MS 尺度谱(m)，如 25,75,225,450,900；'
                             '默认 (25,75,225) 冻结行为')
    parser.add_argument('--group-scales-w', type=lambda s: tuple(
        float(x) for x in s.split(',')), default=None,
                        help='RBF-MS per-scale L2,1 倍率（多尺度 λ，如 '
                             '8,2,1=25m×8/75m×2/225m×1）；默认跨尺度聚合')
    parser.add_argument('--rbf-sigma-m', type=float, default=None,
                        help='D2a: RBF initial width in meters (default 2.25/M normalized)')
    parser.add_argument('--freeze-sigma', action='store_true',
                        help='D2a: freeze RBF widths (prevent collapse to ~375m)')
    parser.add_argument('--scope', choices=['stations', 'all'], default='stations',
                        help="stations: 只扰动 9 站 h/u（v2 协议）；"
                             "all: IC/BC/volume 边界 q 一并扰动（V-A 全扰动）")
    parser.add_argument('--no-ic', action='store_true',
                        help='disable the IC loss entirely (V-B 无 IC 对照)')
    parser.add_argument('--ic-mode', choices=['full_field', 'stations',
                                              'stations_smooth', 'background_oi'],
                        default='full_field',
                        help="IC target coverage: full-field 500 pts, 9 stations "
                             "(V-C), 9 stations with short-window smoothing "
                             "(V-D 站点平滑 IC), or background-OI spin-up IC "
                             "(统一信息协议 1.5)")
    parser.add_argument('--ic-window', type=int, default=13,
                        help='stations_smooth window in frames (dt=10s), default 13')
    parser.add_argument('--bc-mode', choices=['truth', 'station_extrap', 'boundary_station', 'none'],
                        default='truth',
                        help="BC source: truth (历史), station_extrap (观测外推，"
                             "统一信息协议 1.4), boundary_station (边界视为测站："
                             "真值边界列+同规格噪声), "
                             "none (W_BC=0 消融)")
    parser.add_argument('--proxy-tv', type=float, default=0.0,
                        help='2b: proxy roughness penalty lambda (pre-registered '
                             '0.01; 0 = off)')
    parser.add_argument('--time-split', type=float, default=1.0,
                        help='2c: LOO time split fraction for training '
                             '(e.g. 0.8; 1.0 = off)')
    parser.add_argument('--rbf-ms', action='store_true',
                        help='3a: multi-scale RBF param net (25/75/225 m)')
    parser.add_argument('--no-fourier', action='store_true',
                        help='消融:状态网退 FFE→raw MLP 输入(exp fourier=False,'
                             'token _nofe)')
    parser.add_argument('--padded-raw', action='store_true',
                        help='消融:raw 输入零填充到 128 维，与 FFE 同首层参数量'
                             '(exp state_input_mode=padded_raw, token _praw)')
    parser.add_argument('--state-layers', type=int, default=None,
                        help='状态网隐藏层数覆盖(默认 4;token _slN)')
    parser.add_argument('--state-width', type=int, default=None,
                        help='状态网隐藏层宽度覆盖(默认 64;token _swN)')
    parser.add_argument('--param-net', choices=['RBF-MS', 'MLP'], default=None,
                        help='消融:参数网显式选择(token _pmlp 当 MLP)')
    parser.add_argument('--joint-training', action='store_true',
                        help='消融:cross_training=False→全程联合训练'
                             '(无 Step A/B 冻结交替,token _jt)')
    parser.add_argument('--hat-net', action='store_true',
                        help='G3 hat 基参数化（阶跃感知，方台工况）')
    parser.add_argument('--hat-spacing', type=float, default=25.0,
                        help='hat 节点距(m)，默认 25 对齐 DA c400')
    parser.add_argument('--bank-net', action='store_true',
                        help='U1 两族基库 {hat25,g75,g225}（单位 L2 归一，'
                             'group L2,1 族选择）')
    parser.add_argument('--bank-spacing', type=float, default=25.0)
    parser.add_argument('--q-storage-corr', action='store_true',
                        help='v3.3: storage-corrected Q_est estimator (same as DA '
                             'side; multi-station mean has +2.44 m3/s bias)')
    parser.add_argument('--w-group', type=float, default=0.002,
                        help='3a: group L2,1 weight for multi-scale RBF '
                             '(pre-registered 0.002)')
    parser.add_argument('--bg-num-cells', type=int, default=2000,
                        help='background-OI spin-up PyClaw grid cells (default 2000)')
    parser.add_argument('--w-tv', type=float, default=None,
                        help='override w_tv (Step B TV weight)')
    parser.add_argument('--w-sparse-w', type=float, default=None,
                        help='override w_sparse_w (RBF weight L1)')
    parser.add_argument('--epochs-a', type=int, default=None,
                        help='override epochs_per_step_A')
    parser.add_argument('--cycles', type=int, default=None,
                        help='override number of alternating cycles')
    parser.add_argument('--w-ic', type=float, default=None,
                        help='override IC loss weight (default 500; V-C 9点IC 可降)')
    parser.add_argument('--w-grad', type=float, default=None,
                        help='override grad_time loss weight (default 10)')
    parser.add_argument('--force', action='store_true',
                        help='rerun even if a completed output dir exists')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--sealed', action='store_true',
                        help='prereg sealed mode: suppress truth-NSE stdout/CSV '
                             'for terminal seeds (frozen analysis computes them '
                             'post-Gate-E); val_misfit still written')
    parser.add_argument('--data-path', default=None,
                        help='预生成真值 npy 的绝对路径(与 DA 同源,hash 入 '
                             'manifest);设置后跳过 PyClaw 真值生成(~2.5h→0),'
                             'cwd 的 pyclaw_solution.npy 重定向为该文件的 symlink')
    parser.add_argument('--kernel', action='store_true',
                        help='P1a 敏感性核数据项:Step B 中给 n 一条 DA 同款'
                             '线性化观测通路(独立前向参考+解析核,逐 cycle '
                             '重线性化;见 kernel_term.py)')
    parser.add_argument('--kernel-weight', type=float, default=1.0)
    parser.add_argument('--kernel-sigma-eff', type=float, default=0.015,
                        help='核残差标定 [m],含模型误差(观测 σ 只是下限)')
    parser.add_argument('--kernel-num-cells', type=int, default=2000,
                        help='核参考前向的 PyClaw 网格(与 bg-OI 同默认)')
    parser.add_argument('--kernel-nuisance',
                        choices=['none', 'drift', 'drift-ds', 'qshift', 'ds2'],
                        default='none',
                        help="核项 nuisance:drift/drift-ds(保留复现,"
                             "drift-ds 已知外推缺陷);qshift=均匀 1-DOF "
                             "ridge(≈Q 偏移方向,σ=18mm);ds2=下游支撑"
                             "严格归零版(σ=60mm,修复外推缺陷)")
    parser.add_argument('--kernel-windows', type=int, default=0,
                        help='G3a 多流量窗核:>1 时核方程按观测时段等分 NW 窗'
                             '(涨/峰/落),每窗窗均值残差+窗均流量解析核,行堆叠;'
                             '打破下游涂抹简并')
    parser.add_argument('--kernel-ds2-sigma', type=float, default=None,
                        help='ds2 nuisance 先验 σ[m](默认 0.060;收紧增强下游吸收)')
    parser.add_argument('--gn-conc-route', action='store_true',
                        help='P-D conc 运行时路由：最终估计集中度 ≥ '
                             '--gn-conc-thr 才执行 GN 末端步（估计场泛函，'
                             'truth-blind）')
    parser.add_argument('--gn-conc-thr', type=float, default=0.775)
    parser.add_argument('--gn-final-step', type=float, default=None,
                        help='另存 GN 后处理结果，训练文件不变')
    parser.add_argument('--mu', type=float, default=None,
                        help='位置泛化:覆盖异常中心(配 --data-path 预生成真值);'
                             'exp 名追加 _muXXXX,评估 bumps 中心同步覆盖')
    parser.add_argument('--amp', type=float, default=None,
                        help='敏感性:覆盖异常幅值 A(配 --data-path);'
                             'exp 名追加 _A0pXXX')
    parser.add_argument('--sigma', type=float, default=None,
                        help='敏感性:覆盖异常宽度 sigma_m(配 --data-path);'
                             'exp 名追加 _sgXXX')
    parser.add_argument('--n-sensors', type=int, default=None,
                        help='敏感性:观测密度覆盖(默认 9 站 uniform);'
                             'exp 名追加 _nsX')
    parser.add_argument('--noise-sigma-h', type=float, default=None,
                        help='敏感性:观测噪声 sigma_h 覆盖(m);'
                             'exp 名追加 _nhXXX')
    parser.add_argument('--noise-sigma-u', type=float, default=None,
                        help='敏感性:观测噪声 sigma_u 覆盖(m/s);'
                             'exp 名追加 _nuXXX')
    parser.add_argument('--gn-rule', action='store_true',
                        help='G2 组件 A:规则信任域 GN(K 步,ρ 接受+LM+幅度护栏,'
                             'truth-blind;design_netlevel_v2 §1)')
    parser.add_argument('--gn-k', type=int, default=3,
                        help='规则信任域 GN 的展开步数 K(默认 3)')
    parser.add_argument('--diag-newton', type=str, default=None,
                        help='闭式牛顿步诊断:以该 n_pred.npy 为 n_ref 重建核系统,'
                             'IRLS-Huber 有界 lsq 直接解×3 GN 外环,输出对比指标')
    parser.add_argument('--kernel-loss', choices=['huber', 'l2'],
                        default='huber',
                        help='G 轮:l2=纯二次核损失(数值核物理精确后避免 '
                             'Huber 压制大残差峰方程)')
    parser.add_argument('--kernel-numerical', action='store_true',
                        help='G3b 数值动态核:基函数扰动×真前向差分的逐窗'
                             'Jacobian(h+u),消除解析核准稳态形状误差')
    parser.add_argument('--kernel-num-spacing', type=float, default=100.0)
    parser.add_argument('--kernel-num-zone', type=float, nargs=2,
                        default=[2500.0, 6500.0])
    parser.add_argument('--kernel-num-grid', choices=['zone', 'uniform'],
                        default='zone',
                        help='U1 S1 扰动网格:zone=legacy 两段制(zone 以真值'
                             '位置为中心,位置先验);'
                             'uniform=站距域 [首站,末站] 均匀网格,域外无列'
                             '(去位置先验+501m 伪影上游自由列结构性消除)')
    parser.add_argument('--kernel-num-workers', type=int, default=10)
    parser.add_argument('--kernel-u', action='store_true',
                        help='K_u:核方程 u 通道(δu≈−(u/h)·δh,9 条独立'
                             '噪声方程缩小零空间;σ_u_eff 单独标定)')
    parser.add_argument('--kernel-sigma-u-eff', type=float, default=0.025,
                        help='u 通道残差标定 [m/s](含模型误差)')
    parser.add_argument('--lm', action='store_true',
                        help='L-M:局部逆 Manning 数据项(站点时间平均稳态'
                             '平衡直接给 n 局部目标,n 的第二条独立于状态网'
                             '的数据通路;见 lm_term.py)')
    parser.add_argument('--lm-sigma', type=float, default=0.01,
                        help='L-M 残差标定 [n 单位](sharp 局部过冲 ~4× 用 '
                             'Huber 抑制,不用噪声 std)')
    parser.add_argument('--joint-kernel', action='store_true',
                        help='D-kernel:Phase C joint 阶段保留核项/L-M 项'
                             '(joint 开始重线性化;proxy 含核项——此前 lp+ld '
                             'kernel-blind,K1ms 核解被 joint 侵蚀)')
    parser.add_argument('--w-vol', type=float, default=None,
                        help='override volume loss weight (W_VOL 消融: 0/1/10)')
    parser.add_argument('--w-bc', type=float, default=None,
                        help='override BC weight (仅 adaptive_weights=False 生效)')
    parser.add_argument('--epochs-b', type=int)
    parser.add_argument('--noise-seed', type=int)
    parser.add_argument('--fit', action='store_true', help='separate SI amplitude fit')
    parser.add_argument('--output-root', default=os.getenv('WRR_RUN_ROOT',
                        str(Path(__file__).resolve().parents[1]/'outs/wrr_v2')))
    args = parser.parse_args()
    if args.diag_newton and (args.fit or args.gn_final_step is not None):
        parser.error('Choose either the legacy diagnostic or WRR GN postprocessing.')
    if args.gn_rule:
        parser.error('Experimental multi-step GN is retired. Use wrr_gn.py for the WRR single-step protocol.')

    level_cfg = NOISE_LEVELS[args.level]
    suffix = f"v2_{args.level}_s{args.seed}"
    if args.noise_seed is not None:
        suffix += f'_nsd{args.noise_seed}'
    if args.scope == 'all':
        suffix += "_all"
    if args.no_ic:
        suffix += "_noic"
    elif args.ic_mode == 'stations':
        suffix += "_sic"
    elif args.ic_mode == 'stations_smooth':
        suffix += f"_sicw{args.ic_window}"
    elif args.ic_mode == 'background_oi':
        suffix += "_boi"
    if args.bc_mode == 'station_extrap':
        suffix += "_bcx"
    elif args.bc_mode == 'boundary_station':
        suffix += "_bcbst"
    elif args.bc_mode == 'none':
        suffix += "_bcn"
    if args.proxy_tv > 0:
        suffix += f"_ptv{args.proxy_tv:g}"
    if args.time_split < 1.0:
        suffix += f"_loo{args.time_split:g}"
    if args.rbf_ms:
        suffix += "_ms"
        if args.rbf_ms_scales:
            suffix += f"scl{len(args.rbf_ms_scales)}"
    if args.hat_net:                # G3 hat 基 token
        suffix += f"_hat{args.hat_spacing:g}"
    if args.bank_net:               # U1 基库 token
        suffix += f"_bank{args.bank_spacing:g}"
    if args.no_fourier:             # 消融 token
        suffix += "_nofe"
    if args.padded_raw:
        suffix += "_praw"
    if args.state_layers is not None:
        suffix += f"_sl{args.state_layers}"
    if args.state_width is not None:
        suffix += f"_swd{args.state_width}"
    if args.param_net == 'MLP':
        suffix += "_pmlp"
    if args.joint_training:
        suffix += "_jt"
    if args.group_scales_w:
        suffix += "_gsw" + "-".join(f"{g:g}" for g in args.group_scales_w)
    if args.q_storage_corr:
        suffix += "_qsc"
    if args.w_tv is not None:
        suffix += f"_tv{args.w_tv:g}"
    if args.w_sparse_w is not None:
        suffix += f"_sw{args.w_sparse_w:g}"
    if args.epochs_a is not None:
        suffix += f"_ea{args.epochs_a}"
    if args.cycles is not None:
        suffix += f"_c{args.cycles}"
    if args.w_ic is not None:
        suffix += f"_wic{args.w_ic:g}"
    if args.w_grad is not None:
        suffix += f"_wg{args.w_grad:g}"
    if args.joint_epochs is not None:
        suffix += f"_j{args.joint_epochs}"
    if args.rbf_sigma_m is not None:
        suffix += f"_sw{args.rbf_sigma_m:g}"
        if args.freeze_sigma:
            suffix += "f"
    if args.no_grad_time:
        suffix += "_nogt"
    if args.kernel:
        suffix += f"_kern{args.kernel_weight:g}s{int(args.kernel_sigma_eff*1000):d}"
        if args.kernel_nuisance != 'none':
            suffix += f"nu{args.kernel_nuisance}"
        if args.kernel_u:
            suffix += f"_ku{int(args.kernel_sigma_u_eff*1000):d}"
        if args.kernel_windows:
            suffix += f"_win{args.kernel_windows}"
        if args.kernel_numerical:
            suffix += f"_nk{int(args.kernel_num_spacing)}"
            if args.kernel_num_grid == 'uniform':   # U1 S1 token
                suffix += "_ugrd"
            if args.kernel_loss == 'l2':
                suffix += "_l2"
    if args.lm:
        suffix += f"_lm{int(args.lm_sigma*1000):d}"
    if args.joint_kernel:
        suffix += "_jk"
    if args.diag_newton:
        suffix += "_diag"
    if args.kernel_ds2_sigma:
        suffix += f"_ds{int(args.kernel_ds2_sigma*1000)}"
    if args.mu is not None:
        suffix += f"_mu{args.mu:.2f}".replace('.', 'p')
    if args.amp is not None:            # A/sigma/密度/噪声 token
        suffix += f"_A{args.amp:.3f}".replace('.', 'p')
    if args.sigma is not None:
        suffix += f"_sg{args.sigma:g}"
    if args.n_sensors is not None:
        suffix += f"_ns{args.n_sensors}"
    if args.noise_sigma_h is not None:
        suffix += f"_nh{args.noise_sigma_h*1000:g}"
    if args.noise_sigma_u is not None:
        suffix += f"_nu{args.noise_sigma_u*1000:g}"
    if args.w_group is not None and args.w_group != 0.002:
        suffix += f"_wg{args.w_group:g}"
    if args.w_vol is not None:
        suffix += f"_kv{args.w_vol:g}"
    if args.w_bc is not None:
        suffix += f"_kbx{args.w_bc:g}"
    if args.sealed:
        suffix += "_sealed"
    tag = suffix

    models = [m.strip() for m in args.models.split(',') if m.strip()]
    if args.cases:
        wanted = {tuple(c.strip().split(':')) for c in args.cases.split(',')}
        combos = [(a, s, b) for (s, b) in SHAPES for a in TYPES if (a, s) in wanted]
    else:
        combos = [(a, s, b) for (s, b) in SHAPES for a in TYPES]

    plan = [(m, a, s, b) for m in models for (a, s, b) in combos]
    if args.mu is not None:  # 位置覆盖(bumps=(A, mu, sigma))
        plan = [(m, a, s, (b[0], args.mu, b[2])) for (m, a, s, b) in plan]
    if args.amp is not None or args.sigma is not None:  # A/sigma 覆盖
        plan = [(m, a, s, (args.amp if args.amp is not None else b[0],
                           b[1],
                           args.sigma if args.sigma is not None else b[2]))
                for (m, a, s, b) in plan]
    print(f"=== noise sweep {args.level}: sigma_h={level_cfg['sigma_h']} m, "
          f"sigma_u={level_cfg['sigma_u']} m/s, seed={args.seed}, "
          f"{len(plan)} planned runs ===")

    if not plan or (args.data_path and len(combos) != 1):
        parser.error('Select a valid case. A shared --data-path requires exactly one case.')
    for model_tag, atype, shape_name, bumps in plan:
        run_one(model_tag, MODEL_EXPS[model_tag], shape_name,
                bumps, atype, level_cfg, args, tag)


if __name__ == '__main__':
    main()
