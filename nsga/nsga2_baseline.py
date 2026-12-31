"""NSGA-II 糙率反演基线（第四基线：进化优化 + PyClaw 前向，与 4D-Var / ES-MDA / FR-PINN 同台）。

接口与 experiments.run_4dvar_inversion 相同：config-dict 进 → 500 点糙率数组出，
诊断写 cfg['_nsga2_diag']。全程 truth-blind：迭代与选点不接触真值糙率。

算法设置：
- 决策变量：x = linspace(0, X_MAX, nsga2_n_ctrl=201) 糙率节点（50 m 间距），
  界 [MANNING_BASE, 0.25]；站台跨度外（x < min(sensors) 或 x > max(sensors)）
  钉 MANNING_BASE（ES-MDA 先验钉扎同口径）。
- 双目标：f1 = RMSE(h_sim, h_obs) / sigma_h，f2 = RMSE(u_sim, u_obs) / sigma_u；
  sigma 取 da_sigma_h/da_sigma_u（默认 0.003/0.01，与 DA 生产 R 假设一致），
  L0/L1 两情景目标定义零差异。
- 观测：experiments._load_da_dynamic_observations（精确站坐标 + da_time_points
  全快照）+ obs_noise.corrupt_da_observations 共享噪声实现（与 DA/PINN 同
  realization，可配对比较）。
- 算法：pymoo==0.6.2 NSGA-II 实数编码（SBX eta=15 prob=0.9；PM eta=20
  prob=1.0 prob_var=1/n_var；eliminate_duplicates=True），ask/tell 外部评估
  + mp.Pool 并行（fork/Linux、spawn/macOS；worker 不 import torch）。
- 初始化：'prior' = n_b + |平滑高斯|（std 0.03、σ=8 控制点≈400 m，clip）；
  'uniform' = 界内均匀采样（无先验消融臂）。
- 选点：truth-blind 膝点（min-max 归一化 floor=1e-6，两端点连线最大垂距，
  并列取归一化 f1+f2 较小者，front<3 退化为 f1+f2 最小）；另报 min-cost 点
  （f1^2 + f2^2 最小，与 DA 标量代价同序）作诊断。
- 前向：镜像 experiments._run_pyclaw_dynamic_observations（逐位一致的插值链），
  但 write_output=False（pyclaw_solver 禁写输出：保留内存帧，省 I/O）。
"""
import logging
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
from contextlib import redirect_stdout, redirect_stderr

import numpy as np
from scipy.ndimage import gaussian_filter1d

import config as proj_config
import pyclaw_solver

KNEE_RANGE_FLOOR = 1e-6   # 膝点归一化的量程下限（防除零放大数值噪声）
FAIL_F = 1.0e6            # 前向失败/非有限的惩罚目标值
PRIOR_STD = 0.03          # prior 初始化高斯 std（冻结）
PRIOR_SIGMA_M = 400.0     # prior 平滑相关长（米制，不随控制网格变化——审计 B2.5：
                          # 点数尺度会随网格缩放，污染分辨率敏感性实验）
# 遗传算子超参（冻结值）。run_nsga2_inversion 的 cfg 可经 nsga2_prior_std /
# nsga2_prior_sigma_m / nsga2_sbx_eta / nsga2_pm_eta / nsga2_prob_var_k 覆盖——
# 仅参数敏感性臂（驱动 --dev）使用；未给出时走以下默认 → 冻结协议路径逐位不变。
SBX_ETA = 15.0            # SBX 分布指数
SBX_PROB = 0.9            # SBX 交叉概率
PM_ETA = 20.0             # PM 分布指数
PM_PROB = 1.0             # PM 个体变异概率
PROB_VAR_K = 1.0          # 每个体平均变异变量数 k（prob_var = k / n_free）
# 目标缩放 σ 冻结（prereg：L0/L1 目标定义零差异；不读 cfg 的 da_sigma_* ——
# 显式 0 会被静默改写的歧义 > 灵活性）。与 DA 生产 R 假设（0.003/0.01）同值。
SIGMA_H_FIX = 0.003
SIGMA_U_FIX = 0.01


# ---------------------------------------------------------------------------
# Worker 状态（模块级全局：每 worker 进程一份；串行模式即本进程）
# ---------------------------------------------------------------------------

_W = None


def _set_worker_state(payload):
    """安装 worker 上下文（小数组 payload；入流 callable 在此重建）。"""
    global _W
    from q_estimator import make_solver_qin_func
    # 压掉 pyclaw 逐帧 INFO 日志（logging handler 持原始流引用，devnull 重定向
    # 拦不住；万次级评估下日志量不可接受）。只影响本进程。
    logging.getLogger('pyclaw').setLevel(logging.WARNING)
    p = dict(payload)
    p['q_func'] = (make_solver_qin_func(p['q_times'], p['q_est'])
                   if p['q_times'] is not None else None)
    _W = p


def _worker_init(payload):
    _set_worker_state(payload)


def _free_to_full(x_free, x_ctrl, free_mask, n_base):
    """自由维向量 → 全长糙率剖面（站外钉 n_b）。纯函数，主/worker 通用。"""
    n_full = np.full(len(x_ctrl), float(n_base))
    n_full[free_mask] = x_free
    return n_full


def _free_to_full_w(x_free):
    """worker 内便捷封装（读 _W 上下文）。"""
    return _free_to_full(x_free, _W['x_ctrl'], _W['free_mask'], _W['n_base'])


def _forward_hu(n_full):
    """一次降配 PyClaw twin（禁写输出）→ 站点×时刻 h/u。

    插值链镜像 experiments._run_pyclaw_dynamic_observations（experiments.py:305-320），
    保证与前向观测算子逐位一致；仅 write_output=False 与其不同。
    """
    output_dir = tempfile.mkdtemp(prefix='nsga2_')
    try:
        def manning_profile(x_values):
            return np.interp(x_values, _W['x_ctrl'], n_full)

        with open(os.devnull, 'w') as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
            solution = pyclaw_solver.run_simulation(
                manning_profile=manning_profile,
                q_in_func=_W['q_func'],
                ic_noise=0.0,
                ic_field=None,
                output_dir=output_dir,
                solution_path=None,
                ic_path=None,
                main_num_output_times=int(_W['fwd_output_times']),
                num_cells=_W['nx'],
                write_output=False,
            )

        sensor_locs = _W['sensor_locs']
        h_sensor = np.asarray([
            np.interp(sensor_locs, solution['x'], frame)
            for frame in solution['h']
        ])
        u_sensor = np.asarray([
            np.interp(sensor_locs, solution['x'], frame)
            for frame in solution['u']
        ])
        da_times = _W['da_times']
        h_dynamic = np.asarray([
            np.interp(da_times, solution['t'], h_sensor[:, i])
            for i in range(len(sensor_locs))
        ]).T
        u_dynamic = np.asarray([
            np.interp(da_times, solution['t'], u_sensor[:, i])
            for i in range(len(sensor_locs))
        ]).T
        return h_dynamic, u_dynamic
    finally:
        shutil.rmtree(output_dir, ignore_errors=True)


def _eval_free(x_free):
    """单个自由向量 → (f1, f2, fwd_s, ok, err)。异常/非有限 → 惩罚值 + ok=False。"""
    t0 = time.time()
    try:
        h_sim, u_sim = _forward_hu(_free_to_full_w(x_free))
        f1 = float(np.sqrt(np.mean((h_sim - _W['h_obs']) ** 2)) / _W['sigma_h'])
        f2 = float(np.sqrt(np.mean((u_sim - _W['u_obs']) ** 2)) / _W['sigma_u'])
        if not (np.isfinite(f1) and np.isfinite(f2)):
            return FAIL_F, FAIL_F, time.time() - t0, False, 'non-finite F'
        return f1, f2, time.time() - t0, True, ''
    except Exception as exc:  # noqa: BLE001 —— 诊断字符串带回主进程记录
        return FAIL_F, FAIL_F, time.time() - t0, False, repr(exc)[:200]


# ---------------------------------------------------------------------------
# 选点（truth-blind）
# ---------------------------------------------------------------------------

def _pareto2d_mask(F):
    """二维非支配掩码（minimisation；O(n²)，n=pop 规模下足够；遥测快照用）。"""
    F = np.asarray(F, dtype=float)
    mask = np.ones(len(F), dtype=bool)
    for i in range(len(F)):
        if not mask[i]:
            continue
        dominated_by_i = ((F[i] <= F).all(axis=1)) & ((F[i] < F).any(axis=1))
        mask[dominated_by_i] = False
    return mask


def _write_ckpt(path, gen_abs, X, F, snapshots, state, meta):
    """原子写检查点（tmp + os.replace）：种群 X/F + 快照轨迹 + 计数 + 元数据。

    供 (a) driver 侧 LiveReporter 线程汇报 NSE/绘图；(b) --resume 断点续跑
    （以保存种群为初始代重启——RNG 流与连续运行不同，prereg 披露）。
    """
    tmp = path + '.tmp.npz'
    np.savez(
        tmp,
        gen=gen_abs,
        X_free=np.asarray(X, dtype=float),
        F=np.asarray(F, dtype=float),
        snap_gens=np.array([s['gen'] + meta['start_gen'] for s in snapshots],
                           dtype=int),
        snap_knee_n=np.array([s['knee_n'] for s in snapshots]),
        snap_mincost_n=np.array([s['mincost_n'] for s in snapshots]),
        snap_knee_f=np.array([s['knee_f'] for s in snapshots]),
        snap_mincost_f=np.array([s['mincost_f'] for s in snapshots]),
        n_requested=state['requested'], n_fwd=state['fwd'],
        cache_hits=state['hits'], failures=state['failed'],
        **{k: v for k, v in meta.items()})
    os.replace(tmp, path)


def make_fixed_sampling(X_init):
    """断点续跑：以保存的种群作为第 1 代（pymoo Sampling）。"""
    from pymoo.core.sampling import Sampling

    X_init = np.array(X_init, dtype=float)

    class _FixedSampling(Sampling):
        def _do(self, problem, n_samples, **kwargs):
            if n_samples != len(X_init):
                raise ValueError(
                    f'续跑种群 {len(X_init)} != pop_size {n_samples}')
            return X_init.copy()

    return _FixedSampling()


def _knee_index(F):
    """Pareto 前沿膝点索引（规则见模块 docstring；输入 (n,2) 目标阵）。"""
    F = np.asarray(F, dtype=float)
    n = len(F)
    if n == 1:
        return 0
    lo = F.min(axis=0)
    raw = F.max(axis=0) - lo
    # 任一目标量程塌缩（< floor）→ 极端点退化，直接取归一化 f1+f2 最小
    if n < 3 or raw[0] < KNEE_RANGE_FLOOR or raw[1] < KNEE_RANGE_FLOOR:
        rng = np.maximum(raw, KNEE_RANGE_FLOOR)
        Fn = (F - lo) / rng
        return int(np.argmin(Fn.sum(axis=1)))
    rng = raw
    Fn = (F - lo) / rng
    i1 = int(np.argmin(Fn[:, 0]))
    i2 = int(np.argmin(Fn[:, 1]))
    if i1 == i2:
        return int(np.argmin(Fn.sum(axis=1)))
    a, b = Fn[i1], Fn[i2]
    d = b - a
    l2 = float(d @ d)
    if l2 < KNEE_RANGE_FLOOR ** 2:
        return int(np.argmin(Fn.sum(axis=1)))
    rel = Fn - a
    # 到两端点连线的垂距（二维叉积；点积是沿线投影，不是距离）
    dist = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]) / np.sqrt(l2)
    max_d = float(dist.max())
    if max_d <= 1e-12:  # 前沿共线（无膝点）→ 退化规则
        return int(np.argmin(Fn.sum(axis=1)))
    cand = np.flatnonzero(dist >= max_d - 1e-12)
    return int(cand[np.argmin(Fn[cand].sum(axis=1))])


# ---------------------------------------------------------------------------
# 入流（统一信息协议：与 experiments._get_da_qin_func 同一实现，返回数组供
# worker 内 make_solver_qin_func 重建；一致性由单测 test_qin_parity 保障）
# ---------------------------------------------------------------------------

def _build_qin_arrays(data, sensor_locs, cfg):
    if not cfg.get('use_q_est', False):
        return None, None
    from obs_noise import draw_station_noise
    from q_estimator import estimate_q_in

    n_sensors = len(sensor_locs)
    x_grid = np.asarray(data['x'], dtype=float)
    idx = [np.argmin(np.abs(x_grid - loc)) for loc in sensor_locs]
    h_series = np.asarray(data['h'], dtype=float)[:, idx]
    u_series = np.asarray(data['u'], dtype=float)[:, idx]
    sigma_h = float(cfg.get('noise_sigma_h', 0.0) or 0.0)
    sigma_u = float(cfg.get('noise_sigma_u', 0.0) or 0.0)
    seed = int(cfg.get('noise_seed', cfg.get('seed', 42)))
    noise_h, noise_u = draw_station_noise(
        n_sensors, h_series.shape[0], seed, sigma_h, sigma_u,
        protocol=cfg.get("noise_protocol", "station-v2")
    )
    if noise_h is not None:
        h_series = h_series + noise_h.T
    if noise_u is not None:
        u_series = u_series + noise_u.T
    times = np.asarray(data['t'], dtype=float)
    q_est = estimate_q_in(
        h_series.T, u_series.T, n_sensors, B=proj_config.WIDTH,
        station_x_m=np.asarray(sensor_locs, dtype=float),
        dt_s=float(np.median(np.diff(times))) if len(times) > 1 else 10.0,
        storage_correct=bool(cfg.get('q_storage_corr', False)),
        smooth_sigma_s=float(cfg.get('q_smooth_sigma_s', 210.0)),
    )
    return times, q_est


# ---------------------------------------------------------------------------
# 初始化采样
# ---------------------------------------------------------------------------

def _prior_sample_matrix(n_samples, n_free, xl, xu, n_base, seed, n_ctrl,
                         prior_std=PRIOR_STD, prior_sigma_m=PRIOR_SIGMA_M):
    dx = proj_config.X_MAX / max(n_ctrl - 1, 1)
    sigma_pt = prior_sigma_m / dx
    rng = np.random.default_rng(seed)
    X = np.empty((n_samples, n_free))
    for k in range(n_samples):
        v = gaussian_filter1d(rng.normal(0.0, prior_std, n_free), sigma_pt)
        X[k] = np.clip(n_base + np.abs(v), xl, xu)
    return X


def make_prior_sampling(n_free, xl, xu, n_base, seed, n_ctrl,
                        prior_std=PRIOR_STD, prior_sigma_m=PRIOR_SIGMA_M):
    """pymoo Sampling：n_b + |平滑高斯| 先验初始化（主进程执行，无需 pickle）。
    平滑尺度米制恒定（prior_sigma_m），与控制网格分辨率解耦。"""
    from pymoo.core.sampling import Sampling

    class _PriorSampling(Sampling):
        def _do(self, problem, n_samples, **kwargs):
            return _prior_sample_matrix(
                n_samples, n_free, xl, xu, n_base, seed, n_ctrl,
                prior_std, prior_sigma_m)

    return _PriorSampling()


# ---------------------------------------------------------------------------
# 观测构建（与 DA 完全同一实现路径 → 共享噪声 realization，可配对比较）
# ---------------------------------------------------------------------------

def _build_observations(data, sensor_locs, cfg):
    """加载站点 h/u 观测并按 cfg 注噪，返回 (da_times, (h_obs, u_obs), sel_idx)。"""
    import experiments
    from obs_noise import corrupt_da_observations

    obs_mode = cfg.get('obs_mode', 'h+u')
    if obs_mode != 'h+u':
        raise ValueError(
            f"nsga2 基线冻结协议为 obs_mode='h+u'（收到 {obs_mode!r}；"
            f"双目标 f1/f2 分别对应 h/u 通道）")
    da_times, h_obs, u_obs, _, sel_idx = experiments._load_da_dynamic_observations(
        data, sensor_locs, cfg)
    y_obs = experiments._pack_da_observations(h_obs, u_obs, obs_mode)
    y_obs = corrupt_da_observations(
        y_obs, h_obs.size, obs_mode, cfg, time_idx=sel_idx,
        n_sensors=len(sensor_locs),
        n_time_full=len(np.asarray(data['t'])))
    h_obs_n = y_obs[:h_obs.size].reshape(h_obs.shape)
    u_obs_n = y_obs[h_obs.size:].reshape(u_obs.shape)
    return da_times, (h_obs_n, u_obs_n), sel_idx


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def run_nsga2_inversion(cfg):
    """NSGA-II 基线：config-dict 进 → 500 点糙率估计数组出（truth-blind）。"""
    t_start = time.time()
    # experiments 引入 torch/trainer（import 期 monkeypatch）——仅主进程加载一次，
    # worker 进程不沾（fork COW 之外 spawn 也不重导 torch）。
    import experiments

    data = np.load(cfg['data_path'], allow_pickle=True).item()
    sensor_locs = np.asarray(experiments.get_sensor_locations(
        cfg.get('n_sensors', 9), cfg.get('layout', 'uniform'),
        proj_config.X_MAX), dtype=float)
    da_times, (h_obs_n, u_obs_n), _sel_idx = _build_observations(
        data, sensor_locs, cfg)
    q_times, q_est = _build_qin_arrays(data, sensor_locs, cfg)

    n_ctrl = int(cfg.get('nsga2_n_ctrl', 201))
    x_ctrl = np.linspace(0.0, proj_config.X_MAX, n_ctrl)
    free_mask = ((x_ctrl >= sensor_locs.min() - 1e-9)
                 & (x_ctrl <= sensor_locs.max() + 1e-9))
    n_free = int(free_mask.sum())
    xl = float(proj_config.MANNING_BASE)
    xu = 0.25

    pop = int(cfg.get('nsga2_pop', 100))
    n_gen = int(cfg.get('nsga2_gen', 100))
    seed = int(cfg.get('nsga2_seed', cfg.get('seed', 42)))
    workers = int(cfg.get('nsga2_workers', 8))
    init_mode = cfg.get('nsga2_init', 'prior')
    verbose = bool(cfg.get('nsga2_verbose', True))
    # 超参（未给出 → 模块冻结默认；驱动仅在 CLI 显式偏离时写入这些键，避免
    # None 被 float() 吞）。全部回写 diag / ckpt / manifest。
    prior_std = float(cfg.get('nsga2_prior_std', PRIOR_STD))
    prior_sigma_m = float(cfg.get('nsga2_prior_sigma_m', PRIOR_SIGMA_M))
    sbx_eta = float(cfg.get('nsga2_sbx_eta', SBX_ETA))
    pm_eta = float(cfg.get('nsga2_pm_eta', PM_ETA))
    prob_var_k = float(cfg.get('nsga2_prob_var_k', PROB_VAR_K))
    for name, val in (('nsga2_prior_std', prior_std),
                      ('nsga2_prior_sigma_m', prior_sigma_m),
                      ('nsga2_prob_var_k', prob_var_k)):
        if not val > 0.0:
            raise ValueError(f'{name} 必须 > 0（收到 {val}）')
    # 遥测开关（默认关，冻结协议零影响）：每 N 代快照当前种群非支配前沿的
    # 膝点/min-cost n(x)——供收敛过程可视化；不参与任何选择/演化逻辑。
    snap_every = int(cfg.get('nsga2_snapshot_every', 0) or 0)
    ckpt_every = int(cfg.get('nsga2_ckpt_every', 0) or 0)
    ckpt_dir = cfg.get('nsga2_ckpt_dir')
    ckpt_tag = cfg.get('nsga2_tag', 'run')
    snapshots = []
    # 断点续跑：nsga2_init_pop_X=(pop,n_free) 保存种群 + nsga2_resume_gen 起点
    start_gen = 0
    init_pop = cfg.get('nsga2_init_pop_X')
    if init_pop is not None:
        init_pop = np.asarray(init_pop, dtype=float)
        if init_pop.shape != (pop, n_free):
            raise ValueError(f'续跑种群形状 {init_pop.shape} != '
                             f'(pop={pop}, n_free={n_free})')
        start_gen = int(cfg.get('nsga2_resume_gen', 0))

    payload = dict(
        x_ctrl=x_ctrl, free_mask=free_mask,
        h_obs=h_obs_n, u_obs=u_obs_n,
        sigma_h=SIGMA_H_FIX, sigma_u=SIGMA_U_FIX,
        nx=int(cfg.get('da_nx', 2000)),
        fwd_output_times=int(cfg.get('da_forward_output_times', 1080)),
        da_times=np.asarray(da_times, dtype=float),
        sensor_locs=sensor_locs, q_times=q_times, q_est=q_est,
        n_base=float(proj_config.MANNING_BASE),
    )
    # 176MB 真值 dict 用毕即释：建 Pool 前删除（fork 免拷贝、spawn 免搬运）
    del data

    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.termination import get_termination

    state = {'requested': 0, 'hits': 0, 'fwd': 0, 'failed': 0, 'fwd_times': [],
             'first_error': ''}
    cache = {}

    def _eval_batch(X):
        X = np.asarray(X, dtype=float)
        F = np.empty((len(X), 2))
        todo = []
        for i, x in enumerate(X):
            state['requested'] += 1
            key = np.ascontiguousarray(x).tobytes()
            hit = cache.get(key)
            if hit is not None:
                state['hits'] += 1
                F[i] = hit
            else:
                todo.append((i, key, x))
        if todo:
            xs = [t[2] for t in todo]
            if pool is not None:
                outs = pool.map(_eval_free, xs, chunksize=1)
            else:
                outs = [_eval_free(x) for x in xs]
            for (i, key, _x), (f1, f2, dt, ok, err) in zip(todo, outs):
                F[i] = (f1, f2)
                cache[key] = (f1, f2)
                state['fwd'] += 1
                state['fwd_times'].append(dt)
                if not ok:
                    state['failed'] += 1
                    if not state['first_error']:
                        state['first_error'] = err
        return F

    class _ExternalProblem(Problem):
        def __init__(self):
            super().__init__(n_var=n_free, n_obj=2, xl=xl, xu=xu)

        def _evaluate(self, X, out, *args, **kwargs):
            out['F'] = _eval_batch(X)

    if init_mode == 'prior':
        sampling = make_prior_sampling(n_free, xl, xu, float(proj_config.MANNING_BASE),
                                       seed, n_ctrl, prior_std, prior_sigma_m)
    elif init_mode == 'uniform':
        sampling = FloatRandomSampling()
    else:
        raise ValueError(f"nsga2_init 取 'prior'/'uniform'（收到 {init_mode!r}）")
    if init_pop is not None:  # 续跑种群优先于初始化臂
        sampling = make_fixed_sampling(init_pop)

    pool = None
    if workers > 1:
        ctx = mp.get_context('spawn' if sys.platform == 'darwin' else 'fork')
        pool = ctx.Pool(processes=workers, initializer=_worker_init,
                        initargs=(payload,), maxtasksperchild=200)
    else:
        _set_worker_state(payload)

    try:
        algorithm = NSGA2(
            pop_size=pop, sampling=sampling,
            crossover=SBX(eta=sbx_eta, prob=SBX_PROB),
            mutation=PM(eta=pm_eta, prob=PM_PROB,
                        prob_var=prob_var_k / n_free),
            eliminate_duplicates=True)
        algorithm.setup(_ExternalProblem(),
                        termination=get_termination('n_gen', n_gen),
                        seed=seed, verbose=False)
        every = max(1, n_gen // 10)
        gen = 0
        while algorithm.has_next():
            pop_p = algorithm.ask()
            X_cur = pop_p.get('X')
            F = _eval_batch(X_cur)
            pop_p.set('F', F)
            algorithm.tell(infills=pop_p)
            gen += 1
            if snap_every and (gen == 1 or gen % snap_every == 0
                               or gen == n_gen):
                nd = _pareto2d_mask(F)
                ki = _knee_index(F[nd])
                mi = int(np.argmin(F[nd][:, 0] ** 2 + F[nd][:, 1] ** 2))
                idx_nd = np.flatnonzero(nd)
                snapshots.append(dict(
                    gen=gen,
                    knee_n=_free_to_full(X_cur[idx_nd[ki]], x_ctrl, free_mask,
                                         payload['n_base']),
                    mincost_n=_free_to_full(X_cur[idx_nd[mi]], x_ctrl,
                                            free_mask, payload['n_base']),
                    knee_f=F[idx_nd[ki]].tolist(),
                    mincost_f=F[idx_nd[mi]].tolist()))
            if ckpt_every and ckpt_dir and (gen % ckpt_every == 0
                                            or gen == n_gen):
                _write_ckpt(
                    os.path.join(ckpt_dir, f'ckpt_{ckpt_tag}.npz'),
                    gen + start_gen, X_cur, F, snapshots, state,
                    dict(pop=pop, gen_total=n_gen + start_gen, n_ctrl=n_ctrl,
                         n_free=n_free, start_gen=start_gen, seed=seed,
                         init=init_mode,
                         # 续跑守卫用：防用不同超参接续旧检查点
                         prior_std=prior_std, prior_sigma_m=prior_sigma_m,
                         sbx_eta=sbx_eta, pm_eta=pm_eta, prob_var_k=prob_var_k))
            if verbose and (gen % every == 0 or gen == 1):
                best = F.min(axis=0)
                print(f"[NSGA2] gen {gen}/{n_gen} fwd={state['fwd']} "
                      f"hits={state['hits']} fail={state['failed']} "
                      f"best=({best[0]:.4f},{best[1]:.4f}) "
                      f"t={time.time() - t_start:.0f}s", flush=True)
        result = algorithm.result()

        Xf = np.asarray(result.opt.get('X'), dtype=float)
        Ff = np.asarray(result.opt.get('F'), dtype=float)
        front_full = np.asarray([
            _free_to_full(x, x_ctrl, free_mask, payload['n_base']) for x in Xf])
        knee_idx = _knee_index(Ff)
        mincost_idx = int(np.argmin(Ff[:, 0] ** 2 + Ff[:, 1] ** 2))
        n_knee = front_full[knee_idx]
        x_out = np.linspace(0.0, proj_config.X_MAX, 500)
        n_pred = np.interp(x_out, x_ctrl, n_knee)

        ft = np.asarray(state['fwd_times'])
        cfg['_nsga2_diag'] = dict(
            n_requested=state['requested'], n_fwd=state['fwd'],
            cache_hits=state['hits'], failures=state['failed'],
            first_error=state['first_error'],
            fwd_time_med=float(np.median(ft)) if ft.size else float('nan'),
            fwd_time_max=float(ft.max()) if ft.size else float('nan'),
            pop=pop, gen=gen, seed=seed, init=init_mode, workers=workers,
            n_free=n_free, n_ctrl=n_ctrl, start_gen=start_gen,
            sigma_h=SIGMA_H_FIX, sigma_u=SIGMA_U_FIX,
            prior_std=prior_std, prior_sigma_m=prior_sigma_m,
            sbx_eta=sbx_eta, pm_eta=pm_eta, prob_var_k=prob_var_k,
            front_size=len(Ff), knee_idx=knee_idx, mincost_idx=mincost_idx,
            knee_f1=float(Ff[knee_idx, 0]), knee_f2=float(Ff[knee_idx, 1]),
            mincost_f1=float(Ff[mincost_idx, 0]),
            mincost_f2=float(Ff[mincost_idx, 1]),
            front_X=front_full, front_F=Ff, x_ctrl=x_ctrl,
            snapshots=snapshots,
            runtime_s=time.time() - t_start,
        )
        return n_pred
    finally:
        if pool is not None:
            pool.close()
            pool.join()
