import numpy as np
import os
import shutil
import tempfile
from contextlib import redirect_stdout, redirect_stderr
import torch
from scipy.optimize import differential_evolution, minimize
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

import config as proj_config
import pyclaw_solver
import trainer as trainer_mod
from trainer import Trainer
from dataset import get_internal_sensors
from obs_noise import corrupt_da_observations

# --- Helper to get sensor locations ---
def get_sensor_locations(n_sensors, layout, domain_len=10000.0):
    if isinstance(layout, (list, np.ndarray, torch.Tensor)):
        return np.array(layout, dtype=np.float32)
    elif layout == 'random':
        # Reproducible random placement
        return np.sort(np.random.uniform(0.0, domain_len, n_sensors))
    elif layout == 'root_decay':
        k_vals = np.arange(1, n_sensors + 1)
        return domain_len * (1.0 - np.sqrt(1.0 - k_vals / (n_sensors + 1)))
    else: # uniform
        full_linspace = np.linspace(0, domain_len, n_sensors + 2)
        return full_linspace[1:-1]

# --- Patched get_inverse_loss for Trainer to support variable configurations ---
original_get_inverse_loss = trainer_mod.get_inverse_loss

def patched_get_inverse_loss(model, x_obs, t_obs, h_obs, u_obs, *args, **kwargs):
    obs_mode = getattr(model, 'obs_mode', 'h+u')

    # Call original loss to get other loss terms (pde, ic, bc, etc.)
    ld, lic, lbc, lp, lanc, lgrad, lvol, ltv, ltv_state = original_get_inverse_loss(
        model, x_obs, t_obs, h_obs, u_obs, *args, **kwargs
    )

    # Override data loss (ld) based on obs_mode
    if x_obs.numel() > 0:
        h_pred, u_pred, _ = model.forward_state(x_obs, t_obs)
        _sh = getattr(model, 'noise_sigma_h', 0.0) or 0.0
        _su = getattr(model, 'noise_sigma_u', 0.0) or 0.0
        _wh = getattr(model, 'whiten_data', False) and _sh > 0 and _su > 0
        if obs_mode == 'h-only':
            ld = (torch.mean((h_pred - h_obs)**2) / (_sh ** 2)) if _wh else torch.mean((h_pred - h_obs)**2)
        elif obs_mode == 'u-only':
            ld = (torch.mean((u_pred - u_obs)**2) / (_su ** 2)) if _wh else torch.mean((u_pred - u_obs)**2)
        elif obs_mode in ('h+u', 'h+noise_u'):
            lh = torch.mean((h_pred - h_obs)**2)
            lu = torch.mean((u_pred - u_obs)**2)
            if _wh:
                lh, lu = lh / (_sh ** 2), lu / (_su ** 2)
            ld = lh + lu

    return ld, lic, lbc, lp, lanc, lgrad, lvol, ltv, ltv_state

# Apply the patch to the trainer module
trainer_mod.get_inverse_loss = patched_get_inverse_loss


def run_pinn_inversion(config):
    """
    Interface to trigger curriculum PINN training and return estimated roughness array n_est.
    """
    seed = config.get('seed', 42)
    import dataset
    dataset.set_seed(seed)

    # Instantiate trainer
    trainer = Trainer(config)

    # Set observation mode
    obs_mode = config.get('obs_mode', 'h+u')
    trainer.model.obs_mode = obs_mode

    # Inject noise if needed for h+noise_u (since Trainer's built-in noise affects both h and u)
    if obs_mode == 'h+noise_u':
        # Remove any noise already applied by Trainer (restore clean u_obs first)
        _, _, _, clean_u = get_internal_sensors(
            trainer.n_sensors,
            layout=config.get('layout', 'uniform'),
            time_subsample=config.get('time_subsample', None),
            source_file=config.get('data_path', 'pyclaw_solution.npy'),
        )
        clean_u = clean_u.to(trainer.device)
        u_std = clean_u.std()
        noise = torch.randn_like(clean_u).to(trainer.device) * 0.05 * u_std
        trainer.u_obs = clean_u + noise
        print(f"   [PINN] Added 5% noise to u observations: std={u_std.item():.4f}, noise_std={noise.std().item():.4f}")

    # Run training
    trainer.train()

    # Evaluate estimated roughness on a 500-point grid
    x_np = np.linspace(0, 10000, 500)
    x_norm = torch.tensor(
        x_np / proj_config.X_MAX, dtype=torch.float32
    ).unsqueeze(1).to(trainer.device)

    trainer.model.eval()
    with torch.no_grad():
        n_est = trainer.model.forward_param(x_norm).cpu().numpy().flatten()

    return n_est


# --- Steady state forward solver for 4D-Var and ES-MDA ---
def solve_steady_state_local(n_array, Q, h_downstream, B, S0, g, NX, dx):
    h = np.zeros(NX)
    h[-1] = h_downstream
    for i in range(NX - 2, -1, -1):
        hi = h[i + 1]
        ni = 0.5 * (n_array[i] + n_array[i + 1])
        # Picard iteration
        for _ in range(20):
            A = B * hi
            if A < 1e-6:
                hi = 0.01
                continue
            Fr2 = Q**2 / (g * A**2 * hi)
            Sf = (ni * Q)**2 / (A**2 * (A / (B + 2 * hi))**(4.0/3.0))
            dhdx = (S0 - Sf) / (1.0 - Fr2 + 1e-10)
            hn = h[i + 1] - dhdx * dx
            hn = max(hn, 0.001)
            if abs(hn - hi) < 1e-8:
                break
            hi = 0.7 * hn + 0.3 * hi
        h[i] = hi
    return h


def gaspari_cohn(d, c):
    r = np.abs(d) / c
    gc = np.zeros_like(r)
    m1 = r < 1.0
    gc[m1] = 1.0 - 5./3.*r[m1]**2 + 5./8.*r[m1]**3 + 0.5*r[m1]**4 - 0.25*r[m1]**5
    m2 = (r >= 1.0) & (r < 2.0)
    gc[m2] = 4.0 - 5.*r[m2] + 5./3.*r[m2]**2 + 5./8.*r[m2]**3 - 0.5*r[m2]**4 + r[m2]**5/12.0 - 2./(3.*r[m2])
    return gc


def _load_da_dynamic_observations(data, sensor_locs, config):
    """Load station h/u series for the DA baselines (v3.4: exact station coords).

    此前取 500 格网最近点（x=4000m 实际取到 4008m，差 1.7σ_h，审计）。
    返回 (times, h_series, u_series, h_downstream, selected_time_idx)；
    selected_time_idx 供 v3.4 共享噪声实现按列取值（与 PINN 同一 realization）。
    """
    times = np.asarray(data['t'], dtype=float)
    valid = np.isfinite(times) & (times >= 0.0) & (times <= proj_config.T_MAX)
    if not np.any(valid):
        raise ValueError("pyclaw_solution.npy contains no observations in the 2-hour window")

    valid_indices = np.flatnonzero(valid)
    n_time = config.get('da_time_points', 4 if config.get('fast_mode', False) else 60)
    if n_time is None:
        selected = valid_indices
    else:
        n_time = max(1, min(int(n_time), len(valid_indices)))
        selected = valid_indices[np.linspace(0, len(valid_indices) - 1, n_time).round().astype(int)]

    sensor_locs = np.asarray(sensor_locs, dtype=float)
    h_interp = np.asarray([
        np.interp(sensor_locs, data['x'], frame)
        for frame in np.asarray(data['h'])[selected]
    ])
    u_interp = np.asarray([
        np.interp(sensor_locs, data['x'], frame)
        for frame in np.asarray(data['u'])[selected]
    ])
    return (
        times[selected],
        h_interp,
        u_interp,
        float(h_interp[-1, -1]),
        selected,
    )


def _known_inflow_discharge(observation_times):
    """Return the known inflow used by ``pyclaw_solver`` for each DA time."""
    # The main run starts after the 3600 s output shift in pyclaw_solver.py.
    solver_time = np.asarray(observation_times, dtype=float) + 3600.0
    solver_time = np.minimum(solver_time, 10800.0)
    return 20.0 + 10.0 * np.sin(2.0 * np.pi * solver_time / 10800.0) * (
        (10800.0 - solver_time) / 10800.0
    )


def _pack_da_observations(h_values, u_values, obs_mode):
    if obs_mode == 'h-only':
        return h_values.ravel()
    if obs_mode == 'u-only':
        return u_values.ravel()
    return np.concatenate([h_values.ravel(), u_values.ravel()])


def _get_da_qin_func(data, sensor_locs, config):
    """统一信息协议：DA 前向的入流改用站点估计 Q_est（不再用真值 Q_in 公式）。

    Q_est 与 PINN 侧同一实现（q_estimator.estimate_q_in），站点噪声用
    obs_noise.draw_station_noise 同 seed/形状 → 与 PINN 站点观测同一噪声实现。
    结果缓存于 config['_da_qin_cache']（一个 config 一次估计）。
    use_q_est 未开启时返回 None（历史真值入流行为）。
    """
    if not config.get('use_q_est', False):
        return None
    if '_da_qin_cache' in config:
        return config['_da_qin_cache']
    from q_estimator import estimate_q_in, make_solver_qin_func
    from obs_noise import draw_station_noise

    n_sensors = len(sensor_locs)
    x_grid = np.asarray(data['x'], dtype=float)
    idx = [np.argmin(np.abs(x_grid - loc)) for loc in sensor_locs]
    h_series = np.asarray(data['h'], dtype=float)[:, idx]  # (n_time, n_sensors)
    u_series = np.asarray(data['u'], dtype=float)[:, idx]
    sigma_h = float(config.get('noise_sigma_h', 0.0) or 0.0)
    sigma_u = float(config.get('noise_sigma_u', 0.0) or 0.0)
    seed = int(config.get('noise_seed', config.get('seed', 42)))
    noise_h, noise_u = draw_station_noise(
        n_sensors, h_series.shape[0], seed, sigma_h, sigma_u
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
        storage_correct=bool(config.get('q_storage_corr', False)),
        smooth_sigma_s=float(config.get('q_smooth_sigma_s', 210.0)),
    )
    func = make_solver_qin_func(times, q_est)
    config['_da_qin_cache'] = func
    mode = 'storage-corrected' if config.get('q_storage_corr') else 'multi-station mean'
    print(f"   [DA] Q_in unified protocol ({mode}): Q_est from {n_sensors} noisy "
          f"stations, mean={np.mean(q_est):.3f} m3/s (true formula mean~20)")
    return func


def _get_da_ic_field(config, nx):
    """相同输入对照臂：加载外部 IC 场（da_ic_field = npy 路径，dict 含
    x/h/u[/hu]，如 FR bg-OI 导出场）。返回 (h, hu) 或 None（未配置）。

    网格数必须与 twin nx 一致（直接赋值、无重采样）；每 config 只 load
    一次（缓存于 _da_ic_field_cache）。
    """
    path = config.get('da_ic_field')
    if not path:
        return None
    cache = config.get('_da_ic_field_cache')
    if cache is not None and cache[0] == int(nx):
        return cache[1]
    d = np.load(path, allow_pickle=True).item()
    h = np.asarray(d['h'], dtype=float)
    if len(h) != int(nx):
        raise ValueError(
            f"da_ic_field 网格 {len(h)} != twin nx {nx}（场与 twin 必须同网格）")
    hu = (np.asarray(d['hu'], dtype=float) if 'hu' in d
          else h * np.asarray(d['u'], dtype=float))
    print(f"   [DA] IC field loaded ({path}): {len(h)} cells, "
          f"h range [{h.min():.4f}, {h.max():.4f}] m (same-input arm)")
    field = (h, hu)
    config['_da_ic_field_cache'] = (int(nx), field)
    return field


def _run_pyclaw_dynamic_observations(n_ctrl_values, x_ctrl, da_times, sensor_locs, nx,
                                     q_in_func=None, fwd_output_times=120,
                                     ic_noise=0.0, ic_field=None,
                                     bc_state_func=None, main_tfinal=None,
                                     t_shift=None, write_output=True):
    """Run a reduced PyClaw twin and return dynamic sensor h/u observations.

    q_in_func：统一信息协议下传入站点估计的入流过程（solver 时钟），
    None = 沿用硬编码真值入流公式（历史行为）。
    fwd_output_times：twin 的输出帧数（默认 120，历史行为）；全时间点
    同化（721 快照）时应配 1080（10s 间隔）避免时间插值损失。
    ic_field=(h, hu)：主循环初始态用外部 IC 场（相同输入对照臂）。
    bc_state_func/main_tfinal/t_shift：同规则臂（2026-11-25）透传给
    pyclaw_solver.run_simulation；None = 历史行为。
    """
    output_dir = tempfile.mkdtemp(prefix='da_pyclaw_')
    try:
        def manning_profile(x_values):
            return np.interp(x_values, x_ctrl, n_ctrl_values)

        with open(os.devnull, 'w') as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
            solution = pyclaw_solver.run_simulation(
                manning_profile=manning_profile,
                q_in_func=q_in_func,
                ic_noise=ic_noise,
                ic_field=ic_field,
                bc_state_func=bc_state_func,
                main_tfinal=main_tfinal,
                t_shift=t_shift,
                write_output=write_output,
                output_dir=output_dir,
                solution_path=None,
                ic_path=None,
                main_num_output_times=int(fwd_output_times),
                num_cells=nx,
            )

        h_sensor = np.asarray([
            np.interp(sensor_locs, solution['x'], frame)
            for frame in solution['h']
        ])
        u_sensor = np.asarray([
            np.interp(sensor_locs, solution['x'], frame)
            for frame in solution['u']
        ])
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


def _si_inputs(config, sensor_locs):
    """同规则臂输入（DA/ES 的 IC/BC/obs 全部按 FR 同一规则）。

    config['da_bc_mode']='boundary_station' 时启用；全部输入取自
    export_si_inputs.py 导出的 npz。该导出脚本在 FR 代码目录（src_u1）内直接
    调用 FR 的同一实现——obs: dataset.get_internal_sensors +
    obs_noise.apply_pinnoise；边界: dataset.build_boundary_station_bc；
    初值: train_curriculum.run_background_spinup + oi_correction——所以三类
    数据与 FR 训练实际所用的逐位一致，这里只做读取与拼装。
      臂 A（da_boundary_obs=False，默认）：边界序列只作前向 BC；观测 = FR 的
          9 个内部站（与 FR 的 data loss 站集合相同）。
      臂 B（da_boundary_obs=True）：臂 A + 两端 h、u 序列并入观测向量——FR 的
          边界项对两端 h、u 都施加软约束，前向 BC 只能传入每端"进入"的一个
          特征量，"离开"的那条须经代价函数约束。cfg['layout'] 须相应给 11 站
          [0, 1000, ..., 9000, 10000]（只用于控制点激活掩膜与 ES 局地化）。
    模型观测算子在 si['model_locs'] 上取值：内部站用 FR 实际使用的站坐标
    obs_x（真值格最近点，与 FR 网络输入同一坐标），臂 B 另加两端 x=0、x=L。
    未启用返回 None（历史行为，逐位不变）。
    """
    if config.get('da_bc_mode') != 'boundary_station':
        return None
    cache = config.get('_si_inputs_cache')
    if cache is not None:
        return cache
    d = np.load(config['da_inputs_npz'])
    t_obs = np.asarray(d['obs_t'], dtype=float)
    h9 = np.asarray(d['obs_h'], dtype=float).T      # (n_time, 9)：含噪，FR 同一份
    u9 = np.asarray(d['obs_u'], dtype=float).T
    t_bc = np.asarray(d['bc_t'], dtype=float)
    hb = np.asarray(d['bc_h'], dtype=float)         # (n_time, 2)：[x=0, x=L]
    ub = np.asarray(d['bc_u'], dtype=float)
    use_bobs = bool(config.get('da_boundary_obs', False))
    obs_x = np.asarray(d['obs_x'], dtype=float)     # FR 实际站坐标（真值格最近点）
    n_exp = h9.shape[1] + (2 if use_bobs else 0)
    if len(np.asarray(sensor_locs, dtype=float)) != n_exp:
        raise ValueError(
            f"同规则臂{'B' if use_bobs else 'A'}要求 layout 为 {n_exp} 站"
            f"（{'[0, 1000, ..., 9000, 10000]' if use_bobs else 'uniform 9 站'}）")
    if use_bobs:
        model_locs = np.concatenate([[0.0], obs_x, [proj_config.X_MAX]])
        h_obs = np.column_stack([hb[:, 0], h9, hb[:, 1]])
        u_obs = np.column_stack([ub[:, 0], u9, ub[:, 1]])
    else:
        model_locs = obs_x
        h_obs, u_obs = h9, u9

    def bc_state_func(t):
        # 观测窗时钟；窗外取端值（同规则臂主循环恰好覆盖 [t_bc[0], t_bc[-1]]）
        tt = min(max(float(t), t_bc[0]), t_bc[-1])
        return (float(np.interp(tt, t_bc, hb[:, 0])), float(np.interp(tt, t_bc, ub[:, 0])),
                float(np.interp(tt, t_bc, hb[:, 1])), float(np.interp(tt, t_bc, ub[:, 1])))

    si = dict(
        times=t_obs, h_obs=h_obs, u_obs=u_obs,
        bc_state_func=bc_state_func,
        ic_field=(np.asarray(d['ic_h'], dtype=float), np.asarray(d['ic_hu'], dtype=float)),
        main_tfinal=float(t_bc[-1] - t_bc[0]), t_shift=float(t_bc[0]),
        boundary_obs=use_bobs, model_locs=model_locs,
    )
    print(f"   [DA] SAME-RULE inputs ({'arm B: BC + boundary misfit' if use_bobs else 'arm A: BC only'}): "
          f"obs {h_obs.shape[0]} times x {h_obs.shape[1]} stations, twin window "
          f"[0, {si['main_tfinal']:.0f}] s from FR bg-OI IC, both ends = FR boundary-station series")
    config['_si_inputs_cache'] = si
    return si


def _build_dynamic_linear_model_si(data, sensor_locs, config, obs_mode, initial_ctrl, si):
    """同规则臂的局部线性观测算子：与 _build_dynamic_linear_model 同构。

    仅输入来源不同（全部取自 si，见 _si_inputs）：含噪观测不再叠加
    corrupt_da_observations（npz 里已是 FR 的同一份含噪观测）；前向不传
    Q_est 入流、不做 warm-up、无窗前空转，两端边界状态与初值场均来自 si。
    """
    da_times, h_obs, u_obs = si['times'], si['h_obs'], si['u_obs']
    sensor_locs = si['model_locs']      # 模型观测算子的取值坐标（见 _si_inputs）
    n_ctrl = config.get('da_n_ctrl', 20 if config.get('fast_mode', False) else 50)
    x_ctrl = np.linspace(0.0, proj_config.X_MAX, n_ctrl)
    nx = config.get('da_nx', 200 if config.get('fast_mode', False) else 500)
    if initial_ctrl is None:
        base_ctrl = np.full(n_ctrl, proj_config.MANNING_BASE, dtype=float)
    else:
        base_ctrl = np.asarray(initial_ctrl, dtype=float).copy()
    fd_step = config.get('da_fd_step', 0.002)
    # 输出帧间隔与观测时间格一致（10 s）→ 观测算子无时间插值损失
    n_out = int(round(si['main_tfinal'] / float(np.median(np.diff(da_times)))))

    def _fwd(nc):
        return _run_pyclaw_dynamic_observations(
            nc, x_ctrl, da_times, sensor_locs, nx,
            q_in_func=None, fwd_output_times=n_out, ic_noise=0.0,
            ic_field=si['ic_field'], bc_state_func=si['bc_state_func'],
            main_tfinal=si['main_tfinal'], t_shift=si['t_shift'],
            write_output=False)

    h_base, u_base = _fwd(base_ctrl)
    y_base = _pack_da_observations(h_base, u_base, obs_mode)
    jacobian = np.zeros((len(y_base), n_ctrl), dtype=float)
    # 与历史路径同一掩膜逻辑：首个"站"上游的控制点列恒为 0，跳过其前向
    jac_active = (x_ctrl >= np.min(sensor_locs))
    for k in range(n_ctrl):
        if not jac_active[k]:
            continue
        perturbed = base_ctrl.copy()
        perturbed[k] += fd_step
        h_pert, u_pert = _fwd(perturbed)
        jacobian[:, k] = (
            _pack_da_observations(h_pert, u_pert, obs_mode) - y_base
        ) / fd_step

    y_obs = _pack_da_observations(h_obs, u_obs, obs_mode)
    return {
        'times': da_times,
        'h_obs': h_obs,
        'u_obs': u_obs,
        'y_obs': y_obs,
        'y_base': y_base,
        'jacobian': jacobian,
        'base_ctrl': base_ctrl,
        'x_ctrl': x_ctrl,
        'x_obs': np.asarray(sensor_locs, dtype=float),
        'sensor_locs': sensor_locs,
        'si': si,
    }


def _build_dynamic_linear_model(data, sensor_locs, config, obs_mode, initial_ctrl=None):
    """Build a PyClaw-based local linear observation operator in control space."""
    _si = _si_inputs(config, sensor_locs)
    if _si is not None:
        return _build_dynamic_linear_model_si(
            data, sensor_locs, config, obs_mode, initial_ctrl, _si)
    da_times, h_obs, u_obs, _, sel_time_idx = _load_da_dynamic_observations(
        data, sensor_locs, config
    )
    n_ctrl = config.get('da_n_ctrl', 20 if config.get('fast_mode', False) else 50)
    x_ctrl = np.linspace(0.0, proj_config.X_MAX, n_ctrl)
    nx = config.get('da_nx', 200 if config.get('fast_mode', False) else 500)
    if initial_ctrl is None:
        base_ctrl = np.full(n_ctrl, proj_config.MANNING_BASE, dtype=float)
    else:
        base_ctrl = np.asarray(initial_ctrl, dtype=float).copy()
    fd_step = config.get('da_fd_step', 0.002)
    qfunc = _get_da_qin_func(data, sensor_locs, config)
    icf = _get_da_ic_field(config, nx)

    h_base, u_base = _run_pyclaw_dynamic_observations(
        base_ctrl, x_ctrl, da_times, sensor_locs, nx,
        q_in_func=qfunc, fwd_output_times=config.get('da_forward_output_times', 120),
            ic_noise=float(config.get('da_ic_noise', 0.0) or 0.0),
            ic_field=icf
    )
    y_base = _pack_da_observations(h_base, u_base, obs_mode)
    jacobian = np.zeros((len(y_base), n_ctrl), dtype=float)
    # 审计：站台跨度外的控制点恒为 n_b（active_ctrl 掩膜），其 Jacobian
    # 列恒为 0 —— 跳过这些前向可省 ~20% 机时（每案例少跑 10 次 PyClaw）
    jac_active = (x_ctrl >= np.min(sensor_locs))  # 2026-11-09 审计修复:
    # 下游核单侧(站 s 对 x_p>=x_s 敏感)——max(station) 截断把下游尾信号
    # 挤到最后活动节点成伪峰(8541 案例);上游侧<x_min 才真盲
    for k in range(n_ctrl):
        if not jac_active[k]:
            continue
        perturbed = base_ctrl.copy()
        perturbed[k] += fd_step
        h_pert, u_pert = _run_pyclaw_dynamic_observations(
            perturbed, x_ctrl, da_times, sensor_locs, nx, q_in_func=qfunc, fwd_output_times=config.get('da_forward_output_times', 120),
            ic_noise=float(config.get('da_ic_noise', 0.0) or 0.0),
            ic_field=icf
        )
        jacobian[:, k] = (
            _pack_da_observations(h_pert, u_pert, obs_mode) - y_base
        ) / fd_step

    y_obs = _pack_da_observations(h_obs, u_obs, obs_mode)
    # 观测噪声注入（绝对单位 sigma_h/sigma_u；sigma=0 时 no-op）。
    # 线性模型 y_base/jacobian 始终基于干净模拟——噪声只作用于观测向量。
    y_obs = corrupt_da_observations(y_obs, h_obs.size, obs_mode, config,
                                    time_idx=sel_time_idx,
                                    n_sensors=len(sensor_locs),
                                    n_time_full=len(np.asarray(data['t'])))
    return {
        'times': da_times,
        'h_obs': h_obs,
        'u_obs': u_obs,
        'y_obs': y_obs,
        'y_base': y_base,
        'jacobian': jacobian,
        'base_ctrl': base_ctrl,
        'x_ctrl': x_ctrl,
        'x_obs': np.asarray(sensor_locs, dtype=float),  # v3.4: 精确站坐标（此前 500 格网）
        'sensor_locs': sensor_locs,
    }


def _prepare_gaussian_da_observations(data, sensor_locs, config):
    times, h_obs, u_obs, _, _ = _load_da_dynamic_observations(
        data, sensor_locs, config
    )
    return times, h_obs, u_obs


def _gaussian_control_profile(theta, x_values):
    amplitude, center, width = theta
    return proj_config.MANNING_BASE + amplitude * np.exp(
        -((x_values - center) ** 2) / (2.0 * width ** 2)
    )


def _square_control_profile(theta, x_values):
    amplitude, center, width = theta
    profile = np.full_like(x_values, proj_config.MANNING_BASE, dtype=float)
    profile[np.abs(x_values - center) <= 2.0 * width] += amplitude
    return profile


def _run_gaussian_4dvar(data, sensor_locs, config):
    times, h_obs, u_obs = _prepare_gaussian_da_observations(
        data, sensor_locs, config
    )
    x_ctrl = np.linspace(
        0.0, proj_config.X_MAX, config.get('da_profile_points', 2000)
    )
    nx = config.get('da_nx', 500)
    sigma_h = config.get('da_sigma_h', 0.01)
    sigma_u = config.get('da_sigma_u', 0.01)
    qfunc = _get_da_qin_func(data, sensor_locs, config)
    icf = _get_da_ic_field(config, nx)

    def objective(transformed_theta):
        theta = np.array([
            transformed_theta[0], transformed_theta[1],
            np.exp(transformed_theta[2]),
        ])
        n_ctrl = _gaussian_control_profile(theta, x_ctrl)
        h_pred, u_pred = _run_pyclaw_dynamic_observations(
            n_ctrl, x_ctrl, times, sensor_locs, nx, q_in_func=qfunc, fwd_output_times=config.get('da_forward_output_times', 120),
            ic_noise=float(config.get('da_ic_noise', 0.0) or 0.0),
            ic_field=icf
        )
        return (
            np.mean(((h_pred - h_obs) / sigma_h) ** 2)
            + np.mean(((u_pred - u_obs) / sigma_u) ** 2)
        )

    initial = np.asarray(
        config.get('da_gaussian_initial', [0.03, 4500.0, 300.0]), dtype=float
    )
    transformed_initial = np.array([initial[0], initial[1], np.log(initial[2])])
    result = minimize(
        objective,
        transformed_initial,
        method='Nelder-Mead',
        bounds=[(0.001, 0.15), (500.0, 9500.0), (np.log(10.0), np.log(2000.0))],
        options={
            'maxiter': config.get('da_maxiter', 150),
            'xatol': 1e-4,
            'fatol': 1e-6,
        },
    )
    theta = np.array([result.x[0], result.x[1], np.exp(result.x[2])])
    return _gaussian_control_profile(theta, np.linspace(0.0, proj_config.X_MAX, 500))


def _run_gaussian_esmda(data, sensor_locs, config):
    times, h_obs, u_obs = _prepare_gaussian_da_observations(
        data, sensor_locs, config
    )
    y_obs = np.concatenate([h_obs.ravel(), u_obs.ravel()])
    x_ctrl = np.linspace(
        0.0, proj_config.X_MAX, config.get('da_profile_points', 2000)
    )
    nx = config.get('da_nx', 500)
    ensemble_size = config.get('da_ensemble_size', 40)
    n_alpha = config.get('da_n_alpha', 4)
    sigma_h = config.get('da_sigma_h', 0.01)
    sigma_u = config.get('da_sigma_u', 0.01)
    obs_std = np.concatenate([
        np.full(h_obs.size, sigma_h), np.full(u_obs.size, sigma_u)
    ])
    rng = np.random.default_rng(config.get('da_prior_seed', config.get('seed', 42) + 1000))
    ensemble = np.column_stack([
        rng.normal(0.03, 0.015, ensemble_size),
        rng.normal(4500.0, 700.0, ensemble_size),
        rng.uniform(np.log(10.0), np.log(2000.0), ensemble_size),
    ])
    qfunc = _get_da_qin_func(data, sensor_locs, config)
    icf = _get_da_ic_field(config, nx)

    for _ in range(n_alpha):
        predictions = []
        for transformed_theta in ensemble:
            theta = np.array([
                transformed_theta[0], transformed_theta[1],
                np.exp(transformed_theta[2]),
            ])
            n_ctrl = _gaussian_control_profile(theta, x_ctrl)
            h_pred, u_pred = _run_pyclaw_dynamic_observations(
                n_ctrl, x_ctrl, times, sensor_locs, nx, q_in_func=qfunc, fwd_output_times=config.get('da_forward_output_times', 120),
            ic_noise=float(config.get('da_ic_noise', 0.0) or 0.0),
            ic_field=icf
            )
            predictions.append(np.concatenate([h_pred.ravel(), u_pred.ravel()]))
        predictions = np.asarray(predictions)
        model_anomalies = ensemble - np.mean(ensemble, axis=0)
        obs_anomalies = predictions - np.mean(predictions, axis=0)
        whitened = obs_anomalies / obs_std
        system = (
            whitened @ whitened.T
            + n_alpha * (ensemble_size - 1) * np.eye(ensemble_size)
        )
        for j in range(ensemble_size):
            perturbed_obs = y_obs + rng.normal(
                0.0, np.sqrt(n_alpha) * obs_std
            )
            rhs = whitened @ ((perturbed_obs - predictions[j]) / obs_std)
            weights = np.linalg.solve(system, rhs)
            ensemble[j] += model_anomalies.T @ weights
        ensemble[:, 0] = np.clip(ensemble[:, 0], 0.001, 0.12)
        ensemble[:, 1] = np.clip(ensemble[:, 1], 500.0, 9500.0)
        ensemble[:, 2] = np.clip(
            ensemble[:, 2], np.log(10.0), np.log(2000.0)
        )

    mean_theta = np.mean(ensemble, axis=0)
    mean_theta[2] = np.exp(mean_theta[2])
    return _gaussian_control_profile(
        mean_theta, np.linspace(0.0, proj_config.X_MAX, 500)
    )


def _run_square_4dvar(data, sensor_locs, config):
    times, h_obs, u_obs = _prepare_gaussian_da_observations(
        data, sensor_locs, config
    )
    x_ctrl = np.linspace(
        0.0, proj_config.X_MAX, config.get('da_profile_points', 2000)
    )
    nx = config.get('da_nx', 300)
    sigma_h = config.get('da_sigma_h', 0.01)
    sigma_u = config.get('da_sigma_u', 0.01)
    qfunc = _get_da_qin_func(data, sensor_locs, config)
    icf = _get_da_ic_field(config, nx)

    def objective(theta):
        n_ctrl = _square_control_profile(theta, x_ctrl)
        h_pred, u_pred = _run_pyclaw_dynamic_observations(
            n_ctrl, x_ctrl, times, sensor_locs, nx, q_in_func=qfunc, fwd_output_times=config.get('da_forward_output_times', 120),
            ic_noise=float(config.get('da_ic_noise', 0.0) or 0.0),
            ic_field=icf
        )
        return (
            np.mean(((h_pred - h_obs) / sigma_h) ** 2)
            + np.mean(((u_pred - u_obs) / sigma_u) ** 2)
        )

    result = differential_evolution(
        objective,
        bounds=[(0.001, 0.15), (500.0, 9500.0), (10.0, 2000.0)],
        seed=config.get('seed', 42),
        popsize=config.get('da_de_popsize', 6),
        maxiter=config.get('da_de_maxiter', 20),
        tol=1e-3,
        polish=True,
        workers=1,
        updating='immediate',
    )
    return _square_control_profile(result.x, np.linspace(0.0, proj_config.X_MAX, 500))


def _run_square_esmda(data, sensor_locs, config):
    times, h_obs, u_obs = _prepare_gaussian_da_observations(
        data, sensor_locs, config
    )
    y_obs = np.concatenate([h_obs.ravel(), u_obs.ravel()])
    x_ctrl = np.linspace(
        0.0, proj_config.X_MAX, config.get('da_profile_points', 2000)
    )
    nx = config.get('da_nx', 300)
    ensemble_size = config.get('da_ensemble_size', 50)
    n_alpha = config.get('da_n_alpha', 6)
    sigma_h = config.get('da_sigma_h', 0.01)
    sigma_u = config.get('da_sigma_u', 0.01)
    obs_std = np.concatenate([
        np.full(h_obs.size, sigma_h), np.full(u_obs.size, sigma_u)
    ])
    rng = np.random.default_rng(config.get('da_prior_seed', config.get('seed', 42) + 1000))
    ensemble = np.column_stack([
        np.clip(rng.normal(0.05, 0.035, ensemble_size), 0.001, 0.15),
        np.clip(rng.normal(4500.0, 1200.0, ensemble_size), 500.0, 9500.0),
        rng.uniform(np.log(10.0), np.log(2000.0), ensemble_size),
    ])
    qfunc = _get_da_qin_func(data, sensor_locs, config)
    icf = _get_da_ic_field(config, nx)

    for _ in range(n_alpha):
        predictions = []
        for transformed_theta in ensemble:
            theta = np.array([
                transformed_theta[0], transformed_theta[1],
                np.exp(transformed_theta[2]),
            ])
            n_ctrl = _square_control_profile(theta, x_ctrl)
            h_pred, u_pred = _run_pyclaw_dynamic_observations(
                n_ctrl, x_ctrl, times, sensor_locs, nx, q_in_func=qfunc, fwd_output_times=config.get('da_forward_output_times', 120),
            ic_noise=float(config.get('da_ic_noise', 0.0) or 0.0),
            ic_field=icf
            )
            predictions.append(np.concatenate([h_pred.ravel(), u_pred.ravel()]))
        predictions = np.asarray(predictions)
        model_anomalies = ensemble - np.mean(ensemble, axis=0)
        obs_anomalies = predictions - np.mean(predictions, axis=0)
        whitened = obs_anomalies / obs_std
        system = (
            whitened @ whitened.T
            + n_alpha * (ensemble_size - 1) * np.eye(ensemble_size)
        )
        for j in range(ensemble_size):
            perturbed_obs = y_obs + rng.normal(
                0.0, np.sqrt(n_alpha) * obs_std
            )
            rhs = whitened @ ((perturbed_obs - predictions[j]) / obs_std)
            weights = np.linalg.solve(system, rhs)
            ensemble[j] += model_anomalies.T @ weights
        ensemble[:, 0] = np.clip(ensemble[:, 0], 0.001, 0.15)
        ensemble[:, 1] = np.clip(ensemble[:, 1], 500.0, 9500.0)
        ensemble[:, 2] = np.clip(
            ensemble[:, 2], np.log(10.0), np.log(2000.0)
        )

    mean_theta = np.mean(ensemble, axis=0)
    mean_theta[2] = np.exp(mean_theta[2])
    return _square_control_profile(
        mean_theta, np.linspace(0.0, proj_config.X_MAX, 500)
    )


def run_4dvar_inversion(config):
    """Dynamic-window 4D-Var using a reduced PyClaw linearized operator."""
    data_path = config.get('data_path', 'pyclaw_solution.npy')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"{data_path} not found. Run simulation first.")

    data = np.load(data_path, allow_pickle=True).item()
    X_MAX = proj_config.X_MAX
    x_output = np.linspace(0.0, X_MAX, 500)
    layout = config.get('layout', 'uniform')
    sensor_locs = get_sensor_locations(config.get('n_sensors', 9), layout, X_MAX)
    if config.get('da_parameterization') == 'gaussian':
        return _run_gaussian_4dvar(data, sensor_locs, config)
    if config.get('da_parameterization') == 'square':
        return _run_square_4dvar(data, sensor_locs, config)
    obs_mode = config.get('obs_mode', 'h+u')
    # 增量式 4D-Var（v3.4，审计）：此前只在背景 n_b 处建一次 Jacobian
    # 后解线性 LS——是"单次线性化反演"而非 4D-Var（同 50 节点非线性粗搜已达
    # pk 0.735 vs 线性版 0.475）。da_outer>1 时每个外循环在当前解处重建算子。
    da_outer = max(1, int(config.get('da_outer', 1)))
    nc_opt = None
    for outer in range(da_outer):
        model = config.get('_da_linear_model_cache')
        if model is None:
            model = _build_dynamic_linear_model(
                data, sensor_locs, config, obs_mode, initial_ctrl=nc_opt)
            config['_da_linear_model_cache'] = model
        y_obs = model['y_obs']
        y_base = model['y_base']
        jacobian = model['jacobian']
        base_ctrl = model['base_ctrl']
        x_ctrl = model['x_ctrl']
        active_ctrl = (
            (x_ctrl >= np.min(sensor_locs))  # mask 修复同上(下游全激活)
        )

        if obs_mode in ('h+u', 'h+noise_u'):
            n_h = model['h_obs'].size
            scale = np.concatenate([
                np.full(n_h, config.get('da_sigma_h', 0.01)),
                np.full(n_h, config.get('da_sigma_u', 0.01)),
            ])
        elif obs_mode == 'h-only':
            scale = np.full(y_obs.size, config.get('da_sigma_h', 0.01))
        else:
            scale = np.full(y_obs.size, config.get('da_sigma_u', 0.01))
        scale = np.maximum(scale, 1e-8)

        def cost_fn(active_values, lam_tv):
            nc = base_ctrl.copy()
            nc[active_ctrl] = np.clip(
                active_values, proj_config.MANNING_BASE, 0.25
            )
            y_model = y_base + jacobian @ (nc - base_ctrl)
            residual = (y_model - y_obs) / scale
            err_obs = np.mean(residual ** 2)
            err_tv = lam_tv * np.sum(np.sqrt(np.diff(nc) ** 2 + 1e-10))
            err_bg = config.get('da_bg_lambda', 1000.0) * np.mean(
                (nc - proj_config.MANNING_BASE) ** 2
            )
            return err_obs + err_tv + err_bg

        lam_tv = config.get('da_tv_lambda', 100.0)
        result = minimize(
            cost_fn,
            base_ctrl[active_ctrl].copy(),
            args=(lam_tv,),
            method='L-BFGS-B',
            bounds=[(proj_config.MANNING_BASE, 0.25)] * np.sum(active_ctrl),
            options={
                'maxiter': config.get('da_maxiter', 300),
                'ftol': 1e-12,
                'gtol': 1e-8,
            },
        )
        nc_opt = base_ctrl.copy()
        nc_opt[active_ctrl] = np.clip(
            result.x, proj_config.MANNING_BASE, 0.25
        )
        if outer == 0:
            # 门禁 B2：保留背景 n_b 处的首次线性化——ES-MDA 零成本复用
            config['_da_base_model_cache'] = model
        if outer < da_outer - 1:
            # 外循环：丢弃缓存，在当前解处重建线性化算子
            config['_da_linear_model_cache'] = None
            model = None
    # truth-blind 选择准则（v3.4）：白化观测误拟合（L 曲线纵轴），驱动侧
    # 读入 metrics 行；不含任何真值量
    _ymodel = y_base + jacobian @ (nc_opt - base_ctrl)
    config['_last_obs_cost'] = float(np.mean(((_ymodel - y_obs) / scale) ** 2))
    return np.interp(x_output, x_ctrl, nc_opt)


def run_esmda_inversion(config):
    """Dynamic-window ES-MDA using a reduced PyClaw linearized operator."""
    # v3.4 门禁 B 修复：ES-MDA 必须在背景 n_b 处使用自己的线性化算子——
    # 此前会复用 4D-Var 增量外循环留下的末次缓存（跨方法污染+顺序依赖，
    # 最小脚本复现：base 中点 0.030→0.034→0.038 依次漂移）
    # 优先复用 4D-Var 外循环0 在 n_b 处的背景模型（隔离不变、成本为零）；
    # 无背景缓存时才自建
    if '_da_base_model_cache' in config:
        config['_da_linear_model_cache'] = config['_da_base_model_cache']
    else:
        config.pop('_da_linear_model_cache', None)
    config.pop('_last_obs_cost', None)
    data_path = config.get('data_path', 'pyclaw_solution.npy')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"{data_path} not found. Run simulation first.")

    data = np.load(data_path, allow_pickle=True).item()
    X_MAX = proj_config.X_MAX
    x_output = np.linspace(0.0, X_MAX, 500)
    layout = config.get('layout', 'uniform')
    sensor_locs = get_sensor_locations(config.get('n_sensors', 9), layout, X_MAX)
    if config.get('da_parameterization') == 'gaussian':
        return _run_gaussian_esmda(data, sensor_locs, config)
    if config.get('da_parameterization') == 'square':
        return _run_square_esmda(data, sensor_locs, config)
    obs_mode = config.get('obs_mode', 'h+u')
    model = config.get('_da_linear_model_cache')
    if model is None:
        model = _build_dynamic_linear_model(data, sensor_locs, config, obs_mode)
        config['_da_linear_model_cache'] = model
    y_obs = model['y_obs'].copy()
    y_base = model['y_base']
    jacobian = model['jacobian']
    base_ctrl = model['base_ctrl']
    x_ctrl = model['x_ctrl']
    n_ctrl = len(base_ctrl)
    active_ctrl = (
        (x_ctrl >= np.min(sensor_locs)) & (x_ctrl <= np.max(sensor_locs))
    )
    fast_mode = config.get('fast_mode', False)

    if obs_mode == 'h+noise_u':
        rng_noise = np.random.default_rng(config.get('seed', 42))
        n_h = model['h_obs'].size
        y_obs[n_h:] += rng_noise.normal(
            0.0, 0.05 * np.std(model['u_obs']), model['u_obs'].size
        )

    Ne = config.get('da_ensemble_size', 30 if fast_mode else 100)
    n_alpha = config.get('da_n_alpha', 4 if fast_mode else 8)
    alphas = [n_alpha] * n_alpha
    loc_radius = config.get('da_loc_radius', 1500.0)
    sigma_h = config.get('da_sigma_h', config.get('sigma_obs', 0.01))
    sigma_u = config.get('da_sigma_u', config.get('sigma_obs', 0.01))
    if obs_mode in ('h+u', 'h+noise_u'):
        n_h = model['h_obs'].size
        r_diag = np.concatenate([
            np.full(n_h, sigma_h ** 2), np.full(n_h, sigma_u ** 2)
        ])
    elif obs_mode == 'h-only':
        r_diag = np.full(y_obs.size, sigma_h ** 2)
    else:
        r_diag = np.full(y_obs.size, sigma_u ** 2)

    rng = np.random.default_rng(config.get('da_prior_seed', config.get('seed', 42) + 1000))
    prior_std = config.get('da_prior_std', 0.015)
    prior_corr = config.get('da_prior_corr_sigma', 2.0)
    prior_noise = gaussian_filter1d(
        rng.normal(0.0, prior_std, (Ne, n_ctrl)), sigma=prior_corr, axis=1
    )
    prior_noise *= prior_std / np.maximum(
        np.std(prior_noise, axis=1, keepdims=True), 1e-8
    )
    # v3.2 共享结构先验：真值族 = n_b + 非负凸起（"知道 n_b"包含"异常只增
    # 不减"），该结构先验对 DA 是承重墙（隔离实验：单独放开 n>=n_b 下界即
    # 全案例崩盘，4D-Var 0.35~0.81 -> -0.17~-2.1）。协议改为**双方共享**：
    # DA 参数域 [n_b, 0.25]，PINN 协议臂 n_bound_min=n_b（run_noise_sweep）。
    # 注（建议的均值校正不可实现）：支撑 [n_b,·] 上任何有散度的先验
    # 均值都严格 > n_b（截断/反射/对数正态皆然；反射实测 0.0432，均值平移
    # brentq 无解——目标函数恒 >=0）。截断高斯的 +0.0065 均值余量是该约束
    # 的固有属性，写作披露（flat 案例幅值轻微通胀的来源），不是 bug。
    ens_ctrl = np.clip(
        proj_config.MANNING_BASE + prior_noise,
        proj_config.MANNING_BASE, 0.25,
    )
    ens_ctrl[:, ~active_ctrl] = proj_config.MANNING_BASE

    n_time = len(model['times'])
    if config.get('da_use_localization', False):
        sensor_block = gaspari_cohn(
            np.abs(x_ctrl[:, None] - sensor_locs[None, :]), loc_radius
        )
        if obs_mode in ('h+u', 'h+noise_u'):
            loc_matrix = np.concatenate([
                np.tile(sensor_block, (1, n_time)),
                np.tile(sensor_block, (1, n_time)),
            ], axis=1)
        else:
            loc_matrix = np.tile(sensor_block, (1, n_time))
    else:
        loc_matrix = np.ones((n_ctrl, len(y_obs)))

    # ── clip 冻结病理（审计发现，如实披露，未修复）──
    # 每步 `np.clip(mc, n_b, 0.25)`：某列全体成员触界后集合异常为 0、增益为
    # 0，该控制点永久冻结。两种修复均实测否决：①z 空间重参数化——线性更新
    # 在 sigmoid 饱和区病态，完美反事实 NSE -28.6；②死列半正态重注入——
    # fast 冒烟通过但生产配置棘轮化（每步注入均值 +0.006 × 8 步 → 幅值
    # pk 2.8-5.7、NSE -3~-14）。缓解因素：v3.3 的 Q_est 蓄量修正大幅降低
    # 系统失配后，冻结列数从 17/40 降到个位数（fast 诊断 2 列），病理影响
    # 已大幅缩小。ES-MDA 作为基线如实报告此缺陷；4D-Var 是健康的变分基线。
    for alpha_i in alphas:
        h_pred = y_base[None, :] + (ens_ctrl - base_ctrl[None, :]) @ jacobian.T
        valid = np.all(np.isfinite(h_pred), axis=1)
        if np.sum(valid) < 5:
            break
        mc = ens_ctrl[valid]
        hv = h_pred[valid]
        d_m = mc - np.mean(mc, axis=0)
        d_h = hv - np.mean(hv, axis=0)
        n_valid = len(mc)
        if config.get('da_use_localization', False):
            p_mh = d_m.T @ d_h / (n_valid - 1)
            p_hh = d_h.T @ d_h / (n_valid - 1)
            gain = (p_mh * loc_matrix) @ np.linalg.solve(
                p_hh + alpha_i * np.diag(r_diag), np.eye(len(y_obs))
            )
            for j in range(n_valid):
                perturbed_obs = y_obs + rng.normal(
                    0.0, np.sqrt(alpha_i * r_diag), len(y_obs)
                )
                mc[j] += gain @ (perturbed_obs - hv[j])
        else:
            obs_std = np.sqrt(r_diag)
            whitened = d_h / obs_std
            system = (
                whitened @ whitened.T
                + alpha_i * (n_valid - 1) * np.eye(n_valid)
            )
            for j in range(n_valid):
                perturbed_obs = y_obs + rng.normal(
                    0.0, np.sqrt(alpha_i) * obs_std
                )
                rhs = whitened @ ((perturbed_obs - hv[j]) / obs_std)
                weights = np.linalg.solve(system, rhs)
                mc[j] += d_m.T @ weights
        mc = np.clip(mc, proj_config.MANNING_BASE, 0.25)
        mc[:, ~active_ctrl] = proj_config.MANNING_BASE
        ens_ctrl[valid] = mc

    mean_ctrl = np.mean(ens_ctrl, axis=0)
    # 公平性审计：去掉仅 ES-MDA 独有的 gaussian_filter1d(sigma=1)
    # 后验平滑（其它方无此步骤）；clip 已在循环内完成
    field = np.interp(x_output, x_ctrl, mean_ctrl)
    return field
