import numpy as np
import os
import shutil
from scipy.optimize import fsolve
from clawpack import pyclaw
from clawpack import riemann
import config

# Global variable for Warmup state
IS_WARMUP = False
ACTIVE_MANNING_PROFILE = None
# 统一信息协议：运行期注入的估计入流过程（solver 时钟）。
# None = 使用下方硬编码真值公式（历史行为，向后兼容）
ACTIVE_QIN_FUNC = None
# 同规则臂（DA/ES 的 IC/BC/obs 全部按 FR 同一规则）：
# 运行期注入的两端边界状态函数 f(t) -> (h_up, u_up, h_dn, u_dn)，t 为观测窗
# 时钟 [0, 7200] s，取值即 FR boundary_station 的边界站序列（真值边界列 +
# 同规格噪声）。None = 历史行为（上游 inflow_bc + 下游 extrap），逐位不变。
ACTIVE_BC_STATE_FUNC = None

# --- 1. Physics Helper Functions ---

def calculate_normal_depth(Q, n_base, S0, B):
    def error_func(h):
        if h <= 1e-4: return -Q
        A = B * h
        P = B + 2 * h
        R = A / P
        Q_calc = (1.0 / n_base) * A * (R**(2.0/3.0)) * (S0**0.5)
        return Q_calc - Q

    h_n = fsolve(error_func, 1.0)[0]
    return h_n

# Global variable for anomaly type
ANOMALY_TYPE = 'gaussian' # 'gaussian' or 'square'

def get_manning_array(x_coords, manning_profile=None):
    """
    Compute spatially varying Manning's n for an array of x coordinates.
    Supports either 'gaussian' or 'square' anomaly types.
    """
    if manning_profile is not None:
        n_vals = np.asarray(manning_profile(x_coords), dtype=float)
        if n_vals.shape != np.asarray(x_coords).shape:
            raise ValueError("manning_profile must return one value per x coordinate")
        return n_vals

    # Base roughness
    n_vals = np.full_like(x_coords, config.MANNING_BASE)

    # Add bumps
    for amp, mu, sigma in config.MANNING_BUMPS:
        if ANOMALY_TYPE == 'gaussian':
            n_vals += amp * np.exp(-((x_coords - mu)**2) / (2 * sigma**2))
        elif ANOMALY_TYPE == 'square':
            # Square wave within [mu - 2*sigma, mu + 2*sigma]
            mask = (x_coords >= mu - 2*sigma) & (x_coords <= mu + 2*sigma)
            n_vals[mask] += amp
        else:
            raise ValueError(f"Unknown ANOMALY_TYPE: {ANOMALY_TYPE}")

    return n_vals

# --- 2. Boundary Conditions ---

def inflow_bc(state, dim, t, qbc, auxbc, num_ghost):
    B = state.problem_data['width']

    if IS_WARMUP:
        Q_in = 20.0
    elif ACTIVE_QIN_FUNC is not None:
        # 统一信息协议：入流用站点估计 Q_est（调用方保证时钟映射 solver_t = obs_t + 3600）
        Q_in = ACTIVE_QIN_FUNC(t)
    else:
        if t > 10800.0: t = 10800.0
        term1 = np.sin(2 * np.pi * t / 10800.0)
        term2 = (10800.0 - t) / 10800.0
        Q_in = 20.0 + 10 * term1 * term2

    h_interior = qbc[0, num_ghost]

    for i in range(num_ghost):
        idx = num_ghost - 1 - i
        qbc[0, idx] = h_interior
        qbc[1, idx] = Q_in / B


def imposed_state_lower_bc(state, dim, t, qbc, auxbc, num_ghost):
    """同规则臂：上游幽灵单元直接取边界站状态 (h_b, h_b·u_b)。

    亚临界流下经 Riemann 解算器只有"进入"域内的特征量 (u-2c) 受幽灵单元
    控制，"离开"的那条由内部解决定；下游 imposed_state_upper_bc 对称。
    """
    h_b, u_b, _, _ = ACTIVE_BC_STATE_FUNC(t)
    for i in range(num_ghost):
        idx = num_ghost - 1 - i
        qbc[0, idx] = h_b
        qbc[1, idx] = h_b * u_b


def imposed_state_upper_bc(state, dim, t, qbc, auxbc, num_ghost):
    """同规则臂：下游幽灵单元同法（取代 extrap）。"""
    _, _, h_b, u_b = ACTIVE_BC_STATE_FUNC(t)
    n = qbc.shape[1]
    for i in range(num_ghost):
        idx = n - num_ghost + i
        qbc[0, idx] = h_b
        qbc[1, idx] = h_b * u_b

# --- 3. Source Term ---

def step_source(solver, state, dt):
    h = state.q[0, :]
    hu = state.q[1, :]
    x_centers = state.grid.x.centers
    n_vals = get_manning_array(x_centers, ACTIVE_MANNING_PROFILE)

    g = state.problem_data['grav']
    S0 = state.problem_data['slope']

    u = np.zeros_like(h)
    mask = h > 1e-3
    u[mask] = hu[mask] / h[mask]

    Sf = (n_vals**2) * u * np.abs(u) / (np.power(h, 4.0/3.0) + 1e-6)
    source_mom = g * h * (S0 - Sf)
    state.q[1, :] += dt * source_mom

# --- 4. Setup & Main ---

def setup(tfinal, num_output_times, outdir, num_cells=8000):
    try:
        rs = riemann.shallow_roe_with_efix_1D
    except ImportError:
        from clawpack.riemann.shallow_1D_py import shallow_hll_1D as rs

    solver = pyclaw.ClawSolver1D(rs)
    solver.kernel_language = 'Fortran' if 'roe' in rs.__name__ else 'Python'
    solver.bc_lower[0] = pyclaw.BC.custom
    solver.user_bc_lower = inflow_bc
    solver.bc_upper[0] = pyclaw.BC.extrap
    if ACTIVE_BC_STATE_FUNC is not None:
        # 同规则臂：两端均为施加的边界站状态（开关关闭时不进入，setup 逐位不变）
        solver.user_bc_lower = imposed_state_lower_bc
        solver.bc_upper[0] = pyclaw.BC.custom
        solver.user_bc_upper = imposed_state_upper_bc
    solver.step_source = step_source
    solver.source_split = 1

    x = pyclaw.Dimension(config.X_MIN, config.X_MAX, num_cells, name='x')
    domain = pyclaw.Domain(x)
    state = pyclaw.State(domain, 2)
    state.problem_data['grav'] = config.GRAVITY
    state.problem_data['slope'] = config.SLOPE
    state.problem_data['width'] = config.WIDTH

    claw = pyclaw.Controller()
    claw.tfinal = tfinal
    claw.solution = pyclaw.Solution(state, domain)
    claw.solver = solver
    claw.solver.max_steps = 1000000

    claw.num_output_times = num_output_times
    claw.outdir = outdir
    claw.keep_copy = True
    return claw

def run_simulation(
    override_bumps=None,
    manning_profile=None,
    q_in_func=None,
    ic_noise=0.0,
    ic_field=None,
    output_dir='./_output_pyclaw',
    solution_path='pyclaw_solution.npy',
    ic_path='ic_data.npy',
    main_num_output_times=1080,
    num_cells=8000,
    bc_state_func=None,
    main_tfinal=None,
    t_shift=None,
    write_output=True,
):
    """
    Runs the PyClaw simulation and returns the solution dictionary.
    If override_bumps is provided, it temporarily overrides config.MANNING_BUMPS.
    If manning_profile is provided, it must be a callable mapping x coordinates
    to Manning's n and takes precedence over config.MANNING_BUMPS.
    If q_in_func is provided, it must be a callable of solver time [s] returning
    the inflow discharge [m^3/s]; it replaces the hardcoded truth inflow formula
    during the main run (warm-up stays at Q=20).
    ic_field=(h, hu)：主循环初始态直接用外部 IC 场（相同输入对照臂，如
    FR bg-OI 场）；网格数必须与 num_cells 一致。ic_noise 与其可叠加。
    bc_state_func（同规则臂，2026-11-25）：f(t)->(h_up,u_up,h_dn,u_dn)，两端边界
    状态取 FR 的边界站序列。给定时不做 warm-up、不空转窗前 3600 s：主循环从
    t=0 的 ic_field 起步跑 main_tfinal（三者须同时给），输出帧减去 t_shift。
    None = 历史行为，逐位不变。
    """
    if bc_state_func is not None:
        return _run_same_rule(
            manning_profile, ic_field, output_dir, main_num_output_times,
            num_cells, bc_state_func, main_tfinal, t_shift, write_output)
    global IS_WARMUP, ACTIVE_MANNING_PROFILE, ACTIVE_QIN_FUNC

    # Backup original bumps if overriding
    original_bumps = None
    if override_bumps is not None:
        original_bumps = config.MANNING_BUMPS
        config.MANNING_BUMPS = override_bumps
    original_profile = ACTIVE_MANNING_PROFILE
    ACTIVE_MANNING_PROFILE = manning_profile
    original_qin = ACTIVE_QIN_FUNC
    ACTIVE_QIN_FUNC = q_in_func

    outdir = output_dir
    if os.path.exists(outdir): shutil.rmtree(outdir)
    os.makedirs(outdir)

    Q_base = 20.0
    h_normal = calculate_normal_depth(Q_base, config.MANNING_BASE, config.SLOPE, config.WIDTH)
    u_normal = Q_base / (config.WIDTH * h_normal)

    print("--- Physics Simulation Setup ---")
    print(f"Base n: {config.MANNING_BASE}")
    print(f"Bumps: {config.MANNING_BUMPS}")

    print("Starting Warm-up (10800s)...")
    IS_WARMUP = True
    claw = setup(
        tfinal=10800.0,
        num_output_times=5,
        outdir=outdir,
        num_cells=num_cells,
    )
    claw.solution.state.q[0, :] = h_normal
    claw.solution.state.q[1, :] = h_normal * u_normal
    claw.run()

    sol_warmup = claw.solution
    h_warmup = sol_warmup.state.q[0, :].copy()
    hu_warmup = sol_warmup.state.q[1, :].copy()
    x_coords = sol_warmup.state.grid.x.centers

    # [Steady-state Convergence Check]
    if len(claw.frames) >= 2:
        h_prev = claw.frames[-2].state.q[0, :]
        h_last = claw.frames[-1].state.q[0, :]
        max_diff = np.max(np.abs(h_last - h_prev))
        print(f"Steady-state convergence check (last {10800.0/5}s): max|dh| = {max_diff:.2e} m")
        if max_diff > 1e-4:
            print("WARNING: Steady state not fully reached! Max diff is greater than 1e-4.")

    u_warmup = np.zeros_like(h_warmup)
    mask = h_warmup > 1e-4
    u_warmup[mask] = hu_warmup[mask] / h_warmup[mask]
    if ic_path is not None:
        os.makedirs(os.path.dirname(ic_path) or '.', exist_ok=True)
        np.save(ic_path, {'x': x_coords, 'h': h_warmup, 'u': u_warmup})

    print("\nStarting Main Simulation (10800s)...")
    IS_WARMUP = False
    claw = setup(
        tfinal=10800.0,
        num_output_times=main_num_output_times,
        outdir=outdir,
        num_cells=num_cells,
    )
    claw.solution.state.q[0, :] = h_warmup
    claw.solution.state.q[1, :] = hu_warmup
    # ic_field=(h, hu)：主循环初始态覆盖为外部 IC 场（相同输入对照臂）。
    # warm-up 仍照常执行（成本 5 帧，可忽略），仅初始态被替换。
    if ic_field is not None:
        h_ic, hu_ic = ic_field
        h_ic = np.asarray(h_ic, dtype=float)
        hu_ic = np.asarray(hu_ic, dtype=float)
        if len(h_ic) != len(h_warmup) or len(hu_ic) != len(hu_warmup):
            raise ValueError(
                f"ic_field 网格 ({len(h_ic)}/{len(hu_ic)}) 与求解网格 "
                f"({len(h_warmup)}) 不一致")
        claw.solution.state.q[0, :] = h_ic
        claw.solution.state.q[1, :] = hu_ic
    # ic_noise>0：主循环初始状态加 N(0, ic_noise) 扰动（Gate C 的 DA 完美
    # spin-up IC 依赖量化对照；固定 rng 保证可复现）
    if ic_noise > 0.0:
        _rng = np.random.default_rng(12345)
        claw.solution.state.q[0, :] = (claw.solution.state.q[0, :]
                                       + _rng.normal(0.0, ic_noise, h_warmup.shape))
    claw.run()

    h_list, u_list, t_list = [], [], []
    for frame in claw.frames:
        if frame.t >= 3600.0:
            t_shifted = frame.t - 3600.0
            t_list.append(t_shifted)

            h = frame.state.q[0, :]
            h_list.append(h)
            hu = frame.state.q[1, :]
            u = np.zeros_like(h)
            mask = h > 1e-3
            u[mask] = hu[mask] / h[mask]
            u_list.append(u)

    solution = {
        'x': x_coords,
        't': np.array(t_list),
        'h': np.array(h_list),
        'u': np.array(u_list)
    }
    if solution_path is not None:
        os.makedirs(os.path.dirname(solution_path) or '.', exist_ok=True)
        np.save(solution_path, solution)
        print(f"Saved '{solution_path}'.")

    # Restore config if changed
    if original_bumps is not None:
        config.MANNING_BUMPS = original_bumps
    ACTIVE_MANNING_PROFILE = original_profile
    ACTIVE_QIN_FUNC = original_qin

    return solution

def _run_same_rule(manning_profile, ic_field, output_dir, main_num_output_times,
                   num_cells, bc_state_func, main_tfinal, t_shift,
                   write_output=True):
    """同规则臂前向（2026-11-25）：与 FR 的时间窗一致。

    - 无 warm-up：FR 的 t=0 状态就是背景场 OI 初值（ic_field），不存在"完美
      spin-up"；
    - 无窗前空转：主循环时钟 = 观测窗时钟 [0, main_tfinal]（同规则臂传 7200），
      t=0 即观测窗起点；
    - 两端边界状态 = FR boundary_station 序列（经 setup 里的 imposed_state_*_bc）。
    """
    global IS_WARMUP, ACTIVE_MANNING_PROFILE, ACTIVE_QIN_FUNC, ACTIVE_BC_STATE_FUNC
    if ic_field is None:
        raise ValueError("bc_state_func（同规则臂）必须同时给 ic_field")
    if main_tfinal is None or t_shift is None:
        raise ValueError("bc_state_func 模式须显式给 main_tfinal 与 t_shift")

    original_profile = ACTIVE_MANNING_PROFILE
    ACTIVE_MANNING_PROFILE = manning_profile
    original_qin = ACTIVE_QIN_FUNC
    ACTIVE_QIN_FUNC = None          # 边界由 bc_state_func 施加，入流函数不参与
    original_bcs = ACTIVE_BC_STATE_FUNC
    ACTIVE_BC_STATE_FUNC = bc_state_func
    try:
        if os.path.exists(output_dir): shutil.rmtree(output_dir)
        os.makedirs(output_dir)
        print("--- Physics Simulation Setup (same-rule arm) ---")
        print(f"Base n: {config.MANNING_BASE}")
        print(f"Bumps: {config.MANNING_BUMPS}")

        print("\nStarting Main Simulation (same-rule arm, no warm-up)...")
        IS_WARMUP = False
        claw = setup(
            tfinal=float(main_tfinal),
            num_output_times=main_num_output_times,
            outdir=output_dir,
            num_cells=num_cells,
        )
        if not write_output:
            # 与主干 write_output=False 同法：Controller 仅在 output_format 非 None
            # 时写帧文件；keep_copy=True 帧仍全在内存，解 dict 不变。DA/ES 每次反演
            # 上千次前向，省掉每前向 721 个 ASCII 帧的写盘。
            claw.output_format = None
        h_ic = np.asarray(ic_field[0], dtype=float)
        hu_ic = np.asarray(ic_field[1], dtype=float)
        n_grid = claw.solution.state.q.shape[1]
        if len(h_ic) != n_grid or len(hu_ic) != n_grid:
            raise ValueError(
                f"ic_field 网格 ({len(h_ic)}/{len(hu_ic)}) 与求解网格 "
                f"({n_grid}) 不一致")
        claw.solution.state.q[0, :] = h_ic
        claw.solution.state.q[1, :] = hu_ic
        claw.run()

        x_coords = claw.solution.state.grid.x.centers
        h_list, u_list, t_list = [], [], []
        for frame in claw.frames:
            if frame.t >= t_shift:
                t_list.append(frame.t - t_shift)
                h = frame.state.q[0, :]
                h_list.append(h)
                hu = frame.state.q[1, :]
                u = np.zeros_like(h)
                mask = h > 1e-3
                u[mask] = hu[mask] / h[mask]
                u_list.append(u)

        return {
            'x': x_coords,
            't': np.array(t_list),
            'h': np.array(h_list),
            'u': np.array(u_list)
        }
    finally:
        ACTIVE_MANNING_PROFILE = original_profile
        ACTIVE_QIN_FUNC = original_qin
        ACTIVE_BC_STATE_FUNC = original_bcs


def main():
    run_simulation()

if __name__ == "__main__":
    main()
