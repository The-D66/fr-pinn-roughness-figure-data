import os
import sys
import numpy as np
from scipy.optimize import fsolve

# 确保能导入项目中的 config
src_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'src')
)
sys.path.insert(0, src_path)
import config  # noqa: E402


def _run_simulation(nx, pert_idx=None, delta_n=0.0, tfinal=5000.0):
    """
    运行稳态一维浅水流动模拟。
    如果提供了 pert_idx，则在对应的单元格上对 Manning's n 加上扰动量 delta_n。
    """
    from clawpack import pyclaw, riemann

    try:
        rs = riemann.shallow_roe_with_efix_1D
    except ImportError:
        from clawpack.riemann.shallow_1D_py import shallow_hll_1D as rs

    solver = pyclaw.ClawSolver1D(rs)
    solver.kernel_language = 'Fortran' if 'roe' in rs.__name__ else 'Python'

    # 自定义边界条件：上游恒定流量，下游恒定水深
    solver.bc_lower[0] = pyclaw.BC.custom
    solver.bc_upper[0] = pyclaw.BC.custom

    def inflow_bc(state, dim, t, qbc, auxbc, num_ghost):
        B = state.problem_data['width']
        Q_in = 20.0
        h_interior = qbc[0, num_ghost]
        for i in range(num_ghost):
            idx = num_ghost - 1 - i
            qbc[0, idx] = h_interior
            qbc[1, idx] = Q_in / B

    def outflow_bc(state, dim, t, qbc, auxbc, num_ghost):
        h_normal = state.problem_data['h_normal']
        qbc[0, -num_ghost:] = h_normal
        hu_last = qbc[1, -num_ghost-1]
        qbc[1, -num_ghost:] = hu_last

    solver.user_bc_lower = inflow_bc
    solver.user_bc_upper = outflow_bc

    # 物理控制方程的摩擦阻力和底坡源项
    def step_source(solver, state, dt):
        h = state.q[0, :]
        hu = state.q[1, :]

        g = state.problem_data['grav']
        S0 = state.problem_data['slope']

        # 基础 Manning's n 分布（包括可能的 Gaussian 异常）
        x_centers = state.grid.x.centers
        n_vals = np.full_like(x_centers, config.MANNING_BASE)
        for amp, mu, sigma in config.MANNING_BUMPS:
            n_vals += amp * np.exp(-((x_centers - mu)**2) / (2 * sigma**2))

        # 施加局部微扰
        if pert_idx is not None:
            n_vals[pert_idx] += delta_n

        u = np.zeros_like(h)
        mask = h > 1e-3
        u[mask] = hu[mask] / h[mask]

        Sf = (n_vals**2) * u * np.abs(u) / (np.power(h, 4.0/3.0) + 1e-6)
        source_mom = g * h * (S0 - Sf)
        state.q[1, :] += dt * source_mom

    solver.step_source = step_source
    solver.source_split = 1

    x = np.linspace(config.X_MIN, config.X_MAX, nx)
    domain = pyclaw.Domain((x[0],), (x[-1],), (nx,))
    state = pyclaw.State(domain, 2)
    state.problem_data['grav'] = config.GRAVITY
    state.problem_data['slope'] = config.SLOPE
    state.problem_data['width'] = config.WIDTH

    # 求解正常流速和水深作为初始条件
    def calculate_normal_depth(Q, n_base, S0, B):
        def error_func(h):
            A = B * h
            P = B + 2 * h
            Q_calc = (1.0 / n_base) * A * (((A / P))**(2.0/3.0)) * (S0**0.5)
            return Q_calc - Q
        return fsolve(error_func, 1.0)[0]

    h_normal = calculate_normal_depth(
        20.0, config.MANNING_BASE, config.SLOPE, config.WIDTH
    )
    u_normal = 20.0 / (config.WIDTH * h_normal)

    state.problem_data['h_normal'] = h_normal
    state.q[0, :] = h_normal
    state.q[1, :] = h_normal * u_normal

    claw = pyclaw.Controller()
    claw.tfinal = tfinal
    claw.solution = pyclaw.Solution(state, domain)
    claw.solver = solver
    claw.num_output_times = 1
    claw.verbosity = 0
    claw.keep_copy = True
    claw.run()

    return claw.frames[-1].q[0, :].copy(), x


def compute_numerical_kernel(nx, x_s, x_p, delta_n=1e-4):
    """
    通过对每个 x_p 处的 Manning's n 施加 delta_n 的局部微扰，使用前向求解器（Roe/HLL）
    计算数值敏感性核矩阵（尺寸为 [len(x_s), len(x_p)]）。

    参数:
        nx: 空间网格分辨率。
        x_s: 传感器位置列表（或一维数组）。
        x_p: 扰动发生的位置列表（或一维数组）。
        delta_n: 扰动幅值。
    """
    if not isinstance(nx, (int, np.integer)) or nx <= 0:
        raise ValueError("nx must be a positive integer")
    if not np.isfinite(delta_n) or delta_n <= 0:
        raise ValueError("delta_n must be finite and positive")

    x_s = np.asarray(x_s, dtype=float)
    x_p = np.asarray(x_p, dtype=float)
    if x_s.ndim != 1 or x_p.ndim != 1 or x_s.size == 0 or x_p.size == 0:
        raise ValueError("x_s and x_p must be non-empty one-dimensional arrays")
    if not np.all(np.isfinite(x_s)) or not np.all(np.isfinite(x_p)):
        raise ValueError("x_s and x_p must contain only finite values")

    # 1. 运行未扰动的基准流场模拟，模拟时间 5000s 以保证完全到达稳态
    h_base, x_grid = _run_simulation(nx, tfinal=5000.0)

    dx = (config.X_MAX - config.X_MIN) / nx

    NS = len(x_s)
    NP = len(x_p)
    K_num = np.zeros((NS, NP))

    # 2. 对每个 x_p 位置施加局部微扰，并计算水深变化
    for j in range(NP):
        # 寻得与 x_p[j] 最近的网格中心点索引
        pert_idx = np.argmin(np.abs(x_grid - x_p[j]))

        # 运行微扰后的稳态场
        h_pert, _ = _run_simulation(
            nx, pert_idx=pert_idx, delta_n=delta_n, tfinal=5000.0
        )

        # 敏感性除以 (delta_n * dx)，将其缩放到连续敏感性核尺度
        sens_grid = (h_pert - h_base) / (delta_n * dx)

        # 插值到传感器对应的坐标处
        K_num[:, j] = np.interp(x_s, x_grid, sens_grid)

    return K_num


def compute_analytical_kernel(x_s, x_p, flow_params):
    """
    使用一维渐变流回水理论计算解析敏感性核矩阵（尺寸为 [len(x_s), len(x_p)]）。
    支持 'uniform'（线性化均匀流公式）和 'exact'（精确 ODE 积分方法）两种模式。

    参数:
        x_s: 传感器位置一维数组。
        x_p: 扰动位置一维数组。
        flow_params: 物理流场参数字典，包含:
            'mode': 运行模式，可选 'uniform' 或 'exact'，默认为 'exact'
            'Q': 流量
            'n0': 基础粗糙度
            'S0': 底坡
            'B': 渠道宽度
            'g': 重力加速度
            'manning_bumps': （可选）Gaussian 异常分布，默认读取 config.MANNING_BUMPS
    """
    if not isinstance(flow_params, dict):
        raise TypeError("flow_params must be a dictionary")

    x_s = np.asarray(x_s, dtype=float)
    x_p = np.asarray(x_p, dtype=float)
    if x_s.ndim != 1 or x_p.ndim != 1 or x_s.size == 0 or x_p.size == 0:
        raise ValueError("x_s and x_p must be non-empty one-dimensional arrays")
    if not np.all(np.isfinite(x_s)) or not np.all(np.isfinite(x_p)):
        raise ValueError("x_s and x_p must contain only finite values")

    mode = flow_params.get('mode', 'uniform')
    Q = flow_params.get('Q')
    n0 = flow_params.get('n0', flow_params.get('manning_n', config.MANNING_BASE))
    S0 = flow_params.get('S0', flow_params.get('slope', config.SLOPE))
    B = flow_params.get('B', flow_params.get('width', config.WIDTH))
    g = flow_params.get('g', flow_params.get('gravity', config.GRAVITY))
    initial_depth = flow_params.get('initial_depth')

    physical_values = (Q, n0, S0, B, g)
    if any(value is None or not np.isfinite(value) or value <= 0 for value in physical_values):
        raise ValueError("Q, n0, slope, width, and gravity must be finite and positive")
    if initial_depth is not None and (
        not np.isfinite(initial_depth) or initial_depth <= 0
    ):
        raise ValueError("initial_depth must be finite and positive")
    if mode not in {'uniform', 'exact'}:
        raise ValueError("mode must be 'uniform' or 'exact'")

    NS = len(x_s)
    NP = len(x_p)

    if mode == 'uniform':
        def error_func(h):
            Q_calc = (1.0 / n0) * B * (h**(5.0/3.0)) * (S0**0.5)
            return Q_calc - Q
        h_n = fsolve(error_func, initial_depth or 1.0)[0]
        u_n = Q / (B * h_n)

        Fr2 = (u_n**2) / (g * h_n)
        lam = (10.0 / 3.0) * S0 / (h_n * (1.0 - Fr2))
        C = 2.0 * S0 / (n0 * (1.0 - Fr2))

        K = np.zeros((NS, NP))
        # 移除了 dx_p 乘子，使其成为标准的连续核（以匹配经 dx 缩放的数值核）
        for i in range(NS):
            for j in range(NP):
                if x_p[j] >= x_s[i]:
                    K[i, j] = C * np.exp(-lam * (x_p[j] - x_s[i]))
                else:
                    K[i, j] = 0.0
        return K

    elif mode == 'exact':
        # 基于回水曲线 ODE 积分的精确核计算
        def error_func(h):
            A = B * h
            P = B + 2 * h
            Q_calc = (1.0 / n0) * A * (((A / P))**(2.0/3.0)) * (S0**0.5)
            return Q_calc - Q
        h_n = fsolve(error_func, initial_depth or 1.0)[0]

        # 构建统一且排序的高分辨率格网
        x_all = np.unique(np.concatenate([x_s, x_p]))
        x_all_sorted = np.sort(x_all)

        # 计算空间上分布的粗糙度值
        n_profile = flow_params.get('n_profile')
        if n_profile is not None:
            n_vals = np.asarray(n_profile(x_all_sorted), dtype=float)
            if n_vals.shape != x_all_sorted.shape:
                raise ValueError("n_profile must return one value per coordinate")
            if not np.all(np.isfinite(n_vals)) or np.any(n_vals <= 0):
                raise ValueError("n_profile must return finite positive values")
        else:
            n_vals = np.full_like(x_all_sorted, n0)
            bumps = flow_params.get(
                'manning_bumps', getattr(config, 'MANNING_BUMPS', [])
            )
            for amp, mu, sigma in bumps:
                n_vals += amp * np.exp(-((x_all_sorted - mu)**2) / (2 * sigma**2))

        # 反向空间积分，求解稳态 water profile h(x)
        h_profile = np.zeros_like(x_all_sorted)
        h_profile[-1] = h_n

        for idx in range(len(x_all_sorted)-2, -1, -1):
            dx = x_all_sorted[idx+1] - x_all_sorted[idx]
            h_curr = h_profile[idx+1]
            n_curr = n_vals[idx+1]

            def get_dhdx(h, n):
                u = Q / (B * h)
                Sf = (n**2 * u**2) / (h**(4.0/3.0))
                Fr2 = (u**2) / (g * h)
                return (S0 - Sf) / (1.0 - Fr2 + 1e-8)

            k1 = get_dhdx(h_curr, n_curr)
            h_pred = h_curr - dx * k1
            k2 = get_dhdx(h_pred, n_vals[idx])
            h_profile[idx] = h_curr - 0.5 * dx * (k1 + k2)

        # 插值获得对应的水深和粗糙度
        h_p = np.interp(x_p, x_all_sorted, h_profile)
        n_p = np.interp(x_p, x_all_sorted, n_vals)

        # 计算扰动位置上的偏导数和积分核参数
        u_p = Q / (B * h_p)
        Sf_p = (n_p**2 * u_p**2) / (h_p**(4.0/3.0))
        Fr2_p = (u_p**2) / (g * h_p)

        gamma_p = -2.0 * Sf_p / (n_p * (1.0 - Fr2_p))

        # 在统一排序格网计算 P(x) 的积分
        u_all = Q / (B * h_profile)
        Sf_all = (n_vals**2 * u_all**2) / (h_profile**(4.0/3.0))
        Fr2_all = (u_all**2) / (g * h_profile)
        term1_all = (10.0/3.0) * Sf_all / (h_profile * (1.0 - Fr2_all))
        term2_all = (S0 - Sf_all) * (3.0 * Fr2_all) / (
            h_profile * (1.0 - Fr2_all)**2
        )
        P_all = term1_all - term2_all

        Int_P_all = np.zeros_like(x_all_sorted)
        Int_P_all[1:] = np.cumsum(
            0.5 * (P_all[:-1] + P_all[1:]) * np.diff(x_all_sorted)
        )

        K = np.zeros((NS, NP))
        # 移除了 dx_p 乘子，使其成为标准的连续核（以匹配经 dx 缩放的数值核）
        for i in range(NS):
            for j in range(NP):
                if x_p[j] >= x_s[i]:
                    idx_s = np.argmin(np.abs(x_all_sorted - x_s[i]))
                    idx_p = np.argmin(np.abs(x_all_sorted - x_p[j]))
                    val_integral = Int_P_all[idx_p] - Int_P_all[idx_s]

                    K[i, j] = -gamma_p[j] * np.exp(-val_integral)
                else:
                    K[i, j] = 0.0
        return K
