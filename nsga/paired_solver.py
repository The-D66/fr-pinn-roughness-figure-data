import numpy as np
import os, tempfile, shutil
from contextlib import redirect_stdout, redirect_stderr
import config as proj_config
import pyclaw_solver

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
