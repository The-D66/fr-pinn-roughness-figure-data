"""
噪声扫描统一指标：NSE / RMSE / KGE / |Δn_max| / |Δx_c| + 检测指标（命中/虚警）。

诊断指标约定：
- 500 点全域网格 [0, 10 km]；
- |Δx_c| 采用 |argmax n̂ − x_c|（x_c = 4200 m 定义中心）；
- 真实支撑 support 由真值场自适应确定：n_true > n_base + 0.1·A 的区间；
- 命中（detection）：预测峰值落在支撑内且幅值达到 n_base + 0.5·A；
- 虚警（false alarm）：支撑之外存在高度 ≥ n_base + 0.5·A 的局部极大；
- 方形平台真值 argmax 病态 → 另报 argmax_in_support。
"""
import numpy as np
from scipy.signal import find_peaks

N_BASE = 0.03


def wasserstein_1(n_pred, n_true, x, x_lo=None, x_hi=None):
    """W1 距离（米）：把 (n - n_b) 规度为质量分布后的一阶 Wasserstein 距离。

    修复：改用 scipy.stats.wasserstein_distance（稳定的一维 EMD 实现，
    此前 np.interp 对非严格递增 CDF 数值不稳定、不可复现）。
    可选 x_lo/x_hi：只在 [x_lo, x_hi] 上计 active-region W1。
    """
    from scipy.stats import wasserstein_distance
    x = np.asarray(x, dtype=float).ravel()
    p = np.clip(np.asarray(n_pred, dtype=float).ravel() - N_BASE, 0, None)
    t = np.clip(np.asarray(n_true, dtype=float).ravel() - N_BASE, 0, None)
    if x_lo is not None or x_hi is not None:
        m = (x >= (x_lo if x_lo is not None else x.min())) & \
            (x <= (x_hi if x_hi is not None else x.max()))
        x, p, t = x[m], p[m], t[m]
    if p.sum() <= 1e-15 or t.sum() <= 1e-15:
        return float('nan')
    return float(wasserstein_distance(x, x, p, t))


def support_iou(n_pred, n_true, x, amplitude):
    """支撑 IoU（pointwise，修复）：预测/真值主动格点（> n_b+0.3A）
    集合的交并比，[0,1]——对碎片化预测比区间 hull 更严格。"""
    pm = n_pred >= N_BASE + 0.3 * amplitude
    tm = n_true >= N_BASE + 0.3 * amplitude
    inter = np.sum(pm & tm)
    union = np.sum(pm | tm)
    return float(inter / union) if union > 0 else 1.0


def nse(pred, truth):
    denom = np.sum((truth - np.mean(truth)) ** 2)
    if denom <= 1e-12:
        return float('nan')
    return float(1.0 - np.sum((pred - truth) ** 2) / denom)


def rmse(pred, truth):
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def kge(pred, truth):
    """Kling–Gupta efficiency (Gupta et al., 2009)."""
    r = np.corrcoef(pred, truth)[0, 1]
    alpha = np.std(pred) / max(np.std(truth), 1e-12)
    beta = np.mean(pred) / max(np.mean(truth), 1e-12)
    return float(1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def anomaly_support(truth, x, amplitude):
    mask = truth > N_BASE + 0.1 * amplitude
    if not np.any(mask):
        return x.min(), x.max()
    return float(x[mask].min()), float(x[mask].max())


def evaluate_profile(n_pred, n_true, x, amplitude, x_c=4200.0):
    """对单个 (case, method) 的 n 场输出全指标字典。

    检测：在支撑内存在高度 ≥ n_b+0.5A 且 prominence ≥ 0.1A
    的局部峰（或支撑内全局最大值达标）即命中——避免"支撑外伪峰更高"造成的
    假阴性；prominence 抑制 RBF 数值涟漪造成的虚假虚警。
    定位：|Δx_c| 用式(24) argmax 口径（对平台型真值病态，另行给出
    argmax_in_support 标记与主动区中心 loc_center——对 Gaussian/平台都稳健）。
    """
    n_pred = np.asarray(n_pred, dtype=float).ravel()
    n_true = np.asarray(n_true, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()

    peak_true = float(np.max(n_true))
    peak_pred = float(np.max(n_pred))

    # pk_win：固定监测窗内、经
    # prominence/宽度过滤的合格局部峰的**归一化捕获率**
    #   pk_win = (合格峰高 - n_b) / (peak_true - n_b)
    # 无合格峰 → 0 并置 pk_win_nopeak=True（不得退回窗口最大值——该退路可被
    # 窗内单格尖峰/单调斜坡刷分，探针复现）
    win_lo, win_hi = 3200.0, 5200.0
    in_win = (x >= win_lo) & (x <= win_hi)
    _win_peaks, _ = find_peaks(
        n_pred - N_BASE, height=0.0, prominence=0.05 * amplitude, width=(1.5, None)
    )
    _win_peaks = [k for k in _win_peaks if in_win[k]]
    _pk_win_nopeak = len(_win_peaks) == 0
    if _win_peaks:
        pk_win_val = float(
            (np.max(n_pred[_win_peaks]) - N_BASE) / max(peak_true - N_BASE, 1e-12))
    else:
        pk_win_val = 0.0
    argmax_pred = float(x[int(np.argmax(n_pred))])
    support_lo, support_hi = anomaly_support(n_true, x, amplitude)
    in_support = support_lo <= argmax_pred <= support_hi

    detect_threshold = N_BASE + 0.5 * amplitude
    # width>=2 样本（约 40 m）：过滤单点数值毛刺；最窄真实异常（extreme 平台
    # 80 m = 4 格）不受影响
    peaks, _ = find_peaks(
        n_pred - N_BASE, height=0.5 * amplitude,
        prominence=0.1 * amplitude, width=(1.5, None)
    )
    detected = False
    false_alarms = 0
    for p in peaks:
        if support_lo <= x[p] <= support_hi:
            detected = True
        else:
            false_alarms += 1
    # 全局最大值若在支撑内且达标，也计为命中（覆盖 find_peaks 不检端点/单调平台的情况）
    if in_support and peak_pred >= detect_threshold:
        detected = True

    # 主动区中心（阈值 n_b+0.3A 以上点的平均位置）——平台/Gaussian 皆稳健的定位量
    active = x[n_pred >= N_BASE + 0.3 * amplitude]
    loc_center = float(np.mean(active)) if len(active) else argmax_pred

    return {
        'nse': nse(n_pred, n_true),
        'rmse': rmse(n_pred, n_true),
        'kge': kge(n_pred, n_true),
        'peak_true': peak_true,
        'peak_pred': peak_pred,
    'pk_win': pk_win_val,
    'pk_win_nopeak': _pk_win_nopeak,
        'dn_max_abs': abs(peak_pred - peak_true),
        'amp_bias_rel': (peak_pred - peak_true) / max(peak_true - N_BASE, 1e-12),
        'argmax_pred_m': argmax_pred,
        'dx_c_abs_m': abs(argmax_pred - x_c),
        'argmax_in_support': in_support,
        'loc_center_m': loc_center,
        'dx_center_abs_m': abs(loc_center - x_c),
        'w1_m': wasserstein_1(n_pred, n_true, x),
        'w1_active_m': wasserstein_1(n_pred, n_true, x, x_c - 1500.0, x_c + 1500.0),
        'support_iou': support_iou(n_pred, n_true, x, amplitude),
        'support': (support_lo, support_hi),
        'detected': detected,
        'false_alarms': false_alarms,
    }
