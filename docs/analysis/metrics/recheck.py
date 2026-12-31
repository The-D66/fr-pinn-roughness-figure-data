"""糙率剖面、条件平滑及论文评价指标，供导出和数值核对共用。"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

X = np.linspace(0, 10000, 500)
SEEDS = (42, 43, 44, 48, 49)
METHODS = ("FR-PINN", "4D-Var", "ES-MDA", "NSGA-II")
CASES = (("flat", .02, 1000), ("standard", .05, 300),
         ("sharp", .08, 100), ("extreme", .12, 20))


def profile(path):
    y = np.load(path, allow_pickle=False).ravel().astype(float)
    assert y.shape == X.shape and np.isfinite(y).all()
    return y


def reference(center=4200, a=.05, scale=300, shape="gaussian"):
    z = (X - center) / scale
    return .03 + a * (np.exp(-.5*z**2) if shape == "gaussian" else (abs(z) <= 2))


def smooth_if_needed(y):
    d = np.abs(np.diff(y))
    if d.sum() and np.sort(d)[-(len(d)//10):].sum() / d.sum() < .73:
        return gaussian_filter1d(y, 15, mode="nearest")
    return y


def nse(t, y):
    return 1 - np.mean((t-y)**2) / np.var(t)


def metric_row(t, y, a, flat):
    x_max = X[y.argmax()]

    def location(threshold):
        xs = X[y >= .03 + .30*threshold]
        return abs((xs.mean() if flat and len(xs) else x_max) - 4200)

    def width(v):
        return np.trapezoid((v-.03).clip(0), X) / (v.max()-.03)

    peaks = find_peaks(y-.03, height=0, prominence=.05*a, width=(1.5, None))[0]
    peaks = peaks[abs(X[peaks]-4200) <= 1000]
    amplitude = ((y[peaks].max() if len(peaks) else y.max())-.03) / (t.max()-.03)
    kge = 1 - np.linalg.norm(np.array([np.corrcoef(y,t)[0,1], y.std()/t.std(), y.mean()/t.mean()])-1)
    return [nse(t,y), kge, np.mean((y-t)**2)**.5*1e3, 1-abs(amplitude-1), location(a),
            abs(x_max-4200), location(y.max()-.03), amplitude, width(y)/width(t)]
