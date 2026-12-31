"""Regenerate the setup (Figure 2) and prescribed profiles (Figure 5)."""
from pathlib import Path
import sys
import argparse
import numpy as np
import os
os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"docs/analysis/wrr_figs"),str(ROOT/"src"),str(ROOT/"plot")]
import make_fig_wrr02_setup as setup_plot
import make_fig_wrr05_anomalies as anomalies


def verify_profiles():
    # Use the archived reference column instead of the legacy training folders.
    for family, shape in (("g",anomalies.gaussian), ("s",anomalies.square)):
        for name, a, sigma, _, _ in anomalies.CASES:
            file = ROOT/"profiles"/f"fr_{family}_{name.lower()}_s42.csv"
            z = np.genfromtxt(file,names=True,delimiter=",")
            reference = anomalies.N_BASE + shape(z["x_m"],a,sigma)
            np.testing.assert_allclose(reference,z["truth"],rtol=0,atol=2e-7)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    out=ap.parse_args().out.resolve()
    out.mkdir(exist_ok=False,parents=True)
    setup_plot.OUTDIR = anomalies.OUTDIR = str(out)
    anomalies.cross_check = verify_profiles
    setup_plot.main()
    anomalies.main()
