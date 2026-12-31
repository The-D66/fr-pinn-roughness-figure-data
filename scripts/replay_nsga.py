"""Run PyClaw once per selected NSGA-II solution and compare all 11 gauge series."""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nsga"))
import nsga_paired as search


def replay(key, front, hydraulics):
    search.setup(key)
    idx = int(front["knee_idx"])
    x = front["front_X"][idx]
    np.testing.assert_array_equal(x, front["knee_n"][-1])
    np.testing.assert_array_equal(front["x_ctrl"], search.X_CTRL)
    h, u = search.forward(x)
    err = []
    scores = []
    np.testing.assert_array_equal(search.si["times"], hydraulics["t"])
    np.testing.assert_array_equal(search.si["model_locs"], hydraulics["locs"])
    for k, prediction, sigma in (("h", h, 0.003), ("u", u, 0.010)):
        assert prediction.shape == (721, 11)
        assert np.isfinite(prediction).all()
        np.testing.assert_allclose(prediction, hydraulics[k], rtol=0, atol=1e-8)
        err.append(float(np.max(np.abs(prediction - hydraulics[k]))))
        scores.append(np.sqrt(np.mean((prediction - search.si[k + "_obs"])**2)) / sigma)
    np.testing.assert_allclose(scores, front["front_F"][idx], rtol=1e-7, atol=1e-8)
    return err


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["all", *sorted(search.TASKS)])
    args = parser.parse_args()
    cases = sorted(search.TASKS) if args.case == "all" else [args.case]
    diffs = []
    with np.load(ROOT / "data/nsga_history.npz", allow_pickle=False) as hist:
        for key in cases:
            fields = ("knee_idx", "front_X", "front_F", "knee_n", "x_ctrl")
            front = {k: hist[key + "_" + k] for k in fields}
            with np.load(ROOT / "data/nsga_hydraulics" / (key + ".npz"), allow_pickle=False) as sim:
                diffs.append(replay(key, front, sim))
    print("Replayed", len(cases), "selected NSGA-II solutions.")
    print("Maximum absolute difference in h (m) and u (m/s)", np.max(diffs, axis=0))


if __name__ == "__main__":
    main()
