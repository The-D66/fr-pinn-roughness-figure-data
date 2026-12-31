"""Prepare the reference sections in Figure 3 from the two archived full FVM runs."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


def load(path, checksum):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for part in iter(lambda: f.read(2**20), b""):
            digest.update(part)
    if digest.hexdigest() != checksum:
        raise ValueError(f"Unexpected FVM solution: {path}")
    return np.load(path, allow_pickle=True).item()


def prepare(standard, null, dense, output):
    pos = load(standard, "16a9ac87f27e9513e330be9cc622323e2a23512230484ee303986eb5334f8d44")
    neg = load(null, "2347eeb1c10985ddd89c8edc9019ced4f98496621908f123b18bb7cfe8e98625")
    for coord in ("x", "t"):
        np.testing.assert_array_equal(pos[coord], neg[coord])
    np.testing.assert_allclose(pos["t"], np.arange(721)*10.)
    np.testing.assert_allclose(pos["x"], (np.arange(16000)+.5)*.625)
    with np.load(dense) as data:
        for coord in ("x", "t"):
            np.testing.assert_array_equal(data[coord], pos[coord][::2])
        for v in ("h", "u"):
            np.testing.assert_allclose(data[v + "_ref"], pos[v][::2, ::2], rtol=1.e-7, atol=1.e-7)
    times = np.array([180, 360, 540])
    km = np.arange(11)
    stations = np.array([np.argmin(np.abs(pos["x"] - gauge*1000.)) for gauge in km])
    out = dict(x=pos["x"], t=pos["t"][times], gauge_km=km,
               gauge_cell=stations, gauge_x=pos["x"][stations])
    for label, flow in (("standard", pos), ("background", neg)):
        assert flow["h"].shape == flow["u"].shape == (721, 16000)
        for v in ("h", "u"):
            out[label + "_" + v] = flow[v][times]
    delta = (pos["h"] - neg["h"])[360:, stations].mean(axis=0)
    out["last_hour_delta_h"] = delta
    print("Last-hour mean changes in depth at 11 gauges (mm)", np.round(1000*delta, 3))
    np.savez_compressed(output, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("standard", "null", "dense", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    prepare(**vars(args))
