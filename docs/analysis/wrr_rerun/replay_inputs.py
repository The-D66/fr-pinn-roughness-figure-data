"""Independently replay station noise and verify the selected pre-GN head for each training run."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

import workflow as w


@lru_cache(maxsize=37)
def stations(file, expected):
    if w.digest(file) != expected:
        raise ValueError(f"Unexpected FVM data {file}")
    data = np.load(file, allow_pickle=True).item()
    columns = [np.argmin(abs(data["x"]-i)) for i in range(1000, 10000, 1000)]
    if len(data["t"]) != 721 or len(data["x"]) != 16000:
        raise ValueError("Unexpected FVM grid")
    return dict(t=data["t"], x=data["x"][columns],
                **{k: data[k][:, [0, *columns, -1]].T for k in ("h", "u")})


def replay(run, seed, file, truth_hash, *, observations=None):
    data = stations(file, truth_hash)
    streams = []
    with np.load(observations or run / "data/observations.npz") as z:
        meta = json.loads(str(z["meta"]))
        if (meta["noise_protocol"] != "station-v2" or meta["truth_sha256"] != truth_hash
                or meta["seed"] != seed or meta["training_seed"] != seed
                or meta["n_sensors"] != 9 or meta["sigma_h"] != .003 or meta["sigma_u"] != .01):
            raise ValueError("Observation provenance mismatch")
        np.testing.assert_allclose(z["obs_t"], data["t"], rtol=2e-7, atol=1e-6)
        np.testing.assert_allclose(z["bc_t"].ravel(), data["t"], rtol=2e-7, atol=1e-6)
        np.testing.assert_allclose(z["obs_x"], data["x"], rtol=2e-7, atol=1e-6)
        for j, (key, sd) in enumerate((("h", .003), ("u", .01))):
            # Stream identifiers 0,1 denote the ends. Interior gauges have IDs 2 to 10.
            noise = np.array([
                np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2, 0, i, j)))
                .normal(0, sd, 721) for i in (0, *range(2, 11), 1)
            ], dtype="float32")
            np.testing.assert_array_equal(
                z["obs_" + key], data[key][1:-1].astype("float32") + noise[1:-1])
            np.testing.assert_array_equal(
                z["bc_" + key], (data[key][[0, -1]] + noise[[0, -1]]).T)
            streams.extend(noise)
    if len({v.tobytes() for v in streams}) != 22:
        raise ValueError("Identical station/channel streams")
    return float(np.abs(np.corrcoef(streams)-np.eye(22)).max())


def head(run, manifest):
    import torch
    file = run / "checkpoints/model_best_pre_gn.pth"
    model = torch.load(file, map_location="cpu", weights_only=True)
    if (w.digest(file) != manifest["checkpoint_sha256"]
            or model["config"] != manifest["config"]
            or model["selected_step"] != manifest["selected_step"]):
        raise ValueError("Selected checkpoint metadata changed")
    state = model["model_state_dict"]
    with np.load(run / "data/network_weights.npz") as weights:
        for name in weights.files:
            np.testing.assert_array_equal(state[name].numpy(), weights[name])
    with np.load(run / "data/anchor.npz") as anchor:
        x = anchor["x"]/10000
        n = np.load(run / "data/n_pred_pre_gn.npy")
        np.testing.assert_array_equal(n, anchor["n"])
        if n.shape != (500,) or not np.isfinite(n).all():
            raise ValueError("Invalid pre-GN profile")
    if model["config"].get("forward_truth"):
        # Fixed-roughness runs bypass the untrained parameter network.
        cfg = model["config"]
        if cfg["anomaly_type"] != "gaussian":
            raise ValueError("Unexpected forward truth")
        a, mu, sigma = cfg["physics_bumps"][0]
        fixed = .03 + a*np.exp(-.5*((x*10000-mu)/sigma)**2)
        np.testing.assert_allclose(fixed, n, rtol=0, atol=2e-7)
        return float(np.max(abs(fixed-n)))
    p = {k.removeprefix("param_net."): v.numpy().astype(float)
         for k, v in state.items() if k.startswith("param_net.")}
    if "centers_buffer" in p:
        phi = np.exp(-.5*((x[:, None]-p["centers_buffer"].ravel())/p["sigmas"])**2)
        z = (phi * p["weights"][:, None, :]).sum(axis=(0, 2)) + p["raw_base"]
    else:
        z = x[:, None]
        for layer in (0, 2):
            z = np.tanh(z @ p[f"net.{layer}.weight"].T + p[f"net.{layer}.bias"])
        z = (z @ p["net.4.weight"].T + p["net.4.bias"]).ravel()
    prediction = .03 + .22*expit(z)
    np.testing.assert_allclose(prediction, n, rtol=0, atol=2e-6)
    return float(np.max(abs(prediction-n)))


def audit(root, truth_root, partial):
    tasks, spec = w.plan()
    results = []
    for key, cfg in spec["training"].items():
        if partial:
            path = root / key / "job_status.json"
            if not path.exists() or w.read(path)["status"] != "complete":
                continue
        result = w.load_result(root, key)
        run = (root / key / result["run"]).resolve()
        meta = w.verify(run)
        truth = tasks[key]["truth"]
        if (meta["config"]["name"] != "wrr_v2_" + key
                or meta["truth_sha256"] != spec["truth_sha256"][truth]
                or meta["noise_protocol"] != "station-v2"
                or result["observations_sha256"] != meta["observations_sha256"]
                or meta["observations_sha256"] != w.digest(run / "data/observations.npz")
                or meta["profile_sha256"] != w.digest(run / "data/n_pred_pre_gn.npy")):
            raise ValueError("Invalid selected model or input for " + key)
        maximum = replay(run, cfg["seed"], truth_root / truth, meta["truth_sha256"])
        drift = head(run, meta)
        results.append(dict(id=key, seed=cfg["seed"], points=22*721, distinct=22, max_abs_r=maximum,
                            step=meta["selected_step"], head_max_abs_difference=drift,
                            profile=meta["profile_sha256"], model=meta["checkpoint_sha256"],
                            observations=meta["observations_sha256"]))
        print(key, "exact observation replay, max head difference", drift, flush=True)
    if not results or not partial and len(results) != 204:
        raise ValueError("Missing training records")
    return dict(partial=partial, jobs=len(results), observations=len(results)*22*721, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--truth-root", required=True, type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    report = audit(args.results, args.truth_root, args.partial)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        print(file=f)
