"""Per-run provenance. The training directory is immutable to downstream stages."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


class _Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.log.write(s)
        return self.stream.write(s)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


@contextmanager
def stage(root, name):
    """Create-once status marker. Never reuse logs from a failed attempt."""
    root = Path(root)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    path = root / f"{name}_status.json"
    path.touch(exist_ok=False)
    started = time.monotonic()
    state = dict(
        stage=name,
        status="running",
        pid=os.getpid(),
        started=datetime.now(timezone.utc).isoformat(),
        argv=sys.argv,
    )
    write_json(path, state)
    with (root / "logs/run.log").open("a", buffering=1, encoding="utf-8") as log:
        with redirect_stdout(_Tee(sys.stdout, log)), redirect_stderr(_Tee(sys.stderr, log)):
            try:
                print(f"[{name}] {state['started']} {root}")
                yield
            except BaseException as exc:
                traceback.print_exc()
                state.update(status="failed", error=repr(exc))
                raise
            else:
                state.update(status="complete")
            finally:
                state.update(
                    finished=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic() - started
                )
                print(f"[{name}] {state['status']} ({state['seconds']:.3f} s)")
                write_json(path, state)


def manifest(trainer):
    import torch
    from obs_noise import PROTOCOL

    cfg = trainer.exp_config
    truth = Path(cfg.get("data_path", "pyclaw_solution.npy")).resolve()
    root = Path(trainer.dirs["root"])
    src = Path(__file__).resolve().parent
    try:
        git = subprocess.check_output(
            ["git", "-C", str(src), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git = "unavailable"
    record = dict(
        schema=2,
        exp_config={k: str(v) for k, v in cfg.items()},
        config=cfg,
        git_head=git,
        device=str(trainer.device),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        command=sys.argv,
        truth=str(truth),
        noise_protocol=cfg.get("noise_protocol", PROTOCOL),
        source_sha256=sources(),
    )
    if truth.is_file():
        record["truth_sha256"] = digest(truth)
        record["truth_file_sha256_16"] = record["truth_sha256"][:16]
    if not (root / "code/src/train_curriculum.py").exists():
        raise RuntimeError("Missing training code snapshot")
    import scipy

    record.update(
        scipy=scipy.__version__,
        cuda=torch.version.cuda,
        device_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(trainer.device),
    )
    write_json(root / "data/run_manifest.json", record)
    return record


def save_inputs(t):
    """Preserve the tensors actually used, plus the full SI inputs for the DA arms."""
    import config

    def array(v):
        return v.detach().cpu().numpy()

    z = dict(t.shared_inputs)
    for k in (
        "x_ic",
        "t_ic",
        "h_ic",
        "u_ic",
        "x_bc",
        "t_bc",
        "h_bc",
        "u_bc",
        "mask_h_bc",
        "mask_u_bc",
        "h_t_obs_phys",
        "q_full",
        "x_obs_val",
        "t_obs_val",
        "h_obs_val",
        "u_obs_val",
    ):
        v = getattr(t, k, None)
        if hasattr(v, "detach"):
            z["train_" + k] = array(v)
    if t.n_sensors and t.x_obs is not None and t.x_obs.numel():
        x, ts, h, u = (array(v).reshape(t.n_sensors, -1) for v in (t.x_obs, t.t_obs, t.h_obs, t.u_obs))
        z.update(
            obs_x=x[:, 0] * config.X_MAX,
            obs_t=(ts[0] * config.T_MAX).astype(float),
            obs_h=h,
            obs_u=u,
            obs_x_norm=x[:, 0],
            obs_t_norm=ts[0],
        )
    if t.q_est is not None:
        z.update(q_est=t.q_est, q_t=t.q_times_s)
    cfg = t.exp_config
    meta = dict(
        seed=cfg.get("noise_seed", t.seed),
        training_seed=t.seed,
        sigma_h=cfg.get("noise_sigma_h", 0.0),
        sigma_u=cfg.get("noise_sigma_u", 0.0),
        n_sensors=t.n_sensors,
        noise_protocol=t.record["noise_protocol"],
        truth=t.record["truth"],
        truth_sha256=t.record.get("truth_sha256"),
        ic_mode=cfg.get("ic_mode"),
        bc_mode=cfg.get("bc_mode"),
    )
    z["meta"] = np.array(json.dumps(meta, default=str))
    file = Path(t.dirs["data"]) / "observations.npz"
    np.savez(file, **z)
    t.record["observations_sha256"] = digest(file)


def save_anchor(t, best_step, best_proxy):
    """State head at completion and selected roughness head, before any postprocessing."""
    import torch

    data = Path(t.dirs["data"])
    ckpt = Path(t.dirs["checkpoints"]) / "model_best_pre_gn.pth"
    pn = t.model.param_net
    with torch.no_grad():
        n = t.model.forward_param(t.x_val_tensor).detach().cpu().numpy().reshape(-1)
    if not np.all(np.isfinite(n)):
        raise FloatingPointError("non-finite training profile")
    np.save(data / "n_pred_pre_gn.npy", n)
    torch.save(
        dict(
            model_state_dict=t.model.state_dict(),
            selected_step=best_step,
            config=json.loads(json.dumps(t.exp_config, default=str)),
        ),
        ckpt,
    )
    z = dict(x=t.x_val_np, n=n)
    for key in ("centers_buffer", "sigmas", "raw_base"):
        if hasattr(pn, key):
            z[key] = getattr(pn, key).detach().cpu().numpy()
    # Archive Fourier features and raw parameter weights without requiring Torch on the plotting host.
    fields = {
        k: v.detach().cpu().numpy()
        for k, v in t.model.state_dict().items()
        if k.startswith(("state_embedding.", "state_net.0.", "param_net."))
    }
    np.savez(data / "network_weights.npz", **fields)
    if not t.sealed:
        z["reference"] = t.n_true_val_np
    np.savez(data / "anchor.npz", **z)
    write_json(data / "metrics_pre_gn.json", profile_metrics(n, z, t.exp_config))
    t.record.update(
        selected_step=best_step,
        proxy_min=best_proxy,
        anchor_sha256=digest(data / "anchor.npz"),
        checkpoint_sha256=digest(ckpt),
        profile_sha256=digest(data / "n_pred_pre_gn.npy"),
    )


def profile_metrics(profile, anchor, cfg):
    from noise_metrics import evaluate_profile

    if "reference" not in anchor or not cfg.get("physics_bumps"):
        return {}
    amp, mu, sigma = cfg["physics_bumps"][0]
    y = evaluate_profile(profile, anchor["reference"], anchor["x"], amp, x_c=mu)
    y["pk"] = (
        (abs(y["dn_max_abs"]) / amp if y["pk_win_nopeak"] else abs(y["pk_win"] - 1)) if amp else None
    )
    y["loc"] = y["dx_center_abs_m"] if sigma == 1000 else y["dx_c_abs_m"]
    return {
        k: (
            None
            if isinstance(v, float) and not np.isfinite(v)
            else v.item()
            if isinstance(v, np.generic)
            else v
        )
        for k, v in y.items()
    }


def finish(t):
    root = Path(t.dirs["root"])
    t.record.update(finished=datetime.now(timezone.utc).isoformat(), epochs=t.global_epoch)
    write_json(root / "data/run_manifest.json", t.record)
    pre = root / "data/metrics_pre_gn.json"
    if pre.is_file():
        row = dict(
            name=t.name,
            seed=t.seed,
            noise_protocol=t.record["noise_protocol"],
            noise_seed=t.exp_config.get("noise_seed", t.seed),
            stage="pre_gn",
            selected_step=t.record.get("selected_step"),
            epochs=t.global_epoch,
            **json.loads(pre.read_text()),
        )
        with (root / "data/summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerow(row)
    files = [
        f
        for folder in ("data", "checkpoints", "figures")
        for f in (root / folder).iterdir()
        if f.is_file()
    ]
    files.extend((root / "code/src").rglob("*.py"))
    write_json(root / "artifacts.json", {str(f.relative_to(root)): digest(f) for f in sorted(files)})


def sources():
    src = Path(__file__).resolve().parent
    return {
        str(p.relative_to(src)): digest(p)
        for p in [*src.glob("*.py"), *src.glob("utils/*.py")]
        if p.name not in ("wrr_gn.py", "wrr_newton_diag.py")
    }


def verify(root):
    root = Path(root)
    if json.loads((root / "train_status.json").read_text())["status"] != "complete":
        raise ValueError("Incomplete training")
    files = json.loads((root / "artifacts.json").read_text())
    for name in (
        "data/anchor.npz",
        "data/run_manifest.json",
        "data/observations.npz",
        "data/n_pred_pre_gn.npy",
        "checkpoints/model_best_pre_gn.pth",
        "checkpoints/model_final.pth",
    ):
        if name not in files:
            raise ValueError("Missing " + name)
    for name, expected in files.items():
        if digest(root / name) != expected:
            raise ValueError("Changed " + name)
    return json.loads((root / "data/run_manifest.json").read_text())


def save_kernel(t, cycle, diag):
    h, u = t._kernel_term, t._kernel_term_u

    def arr(v):
        return v.detach().cpu().numpy()

    fields = dict(
        H=arr(h.K),
        U=arr(u.K),
        h=arr(h.r),
        u=arr(u.r),
        sh=h.sigma,
        su=u.sigma,
        n_ref=arr(h.n_ref),
        xj=diag["xj"],
        metadata=json.dumps(diag),
    )
    if h._M is not None:
        fields.update(M=h._M_np, ridge=h._ridge_lam)
    np.savez(Path(t.dirs["data"]) / f"kernel_cycle_{cycle}.npz", **fields)


def save_proxy(t, cycle, total, pde, obs, tv, selected):
    path = Path(t.dirs["data"]) / "selection_history.csv"
    header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(["cycle", "step_1based", "proxy", "pde", "observation", "tv", "new_best"])
        writer.writerow([cycle, t.global_epoch + 1, total, pde, obs, tv, int(selected)])
