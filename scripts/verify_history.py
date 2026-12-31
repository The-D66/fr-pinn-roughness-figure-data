"""Verify the recorded training histories and optionally restore every network snapshot."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "history"


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(state):
    """Bind a state digest to the names, shapes and little-endian float32 bytes."""
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        assert value.dtype == np.dtype("<f4") and np.isfinite(value).all()
        h.update(name.encode("ascii") + b"\0" + str(value.shape).encode("ascii") + b"\0")
        h.update(value.tobytes())
    return h.hexdigest()


def states(key):
    """Yield named state dictionaries, with one entry per distinct cycle boundary."""
    with np.load(ROOT / "models" / (key + ".npz"), allow_pickle=False) as archive:
        selected = {k: archive[k] for k in archive.files if not k.startswith("_")}
    yield "selected", None, selected
    with np.load(HISTORY / "checkpoints" / (key + ".npz"), allow_pickle=False) as archive:
        epochs = archive["_epochs"].tolist()
        values = {k: archive[k] for k in archive.files if k != "_epochs"}
    assert set(values) == set(selected)
    for name, a in values.items():
        assert a.shape == (len(epochs) + 1, *selected[name].shape), (key, name)
    for i, epoch in enumerate(epochs):
        yield f"cycle_{i + 1}", epoch, {name: a[i] for name, a in values.items()}
    yield "final", None, {name: a[-1] for name, a in values.items()}


def restore(model, state):
    import torch

    model.load_state_dict({name: torch.from_numpy(np.asarray(a)) for name, a in state.items()}, strict=True)
    model.eval()


def load_checkpoint(key, snapshot):
    """Return the CPU network and configuration at a named snapshot."""
    from reload_model import load_model

    if key not in {r["id"] for r in rows(HISTORY / "index.csv")}:
        raise ValueError(f"Unknown run {key}")
    for label, _, tensors in states(key):
        if label == snapshot:
            model, config = load_model(key)
            restore(model, tensors)
            return model, config
    raise ValueError(f"No {snapshot} in {key}")


def verify_checkpoints(models, run_torch):
    by_run = defaultdict(dict)
    for row in rows(HISTORY / "checkpoints.csv"):
        key, filename = row["id"], row["source_file"]
        assert filename not in by_run[key]
        by_run[key][filename] = row
    assert set(models) == set(by_run)
    if run_torch:
        import torch
        from reload_model import load_model

        torch.set_num_threads(1)
    count = 0
    for key, records in by_run.items():
        if run_torch:
            model, _ = load_model(key)
        assert records["model_best_pre_gn.pth"]["source_sha256"] == models[key]["original_checkpoint_sha256"]
        epochs = []
        for label, step, state in states(key):
            if step is not None:
                names = [f"model_{label}.pth", f"model_epoch_{step}.pth"]
                epochs.append(step)
            else:
                names = ["model_best_pre_gn.pth" if label == "selected" else "model_final.pth"]
            digest = fingerprint(state)
            for name in names:
                record = records.pop(name)
                assert record["snapshot"] == label and int(record["tensors"]) == len(state)
                assert record["state_sha256"] == digest, (key, name)
                if step is not None:
                    assert int(record["epoch"]) == step and int(record["cycle"]) == len(epochs)
                count += 1
            if run_torch:
                restore(model, state)
                x = torch.linspace(0, 1, 7).reshape(-1, 1)
                with torch.no_grad():
                    assert all(torch.isfinite(a).all() for a in model.forward_state(x, x))
                    assert torch.isfinite(model.forward_param(x)).all()
        expected = [6000, 12000, 18000] if models[key]["mode"] == "fixed" else (
            [8000, 16000, 24000] if models[key]["selected_step"] else [6000])
        assert epochs == expected and not records, key
    print(f"Matched {count} checkpoint records for {len(models)} networks.")
    if run_torch:
        print("Restored every cycle, selected and final state with PyTorch.")


def verify_histories(models):
    records = rows(HISTORY / "index.csv")
    assert len(records) == len(models) and {r["id"] for r in records} == set(models)
    candidates = defaultdict(list)
    for r in rows(HISTORY / "selection_candidates.csv"):
        candidates[r["id"]].append(r)
    assert set(candidates) == {k for k, m in models.items() if m["selected_step"]}
    total = 0
    for row in records:
        key = row["id"]
        assert row["mode"] == models[key]["mode"]
        assert row["selected_step"] == models[key]["selected_step"]
        steps = int(row["updates"])
        assert steps == (18000 if row["mode"] == "fixed" else 24000 if row["selected_step"] else 6000)
        data = gzip.decompress((HISTORY / row["loss"]).read_bytes())
        assert sha(data) == row["csv_sha256"], key
        if key == "fr_g_standard_s42":
            assert data == (ROOT / "data/inverse_loss_history.csv").read_bytes()
        header, *lines = data.splitlines()
        assert header.startswith(b"step,epoch,total,") and len(lines) == steps, key
        for i, line in enumerate(lines):
            label = b"Joint" if steps == 6000 else (
                b"Step A" if steps == 18000 or i % 8000 < 6000 else b"Step B")
            assert line.startswith(label + b"," + str(i).encode() + b","), (key, i)
        total += steps
        history = candidates.get(key, [])
        assert len(history) == int(row["candidates"]) == (120 if row["selected_step"] else 0)
        best, selected = float("inf"), None
        for i, r in enumerate(history):
            step = 6001 + 8000 * (i // 40) + 50 * (i % 40)
            score = float(r["proxy"])
            assert int(r["step_1based"]) == step and int(r["cycle"]) == i // 40 + 1
            assert np.isfinite(score) and score == float(r["pde"]) + float(r["observation"])
            assert int(r["new_best"]) == int(score < best)
            assert int(r["selected"]) == int(str(step) == row["selected_step"])
            if score < best:
                best, selected = score, step
        if history:
            assert selected == int(row["selected_step"]), key
    print(f"Verified {total:,} updates and {sum(map(len, candidates.values())):,} candidate scores.")


def verify_logs(models):
    runs = {r["id"] for r in rows(ROOT / "experiments.csv")} | models.keys()
    records = rows(HISTORY / "logs.csv")
    assert {r["id"] for r in records if r["id"] and int(r["bytes"])} == runs
    assert {r["id"] for r in records if r["stage"] == "train"} == set(models)
    by_archive = defaultdict(dict)
    for row in records:
        members = by_archive[row["archive"]]
        signature = (row["sha256"], int(row["bytes"]))
        assert members.setdefault(row["member"], signature) == signature
    assert set(by_archive) == {"logs/" + p.name for p in (HISTORY / "logs").glob("*.zip")}
    for name, members in by_archive.items():
        with ZipFile(HISTORY / name) as z:
            assert set(z.namelist()) == set(members) and len(z.namelist()) == len(members)
            for member, info in members.items():
                data = z.read(member)
                assert (sha(data), len(data)) == info
                if member.endswith(".json"):
                    assert not {"host", "pid"}.intersection(json.loads(data))
    print(f"Verified {len(records)} log records covering {len(runs)} run IDs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true", help="Load every snapshot with PyTorch")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    index = {r["id"]: r for r in rows(ROOT / "model_index.csv")}
    verify_histories(index)
    verify_checkpoints(index, args.models)
    verify_logs(index)
