"""Restore a saved state network and check the selected, pre-GN profile."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from models import InversePINN


def load_model(key):
    """Return the CPU network and its configuration. Inputs are x/L and t/T."""
    with np.load(ROOT/"models"/(key+".npz"), allow_pickle=False) as data:
        model = InversePINN(**json.loads(str(data["_init"])))
        model.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files
                               if not k.startswith("_")}, strict=True)
        model.eval()
    config = json.loads((ROOT/"settings"/(key+".json")).read_text())
    return model, config


@torch.no_grad()
def replay(key):
    model, config = load_model(key)
    with np.load(ROOT/"models"/(key+".npz"), allow_pickle=False) as data:
        x = data["_x"]
        expected = data["_n"]
    inputs = torch.tensor(x/10000., dtype=torch.float32)[:,None]
    h,u,q = model.forward_state(inputs, torch.zeros_like(inputs))
    assert all(torch.isfinite(t).all() for t in (h,u,q))
    if config.get("forward_truth"):
        # The parameter network is bypassed for a prescribed Gaussian profile.
        a,center,sigma = config["physics_bumps"][0]
        estimated = .03 + a*np.exp(-.5*((x-center)/sigma)**2)
    else:
        estimated = model.forward_param(inputs).flatten().numpy()
    np.testing.assert_allclose(estimated, expected, rtol=0., atol=2e-6)
    return float(np.max(np.abs(estimated-expected)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", nargs="?", default="fr_g_standard_s42")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with (ROOT/"model_index.csv").open() as f:
        keys = [row["id"] for row in csv.DictReader(f)]
    if args.id != "all":
        if args.id not in keys:
            parser.error("Use an ID in model_index.csv or all")
        keys = [args.id]
    errors = [replay(key) for key in keys]
    print(len(keys), "networks reloaded. Largest absolute difference:", max(errors))
