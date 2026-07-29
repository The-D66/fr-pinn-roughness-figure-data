#!/usr/bin/env python3
import argparse, os, shutil, sys, tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    src = Path(args.source_repo).resolve() / "src"
    if not (src / "pyclaw_solver.py").is_file():
        print("cannot find pyclaw_solver.py under %s" % src, file=sys.stderr)
        sys.exit(1)

    sys.path.insert(0, str(src))
    import pyclaw_solver

    pyclaw_solver.ANOMALY_TYPE = "gaussian"
    bumps = [(0.05, 4200.0, 300.0)]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        old_cwd = os.getcwd()
        os.chdir(tmp)
        try:
            print("running pyclaw simulation for gaussian bump (A=0.05, mu=4200m, sigma=300m) ...")
            pyclaw_solver.run_simulation(override_bumps=bumps)
            shutil.copy2("pyclaw_solution.npy", str(out))
        finally:
            os.chdir(old_cwd)


if __name__ == "__main__":
    main()
