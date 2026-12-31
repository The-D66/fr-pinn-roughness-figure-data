"""Replay all noisy gauge series and the matched initial and boundary targets."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def verify_noise(record, ref):
    with np.load(ROOT/record, allow_pickle=False) as archive:
        m = json.loads(str(archive["meta"]))
        sha = m["truth_sha256"]
        assert m["noise_protocol"] == "station-v2"
        levels={"high":(.010,.030),"n20":(.020,.040),"n50":(.050,.050)}.get(
            Path(record).stem.split("_",1)[0], (.003,.010))
        assert (m["sigma_h"],m["sigma_u"]) == levels
        assert m["training_seed"] == m["seed"]
        np.testing.assert_allclose(archive["obs_t"],ref[sha+"_t"],rtol=2e-7,atol=1e-6)
        np.testing.assert_allclose(archive["obs_x"],ref[sha+"_x"][1:-1],rtol=2e-7,atol=1e-6)
        streams = []
        for j,(key,sd) in enumerate(zip(("h","u"),levels)):
            noise = np.array([np.random.default_rng(np.random.SeedSequence(
                m["seed"], spawn_key=(2,0,i,j))).normal(0.,sd,721)
                for i in (0,*range(2,11),1)],dtype="float32")
            true = ref[sha+"_"+key]
            np.testing.assert_array_equal(archive["obs_"+key],true[1:-1].astype("float32")+noise[1:-1])
            np.testing.assert_array_equal(archive["bc_"+key],(true[[0,-1]]+noise[[0,-1]]).T)
            streams.extend(noise)
        assert len({v.tobytes() for v in streams}) == 22
        return int(m["seed"])


def main():
    with np.load(ROOT/"reference_gauges.npz", allow_pickle=False) as f:
        ref = dict(f)
    runs = rows("model_index.csv")
    records = {r["observations"] for r in runs}
    seeds = {file:verify_noise(file, ref) for file in sorted(records)}
    for r in runs:
        assert seeds[r["observations"]] == int(r["seed"])
    matched = rows("paired_inputs.csv")
    assert len(set((r["case"], r["seed"]) for r in matched)) == len(matched) == 40
    for row in matched:
        digest = hashlib.sha256((ROOT/row["input"]).read_bytes()).hexdigest()
        assert digest == row["distributed_record_sha256"]
        assert seeds[row["input"]] == int(row["seed"])
        for method in ("es","var"):
            cfg=json.loads((ROOT/"settings"/(row[method]+".json")).read_text())
            assert cfg["da_inputs_npz"]==row["input"] and cfg["seed"]==int(row["seed"])
        with np.load(ROOT/row["input"], allow_pickle=False) as fr, np.load(
                  ROOT/"nsga/inputs"/(row["nsga"]+".npz"),allow_pickle=False) as nsga:
            assert str(fr["archive_digest"]) == row["original_record_sha256"]
            for k in fr.files:
                np.testing.assert_array_equal(fr[k],nsga[k])
            for k in ("ic_x","ic_h","ic_u","ic_hu"):
                assert len(fr[k])==2000 and np.all(np.isfinite(fr[k]))
    print(len(records),"distinct input files for",len(runs),"model runs.")
    print(len(matched),"benchmark sets verified. Each uses 22 independent series of length 721.")


if __name__ == "__main__":
    main()
