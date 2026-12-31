# Training records for the revised experiments

Use the run ID in [model_index.csv](../model_index.csv) to join the training records to a network, its observations and settings. [experiments.csv](../experiments.csv) includes postprocessing jobs that reuse an existing network. The four additional `mps_s9_` runs are indexed separately in the model index.

| Record | Contents |
| --- | --- |
| [index.csv](index.csv) | 246 run IDs, training modes, update counts, loss file paths, uncompressed CSV hashes and selected steps |
| [loss](loss/) | One gzip-compressed original loss CSV for each run, totaling 5,706,000 updates |
| [selection_candidates.csv](selection_candidates.csv) | All 25,800 Step B candidate scores for 215 alternating runs |
| [checkpoints.csv](checkpoints.csv) | Mapping of 1,964 saved PyTorch files to their portable parameter arrays, with file and state hashes |
| [checkpoints](checkpoints/) | State dictionaries at all 736 saved cycle boundaries and at the end of training |
| [logs.csv](logs.csv) | Index of 1,743 log and progress records, including shared and interrupted runs |
| [logs](logs/) | Four ZIP files with the redacted log contents |

## Loss and checkpoint selection

The loss files preserve each original CSV byte for byte after decompression. The loss columns vary by training mode. An empty cell indicates an unavailable diagnostic. The 215 alternating runs have 24,000 updates each, the 30 prescribed-roughness runs have 18,000 each, and the joint-training ablation has 6,000. The recorded epoch starts at zero. Add one to match the candidate step number. The 50-update warm-ups are outside these counts.

For each alternating run, the candidate schedule starts at steps 6,001, 14,001 and 22,001 with 40 candidates per cycle at intervals of 50. The score is `proxy = pde + observation`. The log also stores the TV term separately. A strict improvement sets `new_best` to 1. The derived `selected` column identifies the first minimum across all 120 candidates. The original training code retained scores for all candidates, but did not serialize a network for every evaluation. The joint-training ablation and fixed-roughness runs have no Step B selection.

## Network snapshots

Each file in `checkpoints/` contains numeric arrays that load with `allow_pickle=False`. The `_epochs` array lists completed update counts for the saved cycles. All other keys are network state names. Their first axis enumerates cycle boundaries in order, followed by the final state. The journal below explains how the archived files map to network states.

| Source file in each training run | Snapshot name | Storage |
| --- | --- | --- |
| `model_cycle_K.pth` and `model_epoch_N.pth` | `cycle_K` | Same tensors in both files, stored once at index K − 1 |
| `model_best_pre_gn.pth` | `selected` | [Selected models](../models/) with the network constructor arguments |
| `model_final.pth` | `final` | Last index of the corresponding checkpoint arrays |

The final and selected parameter arrays match in all 246 runs. The selected step refers to the roughness parameters restored after the alternating schedule. It does not identify a saved copy of the entire network at that update. GN, smoothing and amplitude fitting are separate postprocessing operations. The checkpoint files supply parameters and buffers for inference. They do not provide an optimizer trajectory.

The source hash is for the original PyTorch file. The state hash covers the sorted state names, array shapes and float32 bytes using the [verification script](../scripts/verify_history.py). All original cycle and epoch pairs were compared before removing duplicate arrays. Network settings and training losses are provided separately.

## Reading the records

From the repository root, run the following commands with Python assertions enabled. The first uses NumPy and the standard library. The second also loads each state with PyTorch and evaluates both heads.

```sh
python -B scripts/verify_history.py
python -B scripts/verify_history.py --models
```

For a single cycle or a loss history, run this Python example from the repository root.

```python
import csv
import gzip
import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from verify_history import load_checkpoint

run = "fr_g_standard_s42"
model, config = load_checkpoint(run, "cycle_2")
with gzip.open(f"history/loss/{run}.csv.gz", "rt", newline="") as f:
    records = list(csv.DictReader(f))
print(records[15999]["total"])
```

## Logs and progress records

The log index covers the 446 experiment IDs and four additional device-specific runs. Empty run IDs denote shared or diagnostic records. A log ID identifies a source record, not a separate training run. Look up both `archive` and `member` in [logs.csv](logs.csv). Identical contents share a member. There are 1,275 distinct payloads, including a shared empty member for 101 zero-byte files. Every indexed run has at least one nonempty record.

The `redacted` flag indicates that the distributed contents differ from the original bytes. Absolute paths and machine identifiers have been removed or replaced with placeholders. The hashes in this table refer to the distributed bytes. The logs include warnings, failed attempts and retries. Use the model index and paired input table to identify the runs used for the reported results.

```python
import csv
from pathlib import Path
from zipfile import ZipFile

root = Path("history")
with (root / "logs.csv").open(newline="") as f:
    row = next(r for r in csv.DictReader(f)
               if r["id"] == "fr_g_standard_s42" and r["stage"] == "train")
with ZipFile(root / row["archive"]) as archive:
    print(archive.read(row["member"]).decode("utf-8")[:500])
```
