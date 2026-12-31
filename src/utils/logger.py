import os
import shutil
import datetime
import csv
import numpy as np
import config


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def get_utc8_time():
  utc_now = datetime.datetime.now(datetime.timezone.utc)
  utc8 = datetime.timezone(datetime.timedelta(hours=8))
  return utc_now.astimezone(utc8)


def setup_output_dir(experiment_name, base_dir=None):
  """
    Sets up the output directory structure:
    outs/YYYYMMDD-HHMMSS_ExperimentName/
        ├── checkpoints/
        ├── logs/
        ├── figures/
        ├── data/
        └── code/
    """
  current_time = get_utc8_time()
  timestamp = current_time.strftime("%Y%m%d-%H%M%S")

  # Root Output Dir
  base_dir = os.path.abspath(base_dir or os.environ.get("WRR_RUN_ROOT", os.path.join(REPO_ROOT, "outs")))
  run_dir_name = f"{timestamp}_{experiment_name}"
  os.makedirs(base_dir, exist_ok=True)
  for retry in range(10000):
    name = run_dir_name if not retry else f"{timestamp}-{retry:04d}_{experiment_name}"
    run_dir = os.path.join(base_dir, name)
    try:
      os.mkdir(run_dir)
      break
    except FileExistsError:
      continue
  else:
    raise FileExistsError(run_dir)

  # Subdirectories
  dirs = {
      'root': run_dir,
      'checkpoints': os.path.join(run_dir, 'checkpoints'),
      'logs': os.path.join(run_dir, 'logs'),
      'figures': os.path.join(run_dir, 'figures'),
      'data': os.path.join(run_dir, 'data'),
      'code': os.path.join(run_dir, 'code')
  }

  for d in dirs.values():
    os.makedirs(d, exist_ok=True)

  print(f"✅ Created output directory: {run_dir}")

  # Snapshot Code
  snapshot_code(dirs['code'])

  return dirs


def snapshot_code(target_dir, src_root=None):
  """
    Copies all .py files from the ACTUAL import source (修复：
    服务器多轨部署下 REPO_ROOT/src 不一定是被 import 的那份代码).
    默认取 train_curriculum 模块所在目录，保证快照=运行代码。
    """
  if src_root is None:
    import train_curriculum
    src_root = os.path.dirname(os.path.abspath(train_curriculum.__file__))
  if not os.path.exists(src_root):
    print("Warning: src/ directory not found for snapshot.")
    return

  dest_src = os.path.join(target_dir, "src")
  if os.path.exists(dest_src):
    shutil.rmtree(dest_src)

  try:
      # Only source files are needed. Never recurse into a run root inside src.
      def skip(directory, names):
          return [n for n in names if (not n.endswith('.py') and
                  (directory != src_root or n not in ('utils','analysis')))]
      shutil.copytree(
          src_root,
          dest_src,
          ignore=skip
      )
      print(f"📸 Code snapshot saved to {dest_src}")
  except Exception as e:
    print(f"Warning: Failed to snapshot code: {e}")


def save_plot_data(data_dict, filename_base, output_dirs):
  """
    Saves plot data to csv/npy in the data/ directory.
    data_dict: dict of {column_name: numpy_array_or_list}
    """
  data_dir = output_dirs['data']
  save_path = os.path.join(data_dir, f"{filename_base}.npy")

  try:
    # Save as npy for full fidelity
    np.save(save_path, data_dict)
    # Also try to save as CSV for readability if 1D
    csv_path = os.path.join(data_dir, f"{filename_base}.csv")

    # Check if all arrays are 1D and same length
    lengths = [len(v) for v in data_dict.values() if hasattr(v, '__len__')]
    if len(set(lengths)) == 1:
      import pandas as pd
      df = pd.DataFrame({k: np.array(v).flatten() for k, v in data_dict.items()})
      df.to_csv(csv_path, index=False)

  except Exception as e:
    print(f"Warning: Failed to save plot data for {filename_base}: {e}")
