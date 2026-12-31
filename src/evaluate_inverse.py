import torch
import numpy as np
import matplotlib.pyplot as plt
from models import InversePINN
import config
import os
from utils.logger import save_plot_data


def evaluate_inverse(model, output_dirs, loss_history=None, step_config=None, preferred_metric=None, exp_config=None):
  device = next(model.parameters()).device
  model.eval()

  # --- Plot 0: Loss History (Enhanced) ---
  if loss_history and len(loss_history) > 0:
    # Check if history is structured (dict) or simple (float)
    is_structured = isinstance(loss_history[0], dict)

    if is_structured:
      import pandas as pd
      df = pd.DataFrame(loss_history)

      # Save full history
      csv_path = os.path.join(output_dirs['data'], 'inverse_loss_history.csv')
      npy_path = os.path.join(output_dirs['data'], 'inverse_loss_history.npy')

      df.to_csv(csv_path, index=False)
      np.save(npy_path, df.to_records(index=False))
      print(f"Saved loss history to {csv_path} and {npy_path}")

      # Helper to plot a specific step
      def plot_step_loss(step_name, filename_suffix, interval=None):
        step_df = df[df['step'] == step_name].copy()
        if step_df.empty:
          return

        # Re-index epoch to be cumulative within the step
        step_df['step_epoch'] = np.arange(len(step_df))

        fig, ax1 = plt.subplots(figsize=(10, 6))

        # Plot Loss Components (Primary Axis)
        l1, = ax1.plot(step_df['step_epoch'], step_df['total'], 'k-', linewidth=2, label='Total Loss')

        components = ['data', 'ic', 'bc', 'pde', 'anchor', 'grad', 'vol', 'tv']
        colors = ['b', 'g', 'r', 'c', 'm', 'y', 'orange', 'purple']

        lines = [l1]
        for comp, color in zip(components, colors):
          if comp in step_df.columns and step_df[comp].sum() > 0:
             ln, = ax1.plot(step_df['step_epoch'], step_df[comp], linestyle='--', color=color, alpha=0.7, label=f'{comp.upper()} Loss')
             lines.append(ln)

        # Add vertical dashed lines for intervals and Cycle numbers
        if interval and interval > 0:
            max_epoch = len(step_df)
            for cycle_idx, x_line in enumerate(range(interval, max_epoch, interval)):
                ax1.axvline(x=x_line, color='gray', linestyle='--', alpha=0.5, linewidth=1)
                # Add Cycle Label at the top
                ax1.text(x_line, ax1.get_ylim()[1], f'{cycle_idx+1}', ha='center', va='bottom', fontsize=8, color='gray')

        ax1.set_yscale('log')
        ax1.set_xlabel('Step Cumulative Epoch', fontsize=12)
        ax1.set_ylabel('Loss (Log Scale)', fontsize=12)
        ax1.grid(True, which="both", ls="--", alpha=0.5)

        # Plot Metric (Secondary Axis)
        # Priority: Wasserstein > RMSE > MAE > NSE (unless overridden by preferred_metric)
        metric_candidates = [
            ('n_wass', 'Wasserstein Dist', 'r'),
            ('n_rmse', 'RMSE n(x)', 'r'),
            ('n_mae', 'MAE n(x)', 'r'),
            ('n_nse', 'NSE n(x)', 'r')
        ]

        # If a preferred metric is set, move it to the front
        if preferred_metric:
            for i, (key, label, color) in enumerate(metric_candidates):
                if key == preferred_metric:
                    metric_candidates.insert(0, metric_candidates.pop(i))
                    break

        target_metric = None
        for key, label, color in metric_candidates:
            if key in step_df.columns and not step_df[key].isna().all():
                target_metric = (key, label, color)
                break

        if target_metric:
            key, label, color = target_metric
            series_to_plot = step_df[key].interpolate(method='linear', limit_direction='both')

            if not series_to_plot.isna().all():
                ax2 = ax1.twinx()

                # Special handling for NSE: Plot (1 - NSE) on Log Scale
                if key == 'n_nse':
                    # NSE = 1 - MSE/Var. Perfect = 1. Bad < 0.
                    # We plot (1 - NSE) = MSE/Var. Perfect = 0. Bad > 1.
                    # Since MSE/Var is always positive (>=0), we can use Log scale.
                    series_trans = 1.0 - series_to_plot
                    # Clamp to a small positive value to avoid log(0)
                    series_trans = series_trans.apply(lambda x: max(x, 1e-8))

                    l_metric, = ax2.plot(step_df['step_epoch'], series_trans, linestyle=':', color=color, linewidth=2, label='1 - NSE (Rel MSE)')
                    lines.append(l_metric)
                    ax2.set_ylabel('1 - NSE (Log Scale)', fontsize=12, color=color)
                    ax2.set_yscale('log')
                else:
                    l_metric, = ax2.plot(step_df['step_epoch'], series_to_plot, linestyle=':', color=color, linewidth=2, label=label)
                    lines.append(l_metric)
                    ax2.set_ylabel(label, fontsize=12, color=color)

                    # Auto Log Scale Logic for other metrics
                    valid_vals = series_to_plot.dropna()
                    if len(valid_vals) > 0:
                        q05 = valid_vals.quantile(0.05)
                        q95 = valid_vals.quantile(0.95)
                        if q05 > 0 and q95 > 100 * q05:
                            ax2.set_yscale('log')
                            print(f"  [Plot] Metric {key}: q95 ({q95:.2e}) > 100 * q05 ({q05:.2e}), switching to LOG scale.")

                ax2.tick_params(axis='y', labelcolor=color)

        labs = [l.get_label() for l in lines]
        ax1.legend(lines, labs, loc='upper right', framealpha=0.9)

        plt.title(f'Inverse Training Loss History - {step_name}', fontsize=14)
        plt.tight_layout()

        fname = f'inverse_loss_history_{filename_suffix}'
        plt.savefig(os.path.join(output_dirs['figures'], f"{fname}.png"), dpi=300)
        plt.close()
        print(f"Saved {fname}.png")

      # Determine intervals
      interval_A = None
      interval_B = None
      if step_config:
          interval_A = step_config.get('epochs_per_step_A', None)
          interval_B = step_config.get('epochs_per_step_B', None)

      plot_step_loss('Step A', 'step_A', interval_A)
      plot_step_loss('Step B', 'step_B', interval_B)
      # For joint training or fallback
      plot_step_loss('Joint', 'joint', interval_A) # Use A interval for joint if applicable

    else:
      # Legacy fallback
      plt.figure(figsize=(10, 6))
      plt.plot(loss_history, 'b-', linewidth=1.5, label='Total Loss')
      plt.yscale('log')
      plt.title('Inverse Training Loss History', fontsize=14)
      plt.xlabel('Epoch / Iteration', fontsize=12)
      plt.ylabel('Loss', fontsize=12)
      plt.grid(True, which="both", ls="--", alpha=0.5)
      plt.legend()
      plt.tight_layout()

      filename = 'inverse_loss_history'
      plt.savefig(
          os.path.join(output_dirs['figures'], f"{filename}.png"), dpi=300
      )
      plt.close()
      print(f"Saved {filename}.png")
      save_plot_data({'loss': loss_history}, filename, output_dirs)

  # --- Plot 1: Roughness Inference (Parameter) ---
  x_np = np.linspace(0, 10000, 500)
  x_norm = x_np / config.X_MAX
  x_tensor = torch.tensor(x_norm, dtype=torch.float32).unsqueeze(1).to(device)

  with torch.no_grad():
    n_pred = model.forward_param(x_tensor).cpu().numpy().flatten()

  n_true = np.full_like(x_np, config.MANNING_BASE)

  # Determine bumps to use: exp_config override > config.py default
  bumps_to_use = config.MANNING_BUMPS
  if exp_config and 'physics_bumps' in exp_config:
      bumps_to_use = exp_config['physics_bumps']

  is_square = exp_config and 'name' in exp_config and 'square' in exp_config['name']
  for amp, mu, sigma in bumps_to_use:
    if is_square:
        mask = (x_np >= mu - 2*sigma) & (x_np <= mu + 2*sigma)
        n_true[mask] += amp
    else:
        n_true += amp * np.exp(-((x_np - mu)**2) / (2 * sigma**2))

  l2_error = np.linalg.norm(n_pred - n_true) / np.linalg.norm(n_true)
  print(f"Relative L2 Error of n(x): {l2_error:.4f}")

  plt.figure(figsize=(14, 8))
  plt.plot(x_np, n_true, 'k-', linewidth=2.5, label='Ground Truth')
  plt.plot(x_np, n_pred, 'r--', linewidth=2.5, label='PINN Prediction')

  # Determine Sensor Locations
  if exp_config and 'n_sensors' in exp_config:
      n_sens = exp_config['n_sensors']
      layout = exp_config.get('layout', 'uniform')
      if n_sens > 0:
          if layout == 'root_decay':
              k_vals = np.arange(1, n_sens + 1)
              sensor_locs = config.X_MAX * (1.0 - np.sqrt(1.0 - k_vals / (n_sens + 1)))
          else:
              sensor_locs = np.linspace(0, config.X_MAX, n_sens + 2)[1:-1]
      else:
          sensor_locs = []
  else:
      # Fallback to hardcoded default if config missing
      sensor_locs = [2000, 4000, 6000, 8000]

  for loc in sensor_locs:
    plt.axvline(x=loc, color='blue', linestyle=':', alpha=0.5, linewidth=1)
    plt.text(
        loc,
        0.02,
        'Sensor',
        rotation=90,
        verticalalignment='bottom',
        color='blue',
        fontsize=8,
        alpha=0.7
    )

  n_max_global = max(n_true.max(), n_pred.max())
  ylim_top = n_max_global * 1.35
  plt.ylim(0, ylim_top)

  bump_configs = config.MANNING_BUMPS
  for i, (amp, mu, sigma) in enumerate(bump_configs):
    window_min = mu - 3 * sigma
    window_max = mu + 3 * sigma
    mask = (x_np >= window_min) & (x_np <= window_max)
    if not np.any(mask):
      continue
    x_window, n_true_window, n_pred_window = x_np[mask], n_true[mask], n_pred[
        mask]

    idx_true = np.argmax(n_true_window)
    idx_pred = np.argmax(n_pred_window)

    dx = x_window[idx_pred] - x_window[idx_true]
    dn = n_pred_window[idx_pred] - n_true_window[idx_true]

    text_x = x_window[idx_pred]
    text_y = n_pred_window[idx_pred] + (n_max_global * 0.05)

    plt.annotate(
        f"Bump {i+1}\nΔx={dx:.0f}m\nΔn={dn:.4f}",
        xy=(x_window[idx_pred], n_pred_window[idx_pred]),
        xytext=(text_x, text_y),
        arrowprops=dict(facecolor='black', arrowstyle='->'),
        fontsize=9,
        ha='center',
        va='bottom',
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9)
    )

  plt.title(
      f'Inverse Problem: Sparse Sensor Inference (Rel L2 Error: {l2_error:.2%})',
      fontsize=16
  )
  plt.xlabel('Distance x (m)', fontsize=14)
  plt.ylabel("Manning's Roughness n", fontsize=14)
  plt.legend()
  plt.grid(True, linestyle='--', alpha=0.5)
  plt.tight_layout()

  filename = 'inverse_results_annotated'
  plt.savefig(os.path.join(output_dirs['figures'], f"{filename}.png"), dpi=300)
  plt.close()
  print(f"Saved {filename}.png")

  save_plot_data(
      {
          'x': x_np,
          'n_true': n_true,
          'n_pred': n_pred
      }, filename, output_dirs
  )

  # --- Plot 2: State Reconstruction (h, u) ---
  if not os.path.exists('pyclaw_solution.npy'):
    return
  data = np.load((exp_config or {}).get('data_path', 'pyclaw_solution.npy'), allow_pickle=True).item()
  x_ref = data['x']
  t_ref = data['t']
  h_ref_field = data['h']
  u_ref_field = data['u']

  times = [0, 3600, 7200]
  fig, axes = plt.subplots(1, 2, figsize=(14, 6))
  colors = ['black', 'blue', 'red']

  plot_data_dict = {'x': x_ref}

  for i, t_val in enumerate(times):
    idx = np.argmin(np.abs(t_ref - t_val))

    x_in = x_ref / config.X_MAX
    t_in = np.full_like(x_in, t_val / config.T_MAX)

    x_tensor = torch.tensor(x_in, dtype=torch.float32).unsqueeze(1).to(device)
    t_tensor = torch.tensor(t_in, dtype=torch.float32).unsqueeze(1).to(device)

    with torch.no_grad():
      h_pred, u_pred, _ = model.forward_state(x_tensor, t_tensor)
      h_pred = h_pred.cpu().numpy().flatten()
      u_pred = u_pred.cpu().numpy().flatten()

    h_true = h_ref_field[idx, :]
    u_true = u_ref_field[idx, :]

    axes[0].plot(
        x_ref,
        h_true,
        color=colors[i],
        linestyle='-',
        linewidth=1.5,
        label=f'True t={t_val}s' if i == 0 else ""
    )
    axes[0].plot(
        x_ref,
        h_pred,
        color=colors[i],
        linestyle='--',
        linewidth=2.0,
        label=f'Pred t={t_val}s'
    )

    axes[1].plot(x_ref, u_true, color=colors[i], linestyle='-', linewidth=1.5)
    axes[1].plot(x_ref, u_pred, color=colors[i], linestyle='--', linewidth=2.0)

    # Save data for this time step
    plot_data_dict[f'h_true_t{t_val}'] = h_true
    plot_data_dict[f'h_pred_t{t_val}'] = h_pred
    plot_data_dict[f'u_true_t{t_val}'] = u_true
    plot_data_dict[f'u_pred_t{t_val}'] = u_pred

  axes[0].set_title('(a) Water Depth Reconstruction', fontsize=14)
  axes[0].set_xlabel('Distance (m)')
  axes[0].set_ylabel('Depth (m)')
  axes[0].legend()
  axes[0].grid(True, alpha=0.5)

  axes[1].set_title('(b) Velocity Reconstruction', fontsize=14)
  axes[1].set_xlabel('Distance (m)')
  axes[1].set_ylabel('Velocity (m/s)')
  axes[1].grid(True, alpha=0.5)

  plt.tight_layout()

  filename = 'inverse_state_comparison'
  plt.savefig(os.path.join(output_dirs['figures'], f"{filename}.png"), dpi=300)
  plt.close()
  print(f"Saved {filename}.png")

  save_plot_data(plot_data_dict, filename, output_dirs)

  # --- Plot 3: Spatiotemporal Error Heatmap with Characteristics ---
  # Generate full grid evaluation
  t_heatmap = np.linspace(0, config.T_MAX, 100)
  x_heatmap = np.linspace(0, config.X_MAX, 100)
  X_grid, T_grid = np.meshgrid(x_heatmap, t_heatmap)

  # Interpolate True data onto grid
  from scipy.interpolate import griddata
  T_true, X_true = np.meshgrid(t_ref, x_ref, indexing='ij')
  points_true = np.column_stack((X_true.flatten(), T_true.flatten()))
  h_true_eval = griddata(points_true, h_ref_field.flatten(), (X_grid, T_grid), method='nearest')

  # Predict on grid
  x_tensor_grid = torch.tensor(X_grid.flatten() / config.X_MAX, dtype=torch.float32).unsqueeze(1).to(device)
  t_tensor_grid = torch.tensor(T_grid.flatten() / config.T_MAX, dtype=torch.float32).unsqueeze(1).to(device)

  with torch.no_grad():
      h_pred_grid, _, _ = model.forward_state(x_tensor_grid, t_tensor_grid)
      h_pred_grid = h_pred_grid.cpu().numpy().reshape(X_grid.shape)

  error_h = np.abs(h_pred_grid - h_true_eval)

  fig, ax = plt.subplots(figsize=(8, 6))
  im = ax.pcolormesh(X_grid, T_grid, error_h, shading='auto', cmap='magma')
  plt.colorbar(im, ax=ax, label='$|h_{pred} - h_{true}|$ (m)')

  # Add characteristic lines
  c_speed = np.sqrt(9.81 * 1.5)
  u_base = 1.33
  t_vals = np.linspace(0, config.T_MAX, 100)
  char_plus = (u_base + c_speed) * t_vals
  char_minus = config.X_MAX + (u_base - c_speed) * t_vals

  ax.plot(char_plus, t_vals, 'w--', linewidth=1.5, alpha=0.8, label='$C_+$ (u+c)')
  ax.plot(char_minus, t_vals, 'c--', linewidth=1.5, alpha=0.8, label='$C_-$ (u-c)')

  ax.set_xlim(0, config.X_MAX)
  ax.set_ylim(0, config.T_MAX)
  ax.set_title('Absolute Error Heatmap with Characteristics', fontsize=14)
  ax.set_xlabel('Distance x (m)', fontsize=12)
  ax.set_ylabel('Time t (s)', fontsize=12)
  ax.legend(loc='upper right', frameon=False, fontsize=10, labelcolor='white')

  plt.tight_layout()
  filename_hm = 'inverse_error_heatmap'
  plt.savefig(os.path.join(output_dirs['figures'], f"{filename_hm}.png"), dpi=300)
  plt.close()
  print(f"Saved {filename_hm}.png")


if __name__ == "__main__":
  # Test stub
  pass
