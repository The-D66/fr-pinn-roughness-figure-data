RANDOM_SEED = 42

# Domain
X_MIN = 0.0
X_MAX = 10000.0  # 10 km
T_MIN = 0.0
T_MAX = 7200.0  # 2 hours
N_X_GRID = 500  # 评估/保存 n_pred 的输出网格（与历史 v4 结果一致）

# Physical Parameters
WIDTH = 15.0  # Channel width (B)
SLOPE = 0.001  # Bed slope (S0)
GRAVITY = 9.81  # g

# Spatially Varying Roughness Parameters (Multi-Gaussian)
MANNING_BASE = 0.03
# List of bumps: (Amplitude, Mu, Sigma)
MANNING_BUMPS = [
    (0.05, 4200.0, 300.0)   # Standard Anomaly: Amplitude 0.05, Center 4200m, Sigma 300m
]

# Regularization & Hyperparameters
VISCOSITY = 1e-6  # Minimal viscosity for maximal sharpness
FOURIER_SCALE = 0.3  # Reduced scale to suppress high-freq noise

# Loss Weights
IC_WEIGHT = 100.0  # Weight for Initial Condition
BC_WEIGHT = 100.0  # Weight for Boundary Condition
DATA_WEIGHT = 10.0  # Weight for Interior Data Loss
PDE_WEIGHT = 1.0  # Weight for PDE Residual

# Training Configuration
N_COLLOCATION = 4096
N_BC = 500
N_IC = 500
N_DATA = 1024
HIDDEN_LAYERS = 4
NEURONS_PER_LAYER = 64
LEARNING_RATE = 1e-3
RANDOM_SEED = 42

# Paths
CHECKPOINT_DIR = "./checkpoints"
LOG_FILE = "training_log.txt"
