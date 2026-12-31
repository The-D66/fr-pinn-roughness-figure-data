
import torch
import torch.nn as nn
import torch.nn.functional as F
import config
import numpy as np

class FourierEmbedding(nn.Module):
    def __init__(self, input_dim, mapping_size=64, scale=1.0, matrix=None,
                 seed=None):
        super().__init__()
        self.input_dim = input_dim
        self.mapping_size = mapping_size
        self.scale = scale
        if matrix is None:
            rng = np.random.RandomState(seed) if seed is not None else np.random
            matrix = rng.randn(input_dim, mapping_size).astype(np.float32) * scale
        matrix = np.asarray(matrix, dtype=np.float32)
        expected_shape = (input_dim, mapping_size)
        if matrix.shape != expected_shape:
            raise ValueError(f"Fourier matrix shape {matrix.shape} != {expected_shape}")
        self.register_buffer('B', torch.from_numpy(matrix.copy()))

    def forward(self, x):
        x_proj = (2.0 * np.pi * x) @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

class RBFParamNet(nn.Module):
    def __init__(self, n_centers=50, n_min=0.01, n_max=0.25,
                 sigma_init_m=None, freeze_sigma=False):
        super().__init__()
        self.n_min = n_min
        self.n_max = n_max

        # 1. Fixed Centers: Uniform grid along the channel (Normalized to [0,1])
        self.centers = torch.linspace(0.0, 1.0, n_centers).view(1, -1)
        self.register_buffer('centers_buffer', self.centers)

        # 2. Trainable Weights: Initialize to zero so we start flat
        self.weights = nn.Parameter(torch.zeros(1, n_centers))

        # 3. Base Roughness (Sigmoid param)
        # 初始化使 sigmoid 输出约在 (0.03 - n_min) / (n_max - n_min) 处。
        # v3.2 协议域 n_min=n_b=0.03 时 init_frac=0，logit(0)=-inf —— clamp
        # 到 [0.01, 0.99] 保证有限初值（边界附近 raw 略偏，训练即刻校正）
        init_frac = min(max((0.03 - n_min) / (n_max - n_min), 0.01), 0.99)
        init_raw = np.log(init_frac / (1 - init_frac))  # logit
        self.raw_base = nn.Parameter(torch.tensor(float(init_raw)))

        # 4. Adaptive Sigma: Trainable width per center
        #    D2a: sigma_init_m (物理米) 覆盖默认 (2.25/centers 归一化);
        #    freeze_sigma=True 时宽度固定不训（防宽度塌缩到 ~375m）
        if sigma_init_m is not None:
            init_sigma = sigma_init_m / 10000.0  # X_MAX = 10 km
        else:
            init_sigma = (1.0 / n_centers) * 2.25
        self.log_sigma = nn.Parameter(torch.full((1, n_centers), np.log(init_sigma)))
        if freeze_sigma:
            self.log_sigma.requires_grad_(False)

    def forward(self, x):
        # x: [Batch, 1]
        sigma = torch.exp(self.log_sigma) # [1, n_centers]

        dists = x - self.centers_buffer # [Batch, n_centers]
        phi = torch.exp(-0.5 * (dists / sigma) ** 2)

        raw_fluctuation = torch.sum(phi * self.weights, dim=1, keepdim=True)
        raw_total = self.raw_base + raw_fluctuation

        # Physical constraints (可配置边界，默认 [0.01, 0.15])
        n_val = self.n_min + (self.n_max - self.n_min) * torch.sigmoid(raw_total)

        return n_val

class MultiScaleRBFParamNet(nn.Module):
    """3a 多尺度 RBF：固定宽度 (25, 75, 225) m，每尺度独立权重。

    动机：单一可训练宽度在无全场 IC 时塌缩到 ~375m（真值 20m 的 extreme 被
    摊成宽包）；固定多尺度组让窄异常有可用基函数，同时保留宽异常的表达。
    空间稀疏性由 trainer 侧 group L2,1 正则（W_GROUP，预注册 0.002）诱导：
    按中心列跨尺度聚合幅度，鼓励"每个空间位置只用必要的尺度"。
    """
    multiscale = True  # trainer 据此切换 group L2,1 正则

    def __init__(self, n_centers=200, n_min=0.01, n_max=0.25,
                 sigmas_m=(25.0, 75.0, 225.0)):
        super().__init__()
        self.n_min = n_min
        self.n_max = n_max

        self.centers = torch.linspace(0.0, 1.0, n_centers).view(1, -1)
        self.register_buffer('centers_buffer', self.centers)

        # 固定宽度（物理米 → 归一化），不训练
        sigmas_norm = torch.tensor(
            [s / 10000.0 for s in sigmas_m], dtype=torch.float32)
        self.register_buffer('sigmas', sigmas_norm.view(-1, 1, 1))

        # 每尺度独立权重：[S, n_centers]，零初始化（起始平坦）
        self.weights = nn.Parameter(torch.zeros(len(sigmas_m), n_centers))

        # v3.2 协议域 n_min=n_b=0.03 时 init_frac=0，logit(0)=-inf —— clamp
        init_frac = min(max((0.03 - n_min) / (n_max - n_min), 0.01), 0.99)
        self.raw_base = nn.Parameter(
            torch.tensor(float(np.log(init_frac / (1 - init_frac)))))

    def forward(self, x):
        # x: [Batch, 1]
        dists = x - self.centers_buffer          # [B, C]
        phi = torch.exp(-0.5 * (dists.unsqueeze(0) / self.sigmas) ** 2)  # [S, B, C]
        raw_fluctuation = (phi * self.weights.unsqueeze(1)).sum(dim=(0, 2)).unsqueeze(1)
        raw_total = self.raw_base + raw_fluctuation
        n_val = self.n_min + (self.n_max - self.n_min) * torch.sigmoid(raw_total)
        return n_val


class MLPParamNet(nn.Module):
    def __init__(self, n_min=0.01, n_max=0.25, width=19):
        super().__init__()
        self.n_min = n_min
        self.n_max = n_max
        self.net = nn.Sequential(
            nn.Linear(1, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 1)
        )

    def forward(self, x):
        raw = self.net(x)
        return self.n_min + (self.n_max - self.n_min) * torch.sigmoid(raw)


class HatParamNet(nn.Module):
    """阶跃感知参数化：hat（三角帽）基 + 可训练节点权重——Σ w_k·hat_k(x) 恰为
    节点值的分段线性插值（与 DA c400 的 np.interp 同构），可微、能表达
    阶跃；sigmoid squash 保物理界。节点距 exp 键 hat_spacing_m（默认 25m，
    对齐 DA c400 密度）。正则走 trainer 的 W_TV_W/W_SPARSE_W 分支
    （weights 形状 [1, K]）。"""

    def __init__(self, n_min=0.01, n_max=0.25, spacing_m=25.0):
        super().__init__()
        self.n_min = n_min
        self.n_max = n_max
        x_max = 10000.0
        edges = torch.arange(0.0, x_max + spacing_m, spacing_m) / x_max
        self.register_buffer('edges', edges)                 # [K] 归一化节点
        # centers_buffer 别名（kernel_term/_Shim 等以 centers_buffer 取参考点）
        self.register_buffer('centers_buffer', edges.view(1, -1))
        self.dx = spacing_m / x_max
        # 每节点一个权重（零初始化 → 起始平坦 n_b）
        self.weights = nn.Parameter(torch.zeros(1, len(edges)))
        init_frac = min(max((0.03 - n_min) / (n_max - n_min), 0.01), 0.99)
        self.raw_base = nn.Parameter(
            torch.tensor(float(np.log(init_frac / (1 - init_frac)))))

    def forward(self, x):
        # hat 基：clip(1 - |x - edge_k|/dx, 0)；首尾节点半帽自然外延
        d = torch.abs(x - self.edges.view(1, -1))            # [B, K]
        phi = torch.clamp(1.0 - d / self.dx, min=0.0)
        raw_fluct = (phi * self.weights).sum(dim=1, keepdim=True)
        raw_total = self.raw_base + raw_fluct
        return self.n_min + (self.n_max - self.n_min) * torch.sigmoid(raw_total)


class RBFGatedFourierParamNet(nn.Module):
    def __init__(self, n_centers=50, n_min=0.01, n_max=0.25, mapping_size=64, fourier_scale=1.0):
        super().__init__()
        self.n_min = n_min
        self.n_max = n_max

        # RBF Gate (Attention)
        self.centers = torch.linspace(0.0, 1.0, n_centers).view(1, -1)
        self.register_buffer('centers_buffer', self.centers)


        # Initialize gate weights to 0.0 so softplus is 0.693 at initialization to prevent gradient vanishing
        self.gate_weights = nn.Parameter(torch.full((1, n_centers), 0.0))

        init_sigma = (1.0 / n_centers) * 2.25
        self.log_sigma = nn.Parameter(torch.full((1, n_centers), np.log(init_sigma)))

        # 2. Fourier Features for High Frequency details
        self.fourier = FourierEmbedding(input_dim=1, mapping_size=mapping_size, scale=fourier_scale)

        # 3. High Frequency MLP (Fluctuation)
        self.fluctuation_net = nn.Sequential(
            nn.Linear(mapping_size * 2, 40),
            nn.Tanh(),
            nn.Linear(40, 40),
            nn.Tanh(),
            nn.Linear(40, 1)
        )

        # 4. Base Roughness
        init_frac = (0.03 - n_min) / (n_max - n_min)
        init_raw = np.log(init_frac / (1 - init_frac))
        self.raw_base = nn.Parameter(torch.tensor(float(init_raw)))

    def forward(self, x):
        # 1. Compute Gate
        sigma = torch.exp(self.log_sigma)
        dists = x - self.centers_buffer
        phi = torch.exp(-0.5 * (dists / sigma) ** 2)
        rbf_gate = torch.sum(phi * F.softplus(self.gate_weights), dim=1, keepdim=True)

        # 2. Compute High Frequency Fluctuation
        x_fourier = self.fourier(x)
        fluctuation = self.fluctuation_net(x_fourier)

        # 3. Combine: Base + Gate * Fluctuation
        raw_total = self.raw_base + rbf_gate * fluctuation

        # 4. Physical bounds
        n_val = self.n_min + (self.n_max - self.n_min) * torch.sigmoid(raw_total)
        return n_val

class BankParamNet(nn.Module):
    """U1 两族基库：
    公共 25m 节点网格上 {hat25, gauss75, gauss225} 三行基——基族选择由训练
    自发涌现（group L2,1 "每位置只用必要基族"），不按工况路由或换基。

    设计要点：
    - gaussian 族行为由 g75/g225 行承载（不设 g25 行以免与 hat 行最小范数简并）；
    - 方台/阶跃由 hat 行承载；
    - 各行基按全域 L2 质量归一（hat≈20m vs g225≈400m 的 group 惩罚
      不公平修正）；multiscale=True 走 trainer 既有 group L2,1 分支；
    - families 属性驱动 GN 投影分支（train_curriculum _gn_final_step）。
    """

    multiscale = True

    def __init__(self, n_min=0.01, n_max=0.25, spacing_m=25.0,
                 sigmas_m=(75.0, 225.0), normalize=False):
        super().__init__()
        self.n_min = n_min
        self.n_max = n_max
        x_max = 10000.0
        edges = torch.arange(0.0, x_max + spacing_m, spacing_m) / x_max
        self.register_buffer('edges', edges)                 # [K] 归一化节点
        # centers_buffer 别名（kernel_term/GN 以 centers_buffer 取参考点）
        self.register_buffer('centers_buffer', edges.view(1, -1))
        self.dx = spacing_m / x_max
        self.sigmas = tuple(s / x_max for s in sigmas_m)     # 归一化宽度
        self.families = [('hat', self.dx)] + [('gauss', s) for s in self.sigmas]
        # 行归一化开关：normalize=True 时各行按全域 L2 质量归一（公平性
        # 修正）——但 screen 实证反噬（归一后 hat 峰值/权重=24 vs g225=5，
        # 优化器全工况偏向窄尖峰：sq_std 变 ~80m 尖峰 0.508、flat 0.518）。
        # 默认 False：未归一下天然先验正确（宽→g225 每权重覆盖最广最省，
        # 窄尖→hat，中尺度→g75；各行峰值/权重 同为 1）。
        with torch.no_grad():
            xf = torch.linspace(0.0, 1.0, 20001)
            masses = []
            for fam, prm in self.families:
                if fam == 'hat':
                    phi = torch.clamp(1.0 - torch.abs(xf - edges.view(-1, 1)[len(edges)//2]) / prm, min=0.0)
                else:
                    phi = torch.exp(-0.5 * ((xf - 0.5) / prm) ** 2)
                masses.append(float(torch.sqrt((phi ** 2).sum() * (xf[1] - xf[0]))))
        self.row_mass = masses if normalize else [1.0] * len(self.families)
        self.register_buffer('row_mass_b', torch.tensor(self.row_mass, dtype=torch.float32))
        # 每行每节点权重（零初始化 → 起始平坦 n_b）
        self.weights = nn.Parameter(torch.zeros(1 + len(sigmas_m), len(edges)))
        init_frac = min(max((0.03 - n_min) / (n_max - n_min), 0.01), 0.99)
        self.raw_base = nn.Parameter(
            torch.tensor(float(np.log(init_frac / (1 - init_frac)))))

    def basis_matrix(self, x):
        """[B, K*S] 归一化基矩阵（GN 投影/前向共用，行序 families）。"""
        cols = []
        for i, (fam, prm) in enumerate(self.families):
            if fam == 'hat':
                c = torch.clamp(1.0 - torch.abs(x - self.edges.view(1, -1)) / prm,
                                min=0.0)
            else:
                c = torch.exp(-0.5 * ((x - self.centers_buffer) / prm) ** 2)
            cols.append(c / self.row_mass[i])
        return torch.cat(cols, dim=1)

    def forward(self, x):
        # basis_matrix [B, K·S] @ weights [K·S, 1] → [B, 1] 波动项
        raw_total = self.raw_base + self.basis_matrix(x) @ self.weights.reshape(-1, 1)
        return self.n_min + (self.n_max - self.n_min) * torch.sigmoid(raw_total)


class InversePINN(nn.Module):
    def __init__(self, enable_fourier=True, param_net_type='RBF', fourier_scale=None,
                 n_rbf_centers=200, state_input_mode=None, fourier_matrix=None,
                 fourier_seed=None, param_net_width=19, state_layers=4,
                 state_width=64, **kwargs):
        super().__init__()

        self.enable_fourier = enable_fourier
        self.state_input_mode = state_input_mode or ('fourier' if enable_fourier else 'raw')
        if self.state_input_mode not in ('fourier', 'raw', 'padded_raw'):
            raise ValueError(f"Unknown state_input_mode: {self.state_input_mode}")
        if int(state_layers) < 1:
            raise ValueError(f"state_layers must be >= 1, got {state_layers}")
        if int(state_width) < 1:
            raise ValueError(f"state_width must be >= 1, got {state_width}")
        self.state_layers = int(state_layers)
        self.state_width = int(state_width)

        # --- 1. State Network (h, Q) ---
        if self.state_input_mode == 'fourier':
            scale = fourier_scale if fourier_scale is not None else config.FOURIER_SCALE
            self.state_embedding = FourierEmbedding(
                input_dim=2, mapping_size=64, scale=scale,
                matrix=fourier_matrix, seed=fourier_seed
            )
            input_dim = 128 # 64 * 2
        else:
            self.state_embedding = None
            input_dim = 128 if self.state_input_mode == 'padded_raw' else 2

        layers = []
        in_dim = input_dim
        for _ in range(self.state_layers):
            layers += [nn.Linear(in_dim, self.state_width), nn.Tanh()]
            in_dim = self.state_width
        layers.append(nn.Linear(in_dim, 2))  # Outputs: h, Q
        self.state_net = nn.Sequential(*layers)

        # --- 2. Parameter Network ---
        # 物理约束边界：默认 [0.01, 0.25]，可通过参数覆盖
        _n_min = kwargs.get('n_bound_min', 0.01)
        _n_max = kwargs.get('n_bound_max', 0.25)

        if param_net_type == 'RBF':
            self.param_net = RBFParamNet(
                n_centers=n_rbf_centers, n_min=_n_min, n_max=_n_max,
                sigma_init_m=kwargs.get('rbf_sigma_init_m'),
                freeze_sigma=kwargs.get('rbf_freeze_sigma', False))
        elif param_net_type == 'RBF-MS':
            # 3a 多尺度 RBF：固定宽度 (25,75,225)m（sigmas_m 可覆盖）
            self.param_net = MultiScaleRBFParamNet(
                n_centers=n_rbf_centers, n_min=_n_min, n_max=_n_max,
                sigmas_m=kwargs.get('rbf_ms_sigmas_m', (25.0, 75.0, 225.0)))
        elif param_net_type == 'MLP':
            self.param_net = MLPParamNet(
                n_min=_n_min, n_max=_n_max, width=param_net_width
            )
        elif param_net_type == 'HAT':
            # G3 阶跃感知 hat 基（方台工况参数基改造，2026-11-13）
            self.param_net = HatParamNet(
                n_min=_n_min, n_max=_n_max,
                spacing_m=kwargs.get('hat_spacing_m', 25.0))
        elif param_net_type == 'BANK':
            # U1 两族基库
            self.param_net = BankParamNet(
                n_min=_n_min, n_max=_n_max,
                spacing_m=kwargs.get('bank_spacing_m', 25.0))
        elif param_net_type == 'Hybrid':
            f_scale = fourier_scale if fourier_scale is not None else config.FOURIER_SCALE
            self.param_net = RBFGatedFourierParamNet(n_centers=n_rbf_centers, n_min=_n_min, n_max=_n_max, fourier_scale=f_scale)
        else:
            raise ValueError(f"Unknown param_net_type: {param_net_type}")

    def forward_state(self, x_in, t_in):
        inputs = torch.cat([x_in, t_in], dim=1)

        if self.state_input_mode == 'fourier':
            embed = self.state_embedding(inputs)
            out = self.state_net(embed)
        elif self.state_input_mode == 'padded_raw':
            padded = torch.zeros(
                inputs.shape[0], 128, dtype=inputs.dtype, device=inputs.device
            )
            padded[:, :2] = inputs
            out = self.state_net(padded)
        else:
            out = self.state_net(inputs)

        h = F.softplus(out[:, 0:1]) # Positive Depth
        q = F.softplus(out[:, 1:2]) # Positive Discharge (Enforce unidirectional flow)

        # Derived Velocity u = Q / h
        # Add epsilon to prevent division by zero
        u = q / (h + 1e-6)

        return h, u, q

    def forward_state_with_activations(self, x_in, t_in):
        """返回 (h, u, q) 以及最后隐含层的激活值（用于神经元可视化）"""
        inputs = torch.cat([x_in, t_in], dim=1)

        if self.state_input_mode == 'fourier':
            x = self.state_embedding(inputs)
        elif self.state_input_mode == 'padded_raw':
            x = torch.zeros(
                inputs.shape[0], 128, dtype=inputs.dtype, device=inputs.device
            )
            x[:, :2] = inputs
        else:
            x = inputs

        # 手动逐层前向传播，记录最后一个 Tanh 激活的输出
        layers = list(self.state_net)
        last_hidden = None
        for i, layer in enumerate(layers):
            x = layer(x)
            # 倒数第二层是最后一个 Tanh（index -2），输出层是最后一个 Linear（index -1）
            if i == len(layers) - 2:
                last_hidden = x.clone()

        h = F.softplus(x[:, 0:1])
        q = F.softplus(x[:, 1:2])
        u = q / (h + 1e-6)
        return h, u, q, last_hidden

    def get_output_weights(self):
        """获取最后一层线性层的权重矩阵 (2, 64) 和偏置 (2,)"""
        last_linear = list(self.state_net)[-1]
        return last_linear.weight.detach().cpu().numpy(), last_linear.bias.detach().cpu().numpy()

    def forward_param(self, x_in):
        n_val = self.param_net(x_in)
        return n_val

    def forward(self, x_in, t_in):
        h, u, q = self.forward_state(x_in, t_in)
        n = self.forward_param(x_in)
        return h, u, q, n
