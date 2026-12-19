import torch
import torch.nn as nn
import math
import numpy as np
from sklearn.cluster import KMeans



class StressMLP(nn.Module):
    """Compact, regularized MLP for tabular physiological stress classification."""
    def __init__(self, input_dim: int, hidden_dims=(64, 32), num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dims[1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.feature_extractor(x)
        return self.classifier(h)



class TSKHDAMFClassifier(nn.Module):
    """
    First-Order Takagi-Sugeno-Kang (TSK) Neuro-Fuzzy Classifier with
    High-Dimensional Adaptive Membership Function (HDAMF) initialization
    and Softmax multiclass adaptation.
    """
    def __init__(self, input_dim: int, num_rules: int = 6, num_classes: int = 3, xi: float = 743.0):
        super().__init__()
        self.input_dim = input_dim
        self.num_rules = num_rules
        self.num_classes = num_classes

        # HDAMF minimum width (Bian et al., 2024), floored at 0.25 for low-D stability
        sigma_init = max(math.sqrt(input_dim / (2.0 * xi)), 0.25)

        # Antecedent parameters: centers c [K, D] and log-widths log_sigma [K, D]
        self.centers = nn.Parameter(torch.rand(num_rules, input_dim))
        self.log_sigmas = nn.Parameter(torch.full((num_rules, input_dim), math.log(sigma_init)))

        # Consequent parameters: P [K, C, D + 1] (bias + D linear weights per rule & class)
        self.consequents = nn.Parameter(torch.zeros(num_rules, num_classes, input_dim + 1))
        nn.init.xavier_uniform_(self.consequents)

    @torch.no_grad()
    def init_centers_kmeans(self, X_train_np: np.ndarray, random_state: int = 42):
        """Initialize fuzzy rule centers using K-Means on the training fold."""
        km = KMeans(n_clusters=self.num_rules, n_init=10, random_state=random_state)
        km.fit(X_train_np)
        self.centers.copy_(torch.tensor(km.cluster_centers_, dtype=torch.float32, device=self.centers.device))

    def compute_firing_strengths(self, x: torch.Tensor) -> torch.Tensor:
        """Compute normalized firing strengths [B, K] in log-space to prevent underflow."""
        # x: [B, D] -> [B, 1, D]
        diff = x.unsqueeze(1) - self.centers.unsqueeze(0)             # [B, K, D]
        sigmas = torch.exp(self.log_sigmas).clamp(min=0.05, max=5.0)  # [K, D]
        log_mu = -0.5 * ((diff / sigmas.unsqueeze(0)) ** 2).sum(dim=-1)  # [B, K]
        return torch.softmax(log_mu, dim=-1)                          # [B, K]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Normalized firing strengths: [B, K]
        w_norm = self.compute_firing_strengths(x)

        # 2. Augment input with bias term 1: [B, D + 1]
        ones = torch.ones((x.size(0), 1), dtype=x.dtype, device=x.device)
        x_aug = torch.cat([ones, x], dim=-1)

        # 3. Rule consequent outputs: [B, K, C]
        rule_out = torch.einsum("bd,kcd->bkc", x_aug, self.consequents)

        # 4. Defuzzification (weighted sum of rule consequents -> class logits [B, C])
        logits = torch.einsum("bk,bkc->bc", w_norm, rule_out)
        return logits


class DeepNeuroFuzzyClassifier(nn.Module):
    """
    Simple Hybrid Deep Neuro-Fuzzy Classifier:
    Compact Deep Feature Extractor (bounded to [0, 1] via Sigmoid) -> TSK-HDAMF Head.
    """
    def __init__(self, input_dim: int, latent_dim: int = 8, num_rules: int = 6, num_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, latent_dim),
            nn.Sigmoid(),
        )
        self.tsk_head = TSKHDAMFClassifier(
            input_dim=latent_dim,
            num_rules=num_rules,
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.tsk_head(z)