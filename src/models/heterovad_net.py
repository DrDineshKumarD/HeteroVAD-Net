"""The recurrent temporal layer of HeteroVAD-Net (the full model is FeatureHeteroVAD in train_features.py)."""
import torch.nn as nn


class TemporalEncoder(nn.Module):
    def __init__(self, feature_dim=256, hidden_dim=256):
        super().__init__()

        self.gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.proj = nn.Linear(hidden_dim * 2, feature_dim)

    def forward(self, x):
        # x shape: [B, T, D]
        out, _ = self.gru(x)
        out = self.proj(out)
        return out
