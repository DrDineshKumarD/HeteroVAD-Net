import torch
import torch.nn as nn


class FrameCNNEncoder(nn.Module):
    def __init__(self, feature_dim=256):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, feature_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x):
        # x shape: [B*T, C, H, W]
        x = self.cnn(x)
        x = x.flatten(1)
        return x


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


class MultiGranularityModule(nn.Module):
    def __init__(self, feature_dim=256):
        super().__init__()

        self.clip_norm = nn.LayerNorm(feature_dim)

        self.video_proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(feature_dim),
        )

    def forward(self, features):
        # features shape: [B, T, D]
        clip_features = self.clip_norm(features)

        # video representation by temporal average pooling
        video_features = clip_features.mean(dim=1)
        video_features = self.video_proj(video_features)

        return {
            "clip_features": clip_features,
            "video_features": video_features,
        }


class AnomalyHead(nn.Module):
    def __init__(self, feature_dim=256):
        super().__init__()

        self.clip_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(feature_dim, 1),
        )

        self.video_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(feature_dim, 1),
        )

    def forward(self, clip_features, video_features, top_k=4):
        # clip_features: [B, T, D]
        # video_features: [B, D]

        clip_logits = self.clip_head(clip_features).squeeze(-1)
        clip_scores = torch.sigmoid(clip_logits)

        video_direct_logits = self.video_head(video_features).squeeze(-1)
        video_direct_scores = torch.sigmoid(video_direct_logits)

        k = min(top_k, clip_logits.shape[1])

        topk_clip_logits = torch.topk(clip_logits, k=k, dim=1).values
        video_topk_logits = topk_clip_logits.mean(dim=1)
        video_topk_scores = torch.sigmoid(video_topk_logits)

        return {
            "clip_logits": clip_logits,
            "clip_scores": clip_scores,
            "video_direct_logits": video_direct_logits,
            "video_direct_scores": video_direct_scores,
            "video_topk_logits": video_topk_logits,
            "video_topk_scores": video_topk_scores,
        }


class HeteroVADNet(nn.Module):
    def __init__(self, feature_dim=256, hidden_dim=256, top_k=4):
        super().__init__()

        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.top_k = top_k

        self.frame_encoder = FrameCNNEncoder(feature_dim=feature_dim)
        self.temporal_encoder = TemporalEncoder(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
        )
        self.multi_granularity = MultiGranularityModule(feature_dim=feature_dim)
        self.anomaly_head = AnomalyHead(feature_dim=feature_dim)

    def forward(self, x):
        # x shape: [B, T, C, H, W]

        B, T, C, H, W = x.shape

        x = x.reshape(B * T, C, H, W)

        frame_features = self.frame_encoder(x)
        frame_features = frame_features.reshape(B, T, self.feature_dim)

        temporal_features = self.temporal_encoder(frame_features)

        representations = self.multi_granularity(temporal_features)

        outputs = self.anomaly_head(
            clip_features=representations["clip_features"],
            video_features=representations["video_features"],
            top_k=self.top_k,
        )

        outputs["frame_features"] = frame_features
        outputs["temporal_features"] = temporal_features
        outputs["clip_features"] = representations["clip_features"]
        outputs["video_features"] = representations["video_features"]

        return outputs
