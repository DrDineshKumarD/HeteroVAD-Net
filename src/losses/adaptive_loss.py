import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveHeteroVADLoss(nn.Module):
    def __init__(
        self,
        lambda_video=1.0,
        lambda_mil=1.0,
        lambda_normality=1.0,
        lambda_temporal=0.1,
        lambda_hard=0.1,
        mil_margin=1.0,
        hard_threshold=0.5,
    ):
        super().__init__()

        self.lambda_video = lambda_video
        self.lambda_mil = lambda_mil
        self.lambda_normality = lambda_normality
        self.lambda_temporal = lambda_temporal
        self.lambda_hard = lambda_hard
        self.mil_margin = mil_margin
        self.hard_threshold = hard_threshold

    def zero_loss(self, outputs):
        return outputs["clip_logits"].sum() * 0.0

    def video_bce_loss(self, outputs, labels, weak_mask):
        if weak_mask.sum() == 0:
            return self.zero_loss(outputs)

        logits = outputs["video_topk_logits"][weak_mask]
        target = labels[weak_mask].float()

        return F.binary_cross_entropy_with_logits(logits, target)

    def mil_ranking_loss(self, outputs, labels, weak_mask):
        if weak_mask.sum() == 0:
            return self.zero_loss(outputs)

        clip_logits = outputs["clip_logits"][weak_mask]
        weak_labels = labels[weak_mask]

        abnormal_mask = weak_labels == 1
        normal_mask = weak_labels == 0

        if abnormal_mask.sum() == 0 or normal_mask.sum() == 0:
            return self.zero_loss(outputs)

        abnormal_max = clip_logits[abnormal_mask].max(dim=1).values
        normal_max = clip_logits[normal_mask].max(dim=1).values

        loss = F.relu(
            self.mil_margin - abnormal_max.mean() + normal_max.mean()
        )

        return loss

    def normality_loss(self, outputs, normality_mask):
        if normality_mask.sum() == 0:
            return self.zero_loss(outputs)

        features = outputs["video_features"][normality_mask]

        if features.shape[0] < 2:
            return self.zero_loss(outputs)

        center = features.mean(dim=0, keepdim=True).detach()
        loss = ((features - center) ** 2).mean()

        return loss

    def temporal_consistency_loss(self, outputs):
        clip_scores = outputs["clip_scores"]

        if clip_scores.shape[1] < 2:
            return self.zero_loss(outputs)

        diff = clip_scores[:, 1:] - clip_scores[:, :-1]
        loss = (diff ** 2).mean()

        return loss

    def hard_normal_loss(self, outputs, labels):
        clip_scores = outputs["clip_scores"]

        normal_mask = labels == 0

        if normal_mask.sum() == 0:
            return self.zero_loss(outputs)

        normal_scores = clip_scores[normal_mask]
        hard_scores = normal_scores[normal_scores > self.hard_threshold]

        if hard_scores.numel() == 0:
            return self.zero_loss(outputs)

        return hard_scores.mean()

    def forward(self, outputs, batch):
        device = outputs["clip_logits"].device

        labels = batch["video_label"].to(device).float()

        supervision_types = list(batch["supervision_type"])

        weak_mask = torch.tensor(
            [s == "weak_video" for s in supervision_types],
            dtype=torch.bool,
            device=device,
        )

        normality_mask = torch.tensor(
            [s == "normal_only" for s in supervision_types],
            dtype=torch.bool,
            device=device,
        )

        loss_video = self.video_bce_loss(outputs, labels, weak_mask)
        loss_mil = self.mil_ranking_loss(outputs, labels, weak_mask)
        loss_normality = self.normality_loss(outputs, normality_mask)
        loss_temporal = self.temporal_consistency_loss(outputs)
        loss_hard = self.hard_normal_loss(outputs, labels)

        total_loss = (
            self.lambda_video * loss_video
            + self.lambda_mil * loss_mil
            + self.lambda_normality * loss_normality
            + self.lambda_temporal * loss_temporal
            + self.lambda_hard * loss_hard
        )

        loss_dict = {
            "total_loss": total_loss.detach(),
            "video_loss": loss_video.detach(),
            "mil_loss": loss_mil.detach(),
            "normality_loss": loss_normality.detach(),
            "temporal_loss": loss_temporal.detach(),
            "hard_normal_loss": loss_hard.detach(),
        }

        return total_loss, loss_dict
