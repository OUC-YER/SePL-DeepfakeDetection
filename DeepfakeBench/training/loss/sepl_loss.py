import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """Supervised contrastive loss (L_con in the paper) applied on the CLIP
    visual feature f to bring same-class samples together in feature space."""

    def __init__(self, temperature=0.07, base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, labels):
        device = features.device
        batch_size = features.shape[0]
        features = F.normalize(features, dim=1)
        similarity_matrix = torch.matmul(features, features.T) / self.temperature
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask
        exp_logits = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-12)
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.mean()
        return loss


class CrossModalityAlignmentLoss(nn.Module):
    """Cross-modality alignment loss L_align (Eq. 6 in the paper).

    - For the auxiliary branch, pulls f^B toward sigma(T^B).
    - For the forgery-oriented branch, pulls f^A from fake samples toward
      sigma(T^A) and pushes f^A from real samples away from it.
    sigma is implemented as the learnable projector ``text_projector`` that
    maps textual embeddings into the visual feature space.
    """

    def __init__(self, temperature=0.07, projection_dim=512):
        super(CrossModalityAlignmentLoss, self).__init__()
        self.temperature = temperature

        self.text_projector = nn.Sequential(
            nn.Linear(768, projection_dim),
            nn.LayerNorm(projection_dim)
        )

    def forward(self, image_feat, text_feat, labels=None, mode='auxiliary'):
        text_feat_projected = self.text_projector(text_feat)

        image_feat_norm = F.normalize(image_feat, dim=1)
        text_feat_norm = F.normalize(text_feat_projected, dim=1)

        if mode == 'auxiliary':
            similarity = torch.sum(image_feat_norm * text_feat_norm, dim=1)
            loss = -similarity.mean()

        elif mode == 'forgery_oriented':
            if labels is None:
                similarity = torch.sum(image_feat_norm * text_feat_norm, dim=1)
                loss = -similarity.mean()
            else:
                similarity = torch.sum(image_feat_norm * text_feat_norm, dim=1)
                target_similarity = labels.float() * 2 - 1
                loss = -torch.mean(similarity * target_similarity)
        else:
            raise ValueError(
                f"CrossModalityAlignmentLoss: unknown mode '{mode}', "
                f"expected 'auxiliary' or 'forgery_oriented'."
            )

        return loss


class GeometricSeparationLoss(nn.Module):
    """Geometric separation loss L_gs (Eq. 4): penalizes the absolute cosine
    similarity between the forgery-oriented feature f^A and the auxiliary
    feature f^B so that the two branches stay geometrically separated."""

    def __init__(self):
        super(GeometricSeparationLoss, self).__init__()

    def forward(self, forgery_oriented_feat, auxiliary_feat):
        fo_norm = F.normalize(forgery_oriented_feat, dim=1)
        aux_norm = F.normalize(auxiliary_feat, dim=1)
        correlation = torch.abs(torch.sum(fo_norm * aux_norm, dim=1))
        return correlation.mean()


class PromptDiversityLoss(nn.Module):
    """Prompt diversity loss L_div (Eq. 5): encourages different images to
    produce distinct textual embeddings T^A (and T^B), by penalizing the mean
    off-diagonal cosine similarity among samples in the batch."""

    def __init__(self):
        super(PromptDiversityLoss, self).__init__()

    def forward(self, text_features):
        text_norm = F.normalize(text_features, dim=1)
        similarity = torch.matmul(text_norm, text_norm.T)

        mask = torch.eye(similarity.size(0), device=similarity.device).bool()
        similarity = similarity.masked_fill(mask, 0)

        return similarity.abs().mean()
