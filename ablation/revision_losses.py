"""Differentiable vertical transition and adaptive vertical affinity losses."""

import torch
from torch import nn

from ablation.losses import hard_transition_probability_matrix, soft_transition_probability_matrix


def vertical_transition_loss(probabilities, labels, epsilon):
    """Match directed row distributions for predictions and labels in one batch."""
    predicted = soft_transition_probability_matrix(probabilities, epsilon)
    with torch.no_grad():
        target = hard_transition_probability_matrix(labels, probabilities.shape[1], epsilon)
    return (predicted - target).square().sum()


class AdaptiveVerticalAffinity(nn.Module):
    """Class-wise Bernoulli KL with independent within/across-boundary weights."""

    def __init__(self, classes, radii=(1, 2, 3), margin=3.0, epsilon=1e-6):
        super().__init__()
        self.radii = tuple(radii)
        self.margin = margin
        self.epsilon = epsilon
        self.scale_logits = nn.Parameter(torch.zeros(2, classes, len(radii)))

    def penalties(self, probabilities, labels):
        probabilities = probabilities.clamp(self.epsilon, 1 - self.epsilon)
        classes = torch.arange(probabilities.shape[1], device=labels.device)[None, :, None, None]
        binary = labels[:, None] == classes
        height, width = labels.shape[-2:]
        scales = []
        for radius in self.radii:
            totals = probabilities.new_zeros((2, probabilities.shape[1]))
            counts = torch.zeros_like(totals)
            for dx in range(1 - radius, radius):
                left, right = max(0, -dx), width - max(0, dx)
                i = probabilities[:, :, :height-radius, left:right]
                j = probabilities[:, :, radius:, left+dx:right+dx]
                same = binary[:, :, :height-radius, left:right] == binary[:, :, radius:, left+dx:right+dx]
                kl = j * (j.log() - i.log()) + (1-j) * (torch.log1p(-j) - torch.log1p(-i))
                kl = kl.clamp_min(0)
                axes = (0, 2, 3)
                totals = totals + torch.stack(((kl * same).sum(axes), ((self.margin-kl).relu() * ~same).sum(axes)))
                counts = counts + torch.stack((same.sum(axes), (~same).sum(axes)))
            scales.append(totals / counts.clamp_min(1))
        return torch.stack(scales, dim=-1)

    def weighted_loss(self, penalties, detach_weights=False):
        weights = self.scale_logits.softmax(dim=-1)
        if detach_weights:
            weights = weights.detach()
        return (penalties * weights).sum()
