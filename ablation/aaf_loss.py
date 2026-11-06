"""Training-only adaptive-affinity-field style regularization.

The preliminary experiment intentionally keeps the edge/non-edge weights fixed.
It follows AAF's core objective: predictions on same-label pairs should agree,
while predictions across a ground-truth boundary should be separated by a
margin. Multiple radii provide local context at three scales.
"""

from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiscaleAffinityLoss(nn.Module):
    """Fixed-weight multiscale AAF loss for semantic segmentation logits."""

    def __init__(
        self,
        radii: Iterable[int] = (1, 2, 3),
        margin: float = 3.0,
        edge_weight: float = 1.0,
        nonedge_weight: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.radii = tuple(int(radius) for radius in radii)
        if not self.radii or any(radius < 1 for radius in self.radii):
            raise ValueError("radii must contain positive integers")
        self.margin = float(margin)
        self.edge_weight = float(edge_weight)
        self.nonedge_weight = float(nonedge_weight)
        self.eps = float(eps)

    @staticmethod
    def _paired_slices(
        tensor: torch.Tensor, dy: int, dx: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        height, width = tensor.shape[-2:]
        y0a, y1a = max(0, -dy), height - max(0, dy)
        x0a, x1a = max(0, -dx), width - max(0, dx)
        y0b, y1b = max(0, dy), height - max(0, -dy)
        x0b, x1b = max(0, dx), width - max(0, -dx)
        return tensor[..., y0a:y1a, x0a:x1a], tensor[..., y0b:y1b, x0b:x1b]

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Float32 keeps logarithms stable when the main forward pass uses AMP.
        probabilities = F.softmax(logits.float(), dim=1).clamp(self.eps, 1.0)
        radius_losses = []
        edge_terms = []
        nonedge_terms = []

        for radius in self.radii:
            current_edges = []
            current_nonedges = []
            # Four undirected offsets cover the usual 8-neighbourhood without
            # double-counting reversed pairs.
            for dy, dx in (
                (0, radius),
                (radius, 0),
                (radius, radius),
                (radius, -radius),
            ):
                prob_a, prob_b = self._paired_slices(probabilities, dy, dx)
                label_a, label_b = self._paired_slices(target, dy, dx)
                kl_ab = (prob_a * (prob_a.log() - prob_b.log())).sum(dim=1)
                kl_ba = (prob_b * (prob_b.log() - prob_a.log())).sum(dim=1)
                divergence = 0.5 * (kl_ab + kl_ba)
                edge_mask = label_a.ne(label_b)
                nonedge_mask = ~edge_mask
                if edge_mask.any():
                    current_edges.append(
                        F.relu(self.margin - divergence[edge_mask]).mean()
                    )
                if nonedge_mask.any():
                    current_nonedges.append(divergence[nonedge_mask].mean())

            zero = logits.new_zeros((), dtype=torch.float32)
            edge_loss = torch.stack(current_edges).mean() if current_edges else zero
            nonedge_loss = (
                torch.stack(current_nonedges).mean() if current_nonedges else zero
            )
            radius_losses.append(
                self.edge_weight * edge_loss + self.nonedge_weight * nonedge_loss
            )
            edge_terms.append(edge_loss)
            nonedge_terms.append(nonedge_loss)

        total = torch.stack(radius_losses).mean()
        diagnostics = {
            "edge": torch.stack(edge_terms).mean().detach(),
            "nonedge": torch.stack(nonedge_terms).mean().detach(),
        }
        return total, diagnostics
