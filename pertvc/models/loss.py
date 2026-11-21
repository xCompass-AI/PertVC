"""Conditional gene-expression objective used by the hhx final launcher."""

import torch
from geomloss import SamplesLoss
from torch import Tensor, nn
from torch.nn import functional as F


class ConditionalGeneLoss(nn.Module):
    """Score one magnitude and three or seven ordered sign logits per gene and cell."""

    def __init__(self, channels: int = 8):
        super().__init__()
        self.energy = SamplesLoss(loss="energy", blur=0.05, backend="tensorized")
        if channels not in (4, 8):
            raise ValueError("CondLoss supports four or eight decoder channels")
        self.channels = channels
        self.tolerance = 0.065 if channels == 4 else 0.05
        weights = [1, 0.1, 1] if channels == 4 else [3, 2, 1, 0.1, 1, 2, 3]
        self.register_buffer("class_weights", torch.tensor(weights))

    def forward(self, decoded: Tensor, control: Tensor, treated: Tensor):
        # All inputs share leading axes (perturbation group, cell).
        magnitude, logits = decoded[:, :, 0], decoded[:, :, 1:]
        shift = treated.mean(dim=1) - control.mean(dim=1)
        # The archived eight-channel branch assigns offsets 0, +/-1 and +/-3.
        # Its intermediate threshold applies only to the six-channel variant.
        center = self.class_weights.numel() // 2
        levels = (shift >= self.tolerance).long() - (shift <= -self.tolerance).long()
        if self.channels == 8:
            levels = torch.where(shift >= 0.08, 3, levels)
            levels = torch.where(shift <= -0.08, -3, levels)
        labels = (levels + center).unsqueeze(1).expand_as(control)
        log_probs = F.log_softmax(logits, dim=2)
        target_log_probs = log_probs.gather(2, labels.unsqueeze(2)).squeeze(2)
        sign_loss = -0.25 * (self.class_weights[labels] * target_log_probs).mean()

        # The reference gates the magnitude loss using the *predicted* sign.
        mask = (logits.argmax(dim=2) != center).to(control.dtype) + 1 / control.size(-1)
        strength = levels.abs().clamp_min(1).unsqueeze(1)
        value_loss = self.energy(
            F.relu(magnitude) * mask * strength,
            (treated - control).abs() * mask * strength,
        ).mean()
        return sign_loss, value_loss
