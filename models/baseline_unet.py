"""Import wrapper for PyTorch Unet for comparison

Docs here:
https://segmentation-modelspytorch.readthedocs.io/en/latest/docs/api.html#unet
"""

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

class DiceBCELoss(nn.Module):
    """Compound loss function combining BCE with region-based overlap focus of
    Dice loss.
    """

    def __init__(self, bce_weight=0.5, smooth=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, logits, targets):
        # BCE with logits
        bce_loss = self.bce(logits, targets)

        # Dice (on probabilities)
        probs = torch.sigmoid(logits)
        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            probs.sum(dim=1) + targets.sum(dim=1) + self.smooth
        )
        dice_loss = 1.0 - dice.mean()

        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss

def get_baseline_model(
        encoder_name: str = "resnet34",
        encoder_weights: str = "imagenet",
        in_channels: int = 3,
        classes: int = 1,
):
    """Wrapper using suggested defaults."""
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )
    return model
