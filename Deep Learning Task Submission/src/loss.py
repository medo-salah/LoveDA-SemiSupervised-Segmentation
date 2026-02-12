import torch
import torch.nn as nn
import torch.nn.functional as F

class PartialCrossEntropyLoss(nn.Module):
    def __init__(self, ignore_index=255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, predictions, targets, point_mask):
        """
        Calculate Partial Cross Entropy Loss described in:
        "The problem itself is a segmentation problem... annotation is based on points"
        
        Args:
            predictions: [B, C, H, W] - Logits
            targets: [B, H, W] - Ground truth labels (used only at point locations)
            point_mask: [B, H, W] - 1.0 at labeled locations, 0.0 elsewhere
        """
        
        # Predictions -> Log Softmax
        log_probs = F.log_softmax(predictions, dim=1)
        
        # Calculate full NLL loss (pixel-wise)
        # We assume targets align with predictions spatially
        loss = F.nll_loss(
            log_probs,
            targets,
            reduction='none',
            ignore_index=self.ignore_index
        )
        
        # Mask the loss - only keep loss at labeled points
        masked_loss = loss * point_mask
        
        # Normalize by total number of labeled points
        # Add epsilon to avoid division by zero
        total_points = point_mask.sum() + 1e-8
        
        return masked_loss.sum() / total_points
