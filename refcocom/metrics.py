"""Evaluation metrics for RefCOCO-M."""

from typing import Dict, List, Optional, Union

import numpy as np
import torch


def compute_iou(
    pred_mask: Union[np.ndarray, torch.Tensor],
    gt_mask: Union[np.ndarray, torch.Tensor],
    threshold: float = 0.5,
) -> float:
    """Compute Intersection over Union (IoU) between predicted and ground truth masks.

    Args:
        pred_mask: Predicted binary mask (H, W) or probability mask
        gt_mask: Ground truth binary mask (H, W)
        threshold: Threshold for converting probability mask to binary

    Returns:
        IoU score between 0 and 1

    Example:
        >>> pred = torch.rand(224, 224) > 0.5
        >>> gt = torch.rand(224, 224) > 0.5
        >>> iou = compute_iou(pred, gt)
    """
    # Convert to numpy if torch tensor
    if isinstance(pred_mask, torch.Tensor):
        pred_mask = pred_mask.cpu().numpy()
    if isinstance(gt_mask, torch.Tensor):
        gt_mask = gt_mask.cpu().numpy()

    # Binarize prediction if needed
    if pred_mask.dtype != bool and pred_mask.max() <= 1.0:
        pred_mask = pred_mask > threshold
    else:
        pred_mask = pred_mask.astype(bool)

    gt_mask = gt_mask.astype(bool)

    # Compute intersection and union
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()

    # Handle edge case where both masks are empty
    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    iou = intersection / union
    return float(iou)


def compute_precision_recall(
    pred_mask: Union[np.ndarray, torch.Tensor],
    gt_mask: Union[np.ndarray, torch.Tensor],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute precision and recall for segmentation masks.

    Args:
        pred_mask: Predicted binary mask (H, W)
        gt_mask: Ground truth binary mask (H, W)
        threshold: Threshold for converting probability mask to binary

    Returns:
        Dictionary with 'precision' and 'recall' scores
    """
    # Convert to numpy if torch tensor
    if isinstance(pred_mask, torch.Tensor):
        pred_mask = pred_mask.cpu().numpy()
    if isinstance(gt_mask, torch.Tensor):
        gt_mask = gt_mask.cpu().numpy()

    # Binarize prediction if needed
    if pred_mask.dtype != bool and pred_mask.max() <= 1.0:
        pred_mask = pred_mask > threshold
    else:
        pred_mask = pred_mask.astype(bool)

    gt_mask = gt_mask.astype(bool)

    # Compute true positives, false positives, false negatives
    tp = np.logical_and(pred_mask, gt_mask).sum()
    fp = np.logical_and(pred_mask, ~gt_mask).sum()
    fn = np.logical_and(~pred_mask, gt_mask).sum()

    # Compute precision and recall
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        'precision': float(precision),
        'recall': float(recall),
    }


def compute_dice_score(
    pred_mask: Union[np.ndarray, torch.Tensor],
    gt_mask: Union[np.ndarray, torch.Tensor],
    threshold: float = 0.5,
) -> float:
    """Compute Dice Score (F1 Score) between predicted and ground truth masks.

    Args:
        pred_mask: Predicted binary mask (H, W)
        gt_mask: Ground truth binary mask (H, W)
        threshold: Threshold for converting probability mask to binary

    Returns:
        Dice score between 0 and 1
    """
    # Convert to numpy if torch tensor
    if isinstance(pred_mask, torch.Tensor):
        pred_mask = pred_mask.cpu().numpy()
    if isinstance(gt_mask, torch.Tensor):
        gt_mask = gt_mask.cpu().numpy()

    # Binarize prediction if needed
    if pred_mask.dtype != bool and pred_mask.max() <= 1.0:
        pred_mask = pred_mask > threshold
    else:
        pred_mask = pred_mask.astype(bool)

    gt_mask = gt_mask.astype(bool)

    # Compute intersection
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    total = pred_mask.sum() + gt_mask.sum()

    # Handle edge case
    if total == 0:
        return 1.0 if intersection == 0 else 0.0

    dice = (2.0 * intersection) / total
    return float(dice)


def evaluate_segmentation(
    pred_masks: List[Union[np.ndarray, torch.Tensor]],
    gt_masks: List[Union[np.ndarray, torch.Tensor]],
    threshold: float = 0.5,
    iou_thresholds: Optional[List[float]] = None,
) -> Dict[str, float]:
    """Evaluate segmentation performance across multiple samples.

    Args:
        pred_masks: List of predicted masks
        gt_masks: List of ground truth masks
        threshold: Threshold for converting probability masks to binary
        iou_thresholds: List of IoU thresholds for computing accuracy (default: [0.5, 0.7, 0.9])

    Returns:
        Dictionary with evaluation metrics:
            - mean_iou: Average IoU across all samples
            - mean_dice: Average Dice score
            - mean_precision: Average precision
            - mean_recall: Average recall
            - accuracy@X: Percentage of predictions with IoU > X

    Example:
        >>> pred_masks = [torch.rand(224, 224) for _ in range(10)]
        >>> gt_masks = [torch.rand(224, 224) > 0.5 for _ in range(10)]
        >>> metrics = evaluate_segmentation(pred_masks, gt_masks)
        >>> print(f"Mean IoU: {metrics['mean_iou']:.4f}")
    """
    if len(pred_masks) != len(gt_masks):
        raise ValueError(f"Number of predictions ({len(pred_masks)}) must match ground truth ({len(gt_masks)})")

    if iou_thresholds is None:
        iou_thresholds = [0.5, 0.7, 0.9]

    ious = []
    dices = []
    precisions = []
    recalls = []

    for pred_mask, gt_mask in zip(pred_masks, gt_masks):
        # Compute IoU
        iou = compute_iou(pred_mask, gt_mask, threshold)
        ious.append(iou)

        # Compute Dice score
        dice = compute_dice_score(pred_mask, gt_mask, threshold)
        dices.append(dice)

        # Compute precision and recall
        pr = compute_precision_recall(pred_mask, gt_mask, threshold)
        precisions.append(pr['precision'])
        recalls.append(pr['recall'])

    # Aggregate metrics
    metrics = {
        'mean_iou': float(np.mean(ious)),
        'median_iou': float(np.median(ious)),
        'std_iou': float(np.std(ious)),
        'mean_dice': float(np.mean(dices)),
        'mean_precision': float(np.mean(precisions)),
        'mean_recall': float(np.mean(recalls)),
    }

    # Compute accuracy at different IoU thresholds
    for thresh in iou_thresholds:
        accuracy = np.mean([iou >= thresh for iou in ious])
        metrics[f'accuracy@{thresh}'] = float(accuracy)

    return metrics


def compute_batch_iou(
    pred_masks: torch.Tensor,
    gt_masks: torch.Tensor,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Compute IoU for a batch of masks (faster than computing individually).

    Args:
        pred_masks: Predicted masks (B, H, W) or (B, 1, H, W)
        gt_masks: Ground truth masks (B, H, W) or (B, 1, H, W)
        threshold: Threshold for converting probability masks to binary

    Returns:
        Tensor of IoU scores for each sample in the batch (B,)
    """
    # Ensure correct shape
    if pred_masks.dim() == 4:
        pred_masks = pred_masks.squeeze(1)
    if gt_masks.dim() == 4:
        gt_masks = gt_masks.squeeze(1)

    # Binarize predictions
    pred_binary = (pred_masks > threshold).float()
    gt_binary = gt_masks.float()

    # Compute intersection and union
    intersection = (pred_binary * gt_binary).sum(dim=[1, 2])
    union = (pred_binary + gt_binary).clamp(0, 1).sum(dim=[1, 2])

    # Compute IoU
    iou = intersection / (union + 1e-6)

    return iou


class SegmentationMetrics:
    """Class for accumulating and computing segmentation metrics."""

    def __init__(self, iou_thresholds: Optional[List[float]] = None):
        """Initialize metrics tracker.

        Args:
            iou_thresholds: List of IoU thresholds for computing accuracy
        """
        self.iou_thresholds = iou_thresholds or [0.5, 0.7, 0.9]
        self.reset()

    def reset(self):
        """Reset all accumulated metrics."""
        self.ious = []
        self.dices = []
        self.precisions = []
        self.recalls = []

    def update(
        self,
        pred_mask: Union[np.ndarray, torch.Tensor],
        gt_mask: Union[np.ndarray, torch.Tensor],
        threshold: float = 0.5,
    ):
        """Update metrics with a new prediction.

        Args:
            pred_mask: Predicted mask
            gt_mask: Ground truth mask
            threshold: Threshold for binarization
        """
        iou = compute_iou(pred_mask, gt_mask, threshold)
        self.ious.append(iou)

        dice = compute_dice_score(pred_mask, gt_mask, threshold)
        self.dices.append(dice)

        pr = compute_precision_recall(pred_mask, gt_mask, threshold)
        self.precisions.append(pr['precision'])
        self.recalls.append(pr['recall'])

    def compute(self) -> Dict[str, float]:
        """Compute final metrics.

        Returns:
            Dictionary with all computed metrics
        """
        if len(self.ious) == 0:
            return {}

        metrics = {
            'mean_iou': float(np.mean(self.ious)),
            'median_iou': float(np.median(self.ious)),
            'std_iou': float(np.std(self.ious)),
            'mean_dice': float(np.mean(self.dices)),
            'mean_precision': float(np.mean(self.precisions)),
            'mean_recall': float(np.mean(self.recalls)),
            'num_samples': len(self.ious),
        }

        # Compute accuracy at different IoU thresholds
        for thresh in self.iou_thresholds:
            accuracy = np.mean([iou >= thresh for iou in self.ious])
            metrics[f'accuracy@{thresh}'] = float(accuracy)

        return metrics

    def __repr__(self) -> str:
        """String representation of current metrics."""
        metrics = self.compute()
        if not metrics:
            return "SegmentationMetrics(no data)"

        lines = ["SegmentationMetrics:"]
        for key, value in metrics.items():
            lines.append(f"  {key}: {value:.4f}")
        return "\n".join(lines)
