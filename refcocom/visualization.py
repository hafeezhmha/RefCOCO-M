"""Visualization utilities for RefCOCO-M."""

from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image


def visualize_sample(
    image: Union[np.ndarray, torch.Tensor, Image.Image],
    masks: Optional[List[Union[np.ndarray, torch.Tensor]]] = None,
    texts: Optional[List[str]] = None,
    bboxes: Optional[List[List[float]]] = None,
    pred_mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (15, 5),
    save_path: Optional[str] = None,
):
    """Visualize a RefCOCO-M sample with image, masks, and referring expressions.

    Args:
        image: Input image (H, W, 3) or (3, H, W)
        masks: List of ground truth masks
        texts: List of referring expressions
        bboxes: List of bounding boxes [x, y, w, h]
        pred_mask: Optional predicted mask for comparison
        title: Plot title
        figsize: Figure size
        save_path: Path to save the visualization

    Example:
        >>> from refcocom import RefCOCOMDataset, visualize_sample
        >>> dataset = RefCOCOMDataset(split='validation', return_raw=True)
        >>> sample = dataset[0]
        >>> visualize_sample(
        ...     sample['image'],
        ...     sample['masks'],
        ...     sample['texts'],
        ...     sample['bboxes']
        ... )
    """
    # Convert image to numpy
    if isinstance(image, torch.Tensor):
        if image.dim() == 3 and image.shape[0] == 3:  # (3, H, W)
            image = image.permute(1, 2, 0)
        image = image.cpu().numpy()

        # Denormalize if needed (check if values are in [-1, 1] range)
        if image.min() < 0:
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = image * std + mean
            image = np.clip(image, 0, 1)

    if isinstance(image, Image.Image):
        image = np.array(image) / 255.0

    # Ensure image is in [0, 1] range
    if image.max() > 1.0:
        image = image / 255.0

    # Determine number of subplots
    num_plots = 1  # Original image
    if masks and len(masks) > 0:
        num_plots += 1  # Ground truth mask
    if pred_mask is not None:
        num_plots += 1  # Predicted mask

    fig, axes = plt.subplots(1, num_plots, figsize=figsize)
    if num_plots == 1:
        axes = [axes]

    plot_idx = 0

    # Plot original image
    axes[plot_idx].imshow(image)
    axes[plot_idx].set_title('Original Image')
    axes[plot_idx].axis('off')

    # Draw bounding boxes on original image
    if bboxes:
        for bbox in bboxes:
            x, y, w, h = bbox
            rect = Rectangle((x, y), w, h, linewidth=2, edgecolor='red', facecolor='none')
            axes[plot_idx].add_patch(rect)

    # Add text annotations
    if texts:
        text_str = '\n'.join([f"{i+1}. {text}" for i, text in enumerate(texts[:5])])  # Show first 5
        axes[plot_idx].text(
            0.02, 0.98, text_str,
            transform=axes[plot_idx].transAxes,
            fontsize=9,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )

    plot_idx += 1

    # Plot ground truth mask
    if masks and len(masks) > 0:
        # Convert masks to numpy if needed
        mask_list = []
        for mask in masks:
            if isinstance(mask, torch.Tensor):
                mask = mask.cpu().numpy()
            mask_list.append(mask)

        # Combine multiple masks if present
        combined_mask = np.zeros_like(mask_list[0])
        for i, mask in enumerate(mask_list):
            combined_mask = np.maximum(combined_mask, mask * (i + 1))

        # Overlay mask on image
        overlay = image.copy()
        mask_colored = np.zeros_like(overlay)

        # Use different colors for different masks
        colors = plt.cm.rainbow(np.linspace(0, 1, len(mask_list)))
        for i, (mask, color) in enumerate(zip(mask_list, colors)):
            mask_binary = mask > 0.5
            mask_colored[mask_binary] = color[:3]

        alpha = 0.5
        overlay = (1 - alpha) * overlay + alpha * mask_colored

        axes[plot_idx].imshow(overlay)
        axes[plot_idx].set_title(f'Ground Truth ({len(masks)} mask(s))')
        axes[plot_idx].axis('off')
        plot_idx += 1

    # Plot predicted mask
    if pred_mask is not None:
        if isinstance(pred_mask, torch.Tensor):
            pred_mask = pred_mask.cpu().numpy()

        # Overlay predicted mask on image
        overlay = image.copy()
        mask_colored = np.zeros_like(overlay)
        mask_binary = pred_mask > 0.5
        mask_colored[mask_binary] = [1, 0, 0]  # Red for predictions

        alpha = 0.5
        overlay = (1 - alpha) * overlay + alpha * mask_colored

        axes[plot_idx].imshow(overlay)
        axes[plot_idx].set_title('Predicted Mask')
        axes[plot_idx].axis('off')

    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")

    plt.show()


def plot_predictions(
    image: Union[np.ndarray, torch.Tensor, Image.Image],
    gt_mask: Union[np.ndarray, torch.Tensor],
    pred_mask: Union[np.ndarray, torch.Tensor],
    text: str,
    iou_score: Optional[float] = None,
    figsize: Tuple[int, int] = (15, 5),
    save_path: Optional[str] = None,
):
    """Plot image with ground truth and predicted masks side by side.

    Args:
        image: Input image
        gt_mask: Ground truth mask
        pred_mask: Predicted mask
        text: Referring expression
        iou_score: Optional IoU score to display
        figsize: Figure size
        save_path: Path to save the visualization
    """
    # Convert to numpy
    if isinstance(image, torch.Tensor):
        if image.dim() == 3 and image.shape[0] == 3:
            image = image.permute(1, 2, 0)
        image = image.cpu().numpy()

        if image.min() < 0:
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = image * std + mean
            image = np.clip(image, 0, 1)

    if isinstance(image, Image.Image):
        image = np.array(image) / 255.0

    if image.max() > 1.0:
        image = image / 255.0

    if isinstance(gt_mask, torch.Tensor):
        gt_mask = gt_mask.cpu().numpy()
    if isinstance(pred_mask, torch.Tensor):
        pred_mask = pred_mask.cpu().numpy()

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Plot original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    axes[0].text(
        0.5, -0.1, f'"{text}"',
        transform=axes[0].transAxes,
        fontsize=10,
        ha='center',
        style='italic'
    )

    # Plot ground truth
    overlay_gt = image.copy()
    mask_colored = np.zeros_like(overlay_gt)
    mask_binary = gt_mask > 0.5
    mask_colored[mask_binary] = [0, 1, 0]  # Green for GT
    overlay_gt = 0.5 * overlay_gt + 0.5 * mask_colored

    axes[1].imshow(overlay_gt)
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')

    # Plot prediction
    overlay_pred = image.copy()
    mask_colored = np.zeros_like(overlay_pred)
    mask_binary = pred_mask > 0.5
    mask_colored[mask_binary] = [1, 0, 0]  # Red for prediction
    overlay_pred = 0.5 * overlay_pred + 0.5 * mask_colored

    axes[2].imshow(overlay_pred)
    title = 'Prediction'
    if iou_score is not None:
        title += f' (IoU: {iou_score:.3f})'
    axes[2].set_title(title)
    axes[2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Prediction plot saved to {save_path}")

    plt.show()


def plot_dataset_statistics(stats: dict, save_path: Optional[str] = None):
    """Plot dataset statistics.

    Args:
        stats: Statistics dictionary from dataset.get_statistics()
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Basic statistics
    basic_stats = [
        ('Total Samples', stats['total_samples']),
        ('Total Annotations', stats['total_annotations']),
        ('Total Texts', stats['total_texts']),
        ('Unique Categories', stats['num_categories']),
    ]

    axes[0, 0].axis('off')
    table_data = [[name, value] for name, value in basic_stats]
    table = axes[0, 0].table(
        cellText=table_data,
        colLabels=['Metric', 'Value'],
        cellLoc='left',
        loc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    axes[0, 0].set_title('Dataset Statistics', fontweight='bold', fontsize=12)

    # Average statistics
    avg_stats = [
        ('Avg Annotations/Sample', f"{stats['avg_annotations_per_sample']:.2f}"),
        ('Avg Texts/Sample', f"{stats['avg_texts_per_sample']:.2f}"),
    ]

    axes[0, 1].axis('off')
    table_data = [[name, value] for name, value in avg_stats]
    table = axes[0, 1].table(
        cellText=table_data,
        colLabels=['Metric', 'Value'],
        cellLoc='left',
        loc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    axes[0, 1].set_title('Average Statistics', fontweight='bold', fontsize=12)

    # Category distribution
    if 'categories' in stats and stats['categories']:
        categories = stats['categories']
        sorted_cats = sorted(categories.items(), key=lambda x: x[1], reverse=True)[:15]
        cat_names = [c[0] for c in sorted_cats]
        cat_counts = [c[1] for c in sorted_cats]

        axes[1, 0].barh(range(len(cat_names)), cat_counts)
        axes[1, 0].set_yticks(range(len(cat_names)))
        axes[1, 0].set_yticklabels(cat_names, fontsize=9)
        axes[1, 0].set_xlabel('Count')
        axes[1, 0].set_title('Top 15 Categories', fontweight='bold')
        axes[1, 0].invert_yaxis()

    # Distribution plot
    axes[1, 1].axis('off')
    info_text = f"Dataset: RefCOCO-M\n"
    info_text += f"Split: validation\n"
    info_text += f"Task: Referring Expression Segmentation\n\n"
    info_text += "This dataset contains refined annotations\n"
    info_text += "with improved segmentation masks."

    axes[1, 1].text(0.1, 0.5, info_text, fontsize=11, verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Statistics plot saved to {save_path}")

    plt.show()


def create_segmentation_overlay(
    image: Union[np.ndarray, Image.Image],
    mask: np.ndarray,
    color: Tuple[float, float, float] = (1.0, 0.0, 0.0),
    alpha: float = 0.5,
) -> np.ndarray:
    """Create an overlay of segmentation mask on image.

    Args:
        image: Input image
        mask: Binary mask
        color: RGB color tuple (values in [0, 1])
        alpha: Transparency of the mask

    Returns:
        Image with mask overlay as numpy array
    """
    if isinstance(image, Image.Image):
        image = np.array(image) / 255.0

    if image.max() > 1.0:
        image = image / 255.0

    # Create colored mask
    mask_colored = np.zeros_like(image)
    mask_binary = mask > 0.5
    mask_colored[mask_binary] = color

    # Blend
    overlay = (1 - alpha) * image + alpha * mask_colored

    return overlay
