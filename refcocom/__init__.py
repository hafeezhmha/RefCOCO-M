"""RefCOCO-M: A comprehensive toolkit for the RefCOCO-M dataset."""

__version__ = "0.1.0"

from refcocom.dataset import RefCOCOMDataset
from refcocom.metrics import compute_iou, evaluate_segmentation
from refcocom.visualization import visualize_sample, plot_predictions

__all__ = [
    "RefCOCOMDataset",
    "compute_iou",
    "evaluate_segmentation",
    "visualize_sample",
    "plot_predictions",
]
