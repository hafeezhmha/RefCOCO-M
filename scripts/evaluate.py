"""Evaluation script for RefCOCO-M models."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from refcocom.dataset import RefCOCOMDataset, collate_fn
from refcocom.metrics import SegmentationMetrics
from refcocom.models import BaselineModel


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate RefCOCO-M model')

    # Model arguments
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--clip-model', type=str, default='openai/clip-vit-base-patch32',
                        help='CLIP model used for training')

    # Data arguments
    parser.add_argument('--data-split', type=str, default='validation',
                        help='Dataset split to evaluate (default: validation)')
    parser.add_argument('--cache-dir', type=str, default=None,
                        help='Directory to cache the dataset')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Batch size for evaluation (default: 8)')

    # Evaluation arguments
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Threshold for binary mask (default: 0.5)')
    parser.add_argument('--iou-thresholds', type=float, nargs='+', default=[0.5, 0.7, 0.9],
                        help='IoU thresholds for accuracy computation')

    # Output arguments
    parser.add_argument('--output-dir', type=str, default='./eval_results',
                        help='Directory to save evaluation results')

    # Device
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use for evaluation')

    return parser.parse_args()


def load_model(checkpoint_path, clip_model_name, device):
    """Load model from checkpoint."""
    print(f"Loading model from {checkpoint_path}...")

    model = BaselineModel(clip_model_name=clip_model_name)

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch = checkpoint.get('epoch', 'unknown')
        print(f"Loaded checkpoint from epoch {epoch}")
    else:
        model.load_state_dict(checkpoint)
        print("Loaded checkpoint")

    model = model.to(device)
    model.eval()

    return model


@torch.no_grad()
def evaluate_model(model, dataloader, device, threshold, iou_thresholds):
    """Evaluate model on dataset."""
    metrics_tracker = SegmentationMetrics(iou_thresholds=iou_thresholds)

    print("\nEvaluating model...")
    pbar = tqdm(dataloader, desc='Evaluation')

    for batch in pbar:
        images = batch['images'].to(device)
        batch_size = images.shape[0]

        # Get first mask and text for each sample
        masks_batch = []
        texts_batch = []
        valid_indices = []

        for i in range(batch_size):
            if len(batch['masks'][i]) > 0 and len(batch['texts'][i]) > 0:
                masks_batch.append(batch['masks'][i][0])
                texts_batch.append(batch['texts'][i][0])
                valid_indices.append(i)

        if len(masks_batch) == 0:
            continue

        gt_masks = torch.stack([m.to(device) for m in masks_batch])
        images = images[valid_indices]

        # Forward pass
        pred_masks = model(images, texts_batch)

        # Update metrics
        for pred_mask, gt_mask in zip(pred_masks, gt_masks):
            metrics_tracker.update(
                pred_mask.squeeze(),
                gt_mask.squeeze(),
                threshold=threshold
            )

        # Update progress bar
        current_metrics = metrics_tracker.compute()
        pbar.set_postfix({
            'iou': f'{current_metrics["mean_iou"]:.4f}',
            'dice': f'{current_metrics["mean_dice"]:.4f}'
        })

    final_metrics = metrics_tracker.compute()
    return final_metrics


def main():
    """Main evaluation function."""
    args = parse_args()

    print(f"Device: {args.device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Dataset split: {args.data_split}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print("\nLoading dataset...")
    dataset = RefCOCOMDataset(
        split=args.data_split,
        cache_dir=args.cache_dir,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
    )

    print(f"Dataset size: {len(dataset)}")

    # Load model
    model = load_model(args.checkpoint, args.clip_model, args.device)

    # Evaluate
    metrics = evaluate_model(
        model,
        dataloader,
        args.device,
        args.threshold,
        args.iou_thresholds
    )

    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    for key, value in metrics.items():
        print(f"{key:20s}: {value:.4f}")
    print("="*60)

    # Save results
    results = {
        'checkpoint': str(args.checkpoint),
        'dataset_split': args.data_split,
        'num_samples': metrics.get('num_samples', len(dataset)),
        'threshold': args.threshold,
        'metrics': metrics,
    }

    results_path = output_dir / 'evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {results_path}")

    # Save summary
    summary_path = output_dir / 'summary.txt'
    with open(summary_path, 'w') as f:
        f.write("RefCOCO-M Evaluation Summary\n")
        f.write("="*60 + "\n\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Dataset Split: {args.data_split}\n")
        f.write(f"Num Samples: {metrics.get('num_samples', len(dataset))}\n")
        f.write(f"Threshold: {args.threshold}\n\n")
        f.write("Metrics:\n")
        f.write("-"*60 + "\n")
        for key, value in metrics.items():
            if key != 'num_samples':
                f.write(f"{key:20s}: {value:.4f}\n")

    print(f"Summary saved to: {summary_path}")


if __name__ == '__main__':
    main()
