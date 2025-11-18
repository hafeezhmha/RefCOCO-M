"""Training script for RefCOCO-M models."""

import argparse
import os
from datetime import datetime
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from refcocom.dataset import RefCOCOMDataset, collate_fn
from refcocom.metrics import SegmentationMetrics, compute_iou
from refcocom.models import BaselineModel


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train RefCOCO-M segmentation model')

    # Data arguments
    parser.add_argument('--data-split', type=str, default='validation',
                        help='Dataset split to use (default: validation)')
    parser.add_argument('--cache-dir', type=str, default=None,
                        help='Directory to cache the dataset')

    # Model arguments
    parser.add_argument('--model', type=str, default='baseline',
                        help='Model architecture (default: baseline)')
    parser.add_argument('--clip-model', type=str, default='openai/clip-vit-base-patch32',
                        help='CLIP model to use (default: openai/clip-vit-base-patch32)')
    parser.add_argument('--freeze-clip', action='store_true',
                        help='Freeze CLIP weights during training')

    # Training arguments
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Batch size for training (default: 8)')
    parser.add_argument('--num-epochs', type=int, default=10,
                        help='Number of training epochs (default: 10)')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate (default: 1e-4)')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                        help='Weight decay (default: 1e-4)')
    parser.add_argument('--loss-type', type=str, default='combined',
                        choices=['bce', 'dice', 'combined'],
                        help='Loss function type (default: combined)')

    # Logging and checkpointing
    parser.add_argument('--output-dir', type=str, default='./outputs',
                        help='Directory to save outputs (default: ./outputs)')
    parser.add_argument('--save-every', type=int, default=1,
                        help='Save checkpoint every N epochs (default: 1)')
    parser.add_argument('--log-every', type=int, default=10,
                        help='Log metrics every N batches (default: 10)')

    # Device
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use for training (default: cuda if available)')

    return parser.parse_args()


def train_epoch(model, dataloader, optimizer, device, loss_type, log_every):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    metrics_tracker = SegmentationMetrics()

    pbar = tqdm(dataloader, desc='Training')
    for batch_idx, batch in enumerate(pbar):
        # Get first annotation from each sample (simplified)
        images = batch['images'].to(device)
        batch_size = images.shape[0]

        # Get first mask and text for each sample
        masks_batch = []
        texts_batch = []

        for i in range(batch_size):
            if len(batch['masks'][i]) > 0 and len(batch['texts'][i]) > 0:
                masks_batch.append(batch['masks'][i][0])
                texts_batch.append(batch['texts'][i][0])
            else:
                # Skip samples without annotations
                continue

        if len(masks_batch) == 0:
            continue

        # Convert masks to tensor and move to device
        gt_masks = torch.stack([m.to(device) for m in masks_batch])
        if gt_masks.dim() == 3:
            gt_masks = gt_masks.unsqueeze(1)

        # Adjust images if batch size changed
        images = images[:len(masks_batch)]

        # Forward pass
        pred_masks = model(images, texts_batch)

        # Compute loss
        loss_dict = model.compute_loss(pred_masks, gt_masks, loss_type=loss_type)
        loss = loss_dict['loss']

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Update metrics
        total_loss += loss.item()
        for pred_mask, gt_mask in zip(pred_masks, gt_masks):
            metrics_tracker.update(pred_mask.squeeze(), gt_mask.squeeze())

        # Log progress
        if (batch_idx + 1) % log_every == 0:
            avg_loss = total_loss / (batch_idx + 1)
            current_metrics = metrics_tracker.compute()
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'iou': f'{current_metrics["mean_iou"]:.4f}'
            })

    avg_loss = total_loss / len(dataloader)
    final_metrics = metrics_tracker.compute()

    return avg_loss, final_metrics


@torch.no_grad()
def validate(model, dataloader, device, loss_type):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    metrics_tracker = SegmentationMetrics()

    pbar = tqdm(dataloader, desc='Validation')
    for batch in pbar:
        images = batch['images'].to(device)
        batch_size = images.shape[0]

        # Get first mask and text for each sample
        masks_batch = []
        texts_batch = []

        for i in range(batch_size):
            if len(batch['masks'][i]) > 0 and len(batch['texts'][i]) > 0:
                masks_batch.append(batch['masks'][i][0])
                texts_batch.append(batch['texts'][i][0])
            else:
                continue

        if len(masks_batch) == 0:
            continue

        gt_masks = torch.stack([m.to(device) for m in masks_batch])
        if gt_masks.dim() == 3:
            gt_masks = gt_masks.unsqueeze(1)

        images = images[:len(masks_batch)]

        # Forward pass
        pred_masks = model(images, texts_batch)

        # Compute loss
        loss_dict = model.compute_loss(pred_masks, gt_masks, loss_type=loss_type)
        loss = loss_dict['loss']

        total_loss += loss.item()

        # Update metrics
        for pred_mask, gt_mask in zip(pred_masks, gt_masks):
            metrics_tracker.update(pred_mask.squeeze(), gt_mask.squeeze())

    avg_loss = total_loss / len(dataloader)
    final_metrics = metrics_tracker.compute()

    return avg_loss, final_metrics


def main():
    """Main training function."""
    args = parse_args()

    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(args.output_dir) / f'train_{timestamp}'
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_dir}")
    print(f"Device: {args.device}")

    # Save arguments
    with open(output_dir / 'args.txt', 'w') as f:
        for arg, value in vars(args).items():
            f.write(f'{arg}: {value}\n')

    # Load dataset
    print("\nLoading dataset...")
    dataset = RefCOCOMDataset(
        split=args.data_split,
        cache_dir=args.cache_dir,
    )

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
    )

    print(f"Dataset size: {len(dataset)}")
    print(f"Number of batches: {len(dataloader)}")

    # Create model
    print("\nCreating model...")
    model = BaselineModel(
        clip_model_name=args.clip_model,
        freeze_clip=args.freeze_clip,
    )
    model = model.to(args.device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Training loop
    print("\nStarting training...")
    best_iou = 0.0

    for epoch in range(args.num_epochs):
        print(f"\nEpoch {epoch + 1}/{args.num_epochs}")

        # Train
        train_loss, train_metrics = train_epoch(
            model, dataloader, optimizer, args.device, args.loss_type, args.log_every
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train IoU: {train_metrics['mean_iou']:.4f}")
        print(f"Train Dice: {train_metrics['mean_dice']:.4f}")

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0:
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'train_metrics': train_metrics,
            }

            checkpoint_path = output_dir / f'checkpoint_epoch_{epoch + 1}.pt'
            torch.save(checkpoint, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")

            # Save best model
            if train_metrics['mean_iou'] > best_iou:
                best_iou = train_metrics['mean_iou']
                best_path = output_dir / 'best_model.pt'
                torch.save(checkpoint, best_path)
                print(f"Saved best model (IoU: {best_iou:.4f})")

    print("\nTraining completed!")
    print(f"Best IoU: {best_iou:.4f}")
    print(f"Outputs saved to: {output_dir}")


if __name__ == '__main__':
    main()
