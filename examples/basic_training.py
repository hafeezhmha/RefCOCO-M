"""Basic training example for RefCOCO-M."""

import torch
from torch.utils.data import DataLoader

from refcocom import RefCOCOMDataset
from refcocom.dataset import collate_fn
from refcocom.metrics import SegmentationMetrics
from refcocom.models import BaselineModel


def main():
    """Basic training example."""
    print("RefCOCO-M Basic Training Example")
    print("="*60)

    # Configuration
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    batch_size = 4
    num_epochs = 2
    lr = 1e-4

    print(f"\nConfiguration:")
    print(f"  Device: {device}")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Learning rate: {lr}")

    # Load dataset
    print("\n1. Loading dataset...")
    dataset = RefCOCOMDataset(split='validation')
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
    )
    print(f"   Dataset size: {len(dataset)}")
    print(f"   Batches per epoch: {len(dataloader)}")

    # Create model
    print("\n2. Creating model...")
    model = BaselineModel(
        clip_model_name='openai/clip-vit-base-patch32',
        freeze_clip=True,  # Freeze CLIP for faster training
    )
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")

    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # Training loop
    print("\n3. Training...")
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        model.train()

        epoch_loss = 0.0
        metrics_tracker = SegmentationMetrics()
        num_batches = 0

        for batch_idx, batch in enumerate(dataloader):
            # Get data
            images = batch['images'].to(device)
            batch_size_current = images.shape[0]

            # Get first mask and text for each sample (simplified)
            masks_batch = []
            texts_batch = []

            for i in range(batch_size_current):
                if len(batch['masks'][i]) > 0 and len(batch['texts'][i]) > 0:
                    masks_batch.append(batch['masks'][i][0])
                    texts_batch.append(batch['texts'][i][0])

            if len(masks_batch) == 0:
                continue

            gt_masks = torch.stack([m.to(device) for m in masks_batch])
            if gt_masks.dim() == 3:
                gt_masks = gt_masks.unsqueeze(1)

            images = images[:len(masks_batch)]

            # Forward pass
            pred_masks = model(images, texts_batch)

            # Compute loss
            loss_dict = model.compute_loss(pred_masks, gt_masks, loss_type='combined')
            loss = loss_dict['loss']

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Track metrics
            epoch_loss += loss.item()
            for pred_mask, gt_mask in zip(pred_masks, gt_masks):
                metrics_tracker.update(pred_mask.squeeze(), gt_mask.squeeze())

            num_batches += 1

            # Print progress
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(dataloader):
                avg_loss = epoch_loss / num_batches
                current_metrics = metrics_tracker.compute()
                print(f"  Batch {batch_idx + 1}/{len(dataloader)} - "
                      f"Loss: {avg_loss:.4f}, IoU: {current_metrics['mean_iou']:.4f}")

        # Epoch summary
        final_metrics = metrics_tracker.compute()
        print(f"\nEpoch {epoch + 1} Summary:")
        print(f"  Loss: {epoch_loss / num_batches:.4f}")
        print(f"  Mean IoU: {final_metrics['mean_iou']:.4f}")
        print(f"  Mean Dice: {final_metrics['mean_dice']:.4f}")

    print("\n" + "="*60)
    print("Training complete!")
    print("\nNote: This is a minimal training example.")
    print("For full training, use scripts/train.py")


if __name__ == '__main__':
    main()
