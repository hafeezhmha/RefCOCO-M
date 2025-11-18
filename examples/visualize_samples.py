"""Example script for visualizing multiple samples from RefCOCO-M."""

import argparse
import random

from refcocom import RefCOCOMDataset, visualize_sample
from refcocom.visualization import plot_dataset_statistics


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Visualize RefCOCO-M samples')
    parser.add_argument('--num-samples', type=int, default=5,
                        help='Number of samples to visualize (default: 5)')
    parser.add_argument('--random', action='store_true',
                        help='Select random samples instead of first N')
    parser.add_argument('--show-stats', action='store_true',
                        help='Show dataset statistics')
    return parser.parse_args()


def main():
    """Main visualization function."""
    args = parse_args()

    print("RefCOCO-M Visualization Example")
    print("="*60)

    # Load dataset
    print("\nLoading dataset...")
    dataset = RefCOCOMDataset(split='validation', return_raw=True)
    print(f"Dataset size: {len(dataset)} samples")

    # Show statistics if requested
    if args.show_stats:
        print("\nComputing dataset statistics...")
        stats = dataset.get_statistics()
        plot_dataset_statistics(stats)

    # Select samples to visualize
    if args.random:
        indices = random.sample(range(len(dataset)), min(args.num_samples, len(dataset)))
        print(f"\nVisualizing {len(indices)} random samples...")
    else:
        indices = range(min(args.num_samples, len(dataset)))
        print(f"\nVisualizing first {len(indices)} samples...")

    # Visualize samples
    for i, idx in enumerate(indices):
        print(f"\nSample {i+1}/{len(indices)} (index {idx}):")
        sample = dataset[idx]

        print(f"  Image ID: {sample['image_id']}")
        print(f"  Image size: {sample['width']}x{sample['height']}")
        print(f"  Number of masks: {len(sample['masks'])}")
        print(f"  Number of texts: {len(sample['texts'])}")

        if sample['texts']:
            print(f"  Referring expressions:")
            for j, text in enumerate(sample['texts'][:3]):
                print(f"    {j+1}. {text}")

        visualize_sample(
            image=sample['image'],
            masks=sample['masks'],
            texts=sample['texts'],
            bboxes=sample['bboxes'],
            title=f"Sample {idx} - Image ID: {sample['image_id']}"
        )

    print("\n" + "="*60)
    print("Visualization complete!")


if __name__ == '__main__':
    main()
