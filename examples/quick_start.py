"""Quick start example for RefCOCO-M dataset."""

from refcocom import RefCOCOMDataset, visualize_sample


def main():
    """Quick start example."""
    print("RefCOCO-M Quick Start Example")
    print("="*60)

    # Load dataset
    print("\n1. Loading dataset...")
    dataset = RefCOCOMDataset(split='validation', return_raw=True)
    print(f"   Dataset size: {len(dataset)} samples")

    # Get a sample
    print("\n2. Getting a sample...")
    sample = dataset[0]
    print(f"   Image size: {sample['width']}x{sample['height']}")
    print(f"   Number of masks: {len(sample['masks'])}")
    print(f"   Number of texts: {len(sample['texts'])}")

    # Print referring expressions
    print("\n3. Referring expressions:")
    for i, text in enumerate(sample['texts'][:3]):  # Show first 3
        print(f"   {i+1}. {text}")

    # Visualize
    print("\n4. Visualizing sample...")
    visualize_sample(
        image=sample['image'],
        masks=sample['masks'],
        texts=sample['texts'],
        bboxes=sample['bboxes'],
        title=f"Sample {sample['image_id']}"
    )

    # Get dataset statistics
    print("\n5. Computing dataset statistics...")
    stats = dataset.get_statistics()
    print(f"   Total samples: {stats['total_samples']}")
    print(f"   Total annotations: {stats['total_annotations']}")
    print(f"   Avg annotations per sample: {stats['avg_annotations_per_sample']:.2f}")
    print(f"   Number of categories: {stats['num_categories']}")

    print("\n" + "="*60)
    print("Quick start complete!")


if __name__ == '__main__':
    main()
