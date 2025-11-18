"""Unit tests for RefCOCO-M dataset."""

import pytest
import torch

from refcocom import RefCOCOMDataset


def test_dataset_loading():
    """Test basic dataset loading."""
    dataset = RefCOCOMDataset(split='validation', return_raw=True)
    assert len(dataset) > 0, "Dataset should not be empty"


def test_dataset_getitem():
    """Test getting items from dataset."""
    dataset = RefCOCOMDataset(split='validation', return_raw=True)
    sample = dataset[0]

    # Check required keys
    assert 'image' in sample
    assert 'masks' in sample
    assert 'texts' in sample
    assert 'bboxes' in sample
    assert 'image_id' in sample
    assert 'width' in sample
    assert 'height' in sample


def test_dataset_transforms():
    """Test dataset with transforms."""
    dataset = RefCOCOMDataset(split='validation', return_raw=False)
    sample = dataset[0]

    # Check that image is transformed to tensor
    assert isinstance(sample['image'], torch.Tensor)
    assert sample['image'].dim() == 3  # (C, H, W)
    assert sample['image'].shape[0] == 3  # RGB


def test_dataset_statistics():
    """Test dataset statistics computation."""
    dataset = RefCOCOMDataset(split='validation', return_raw=True)
    stats = dataset.get_statistics()

    # Check required statistics
    assert 'total_samples' in stats
    assert 'total_annotations' in stats
    assert 'num_categories' in stats
    assert stats['total_samples'] > 0


def test_collate_fn():
    """Test custom collate function."""
    from refcocom.dataset import collate_fn

    dataset = RefCOCOMDataset(split='validation', return_raw=False)

    # Get a few samples
    samples = [dataset[i] for i in range(2)]

    # Test collate
    batch = collate_fn(samples)

    assert 'images' in batch
    assert 'masks' in batch
    assert 'texts' in batch
    assert isinstance(batch['images'], torch.Tensor)
    assert batch['images'].shape[0] == 2  # Batch size


if __name__ == '__main__':
    pytest.main([__file__])
