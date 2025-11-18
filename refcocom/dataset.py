"""RefCOCO-M Dataset loader."""

import io
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset
from torchvision import transforms


class RefCOCOMDataset(Dataset):
    """PyTorch Dataset for RefCOCO-M.

    RefCOCO-M is a refined version of the RefCOCO validation split with improved
    segmentation masks and cleaned referring expressions for referring expression
    segmentation tasks.

    Args:
        split: Dataset split to load ('validation' or 'train')
        transform: Optional transform to apply to images
        return_raw: If True, return raw data without processing
        cache_dir: Directory to cache the dataset

    Example:
        >>> dataset = RefCOCOMDataset(split='validation')
        >>> image, mask, text, bbox = dataset[0]
        >>> print(f"Text: {text}")
        >>> print(f"Image shape: {image.shape}")
    """

    def __init__(
        self,
        split: str = "validation",
        transform: Optional[Callable] = None,
        return_raw: bool = False,
        cache_dir: Optional[str] = None,
    ):
        super().__init__()
        self.split = split
        self.transform = transform
        self.return_raw = return_raw

        # Load dataset from HuggingFace
        print(f"Loading RefCOCO-M {split} split from HuggingFace...")
        self.dataset = load_dataset(
            "moondream/refcoco-m",
            split=split,
            cache_dir=cache_dir,
        )
        print(f"Loaded {len(self.dataset)} samples.")

        # Default transform if none provided
        if self.transform is None and not self.return_raw:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.dataset)

    def decode_rle_mask(self, rle: Dict[str, Any], height: int, width: int) -> np.ndarray:
        """Decode RLE-encoded mask to binary mask.

        Args:
            rle: RLE-encoded mask dictionary
            height: Image height
            width: Image width

        Returns:
            Binary mask as numpy array
        """
        rle['size'] = [height, width]
        mask = mask_utils.decode(rle)
        return mask

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a sample from the dataset.

        Args:
            idx: Sample index

        Returns:
            Dictionary containing:
                - image: PIL Image or transformed tensor
                - masks: List of binary masks
                - texts: List of referring expressions
                - bboxes: List of bounding boxes [x, y, w, h]
                - image_id: Image identifier
                - category: Object category
        """
        sample = self.dataset[idx]

        # Load image
        if isinstance(sample['image'], bytes):
            image = Image.open(io.BytesIO(sample['image'])).convert('RGB')
        else:
            image = sample['image'].convert('RGB')

        width, height = image.size

        # Process annotations
        annotations = sample.get('samples', [])

        masks = []
        texts = []
        bboxes = []
        categories = []

        for ann in annotations:
            # Decode mask
            if 'segmentation' in ann:
                mask = self.decode_rle_mask(ann['segmentation'], height, width)
                masks.append(mask)

            # Get referring expressions
            if 'sentences' in ann:
                for sent in ann['sentences']:
                    texts.append(sent['sent'])

            # Get bounding box
            if 'bbox' in ann:
                bboxes.append(ann['bbox'])

            # Get category
            if 'category' in ann:
                categories.append(ann['category'])

        # Return raw data if requested
        if self.return_raw:
            return {
                'image': image,
                'masks': masks,
                'texts': texts,
                'bboxes': bboxes,
                'categories': categories,
                'image_id': sample.get('image_id', idx),
                'width': width,
                'height': height,
            }

        # Apply transforms
        if self.transform:
            image_tensor = self.transform(image)
        else:
            image_tensor = transforms.ToTensor()(image)

        # Convert masks to tensors
        mask_tensors = [torch.from_numpy(mask).float() for mask in masks]

        # Convert bboxes to tensors
        bbox_tensors = [torch.tensor(bbox, dtype=torch.float32) for bbox in bboxes]

        return {
            'image': image_tensor,
            'masks': mask_tensors,
            'texts': texts,
            'bboxes': bbox_tensors,
            'categories': categories,
            'image_id': sample.get('image_id', idx),
            'width': width,
            'height': height,
        }

    def get_image_by_id(self, image_id: int) -> Optional[Dict[str, Any]]:
        """Get sample by image ID.

        Args:
            image_id: Image identifier

        Returns:
            Sample dictionary or None if not found
        """
        for idx in range(len(self)):
            sample = self.dataset[idx]
            if sample.get('image_id') == image_id:
                return self[idx]
        return None

    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics.

        Returns:
            Dictionary with dataset statistics
        """
        total_samples = len(self)
        total_annotations = 0
        total_texts = 0
        categories_count = {}

        for idx in range(total_samples):
            sample = self.dataset[idx]
            annotations = sample.get('samples', [])
            total_annotations += len(annotations)

            for ann in annotations:
                if 'sentences' in ann:
                    total_texts += len(ann['sentences'])

                if 'category' in ann:
                    cat = ann['category']
                    categories_count[cat] = categories_count.get(cat, 0) + 1

        return {
            'total_samples': total_samples,
            'total_annotations': total_annotations,
            'total_texts': total_texts,
            'avg_annotations_per_sample': total_annotations / total_samples if total_samples > 0 else 0,
            'avg_texts_per_sample': total_texts / total_samples if total_samples > 0 else 0,
            'categories': categories_count,
            'num_categories': len(categories_count),
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collate function for RefCOCOM dataset.

    Args:
        batch: List of samples

    Returns:
        Batched dictionary
    """
    images = torch.stack([item['image'] for item in batch])

    # Keep masks, texts, and bboxes as lists since they have variable lengths
    masks = [item['masks'] for item in batch]
    texts = [item['texts'] for item in batch]
    bboxes = [item['bboxes'] for item in batch]
    categories = [item['categories'] for item in batch]
    image_ids = [item['image_id'] for item in batch]
    widths = [item['width'] for item in batch]
    heights = [item['height'] for item in batch]

    return {
        'images': images,
        'masks': masks,
        'texts': texts,
        'bboxes': bboxes,
        'categories': categories,
        'image_ids': image_ids,
        'widths': widths,
        'heights': heights,
    }
