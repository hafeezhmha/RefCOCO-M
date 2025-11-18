# RefCOCO-M Dataset Information

## Official Dataset Details

**Source**: [HuggingFace - moondream/refcoco-m](https://huggingface.co/datasets/moondream/refcoco-m)

## Dataset Overview

RefCOCO-M is a cleaned version of the RefCOCO (UNC) validation split, addressing two critical issues:

1. **Poor Mask Quality**: Modern segmentation models now produce masks more accurate than the original ground-truth annotations, making RefCOCO unreliable for precise evaluation.
2. **Problematic Referring Expressions**: Some expressions in the original dataset were harmful or inappropriate.

RefCOCO-M provides improved segmentation masks and cleaned referring expressions, making it suitable for modern referring expression segmentation evaluation.

### Visual Comparison

![RefCOCO vs RefCOCO-M Comparison](../assets/images/refcoco_comparison.png)

*Comparison of original RefCOCO (top row) vs RefCOCO-M (bottom row) segmentation masks. RefCOCO-M shows significantly improved mask quality with better boundary precision and object coverage.*

## Dataset Statistics

- **Total Samples**: 1,190 rows (validation split only)
- **Language**: English
- **License**: MIT
- **Source Images**: COCO train2014 dataset
- **Image Dimensions**: 299-640px width (variable)
- **Format**: Parquet (auto-converted)

## Data Structure

### Top-Level Fields

```python
{
    'split': str,           # Dataset split ('validation')
    'image': bytes,         # Image data (encoded as bytes)
    'image_id': int,        # COCO image identifier
    'file_name': str,       # Original COCO filename (31 characters)
    'samples': List[Dict],  # Array of annotation objects (see below)
}
```

### Sample Object Structure

Each image can have multiple annotation samples:

```python
{
    'id': int,                    # Sample identifier
    'image_id': int,              # Reference to parent image
    'category': str,              # Object category (e.g., 'person', 'car')
    'supercategory': str,         # Higher-level category
    'label': Optional[str],       # Additional label (nullable)
    'sentences': List[str],       # Multiple referring expressions (1-7 per sample)
    'bbox': List[float],          # Bounding box [x, y, width, height]
    'mask': {                     # RLE-encoded segmentation mask
        'counts': str,            # RLE counts
        'size': List[int]         # Mask dimensions [height, width]
    }
}
```

## Object Categories

The dataset includes diverse object categories organized by supercategory:

- **person**: People in various poses and activities
- **animal**: Cats, dogs, birds, horses, sheep, cows, elephants, bears, zebras, giraffes
- **vehicle**: Cars, motorcycles, airplanes, buses, trains, trucks, boats
- **furniture**: Chairs, couches, tables, beds, benches
- **kitchen**: Sinks, refrigerators, ovens, microwaves, toasters
- **food**: Pizza, cakes, sandwiches, fruits, vegetables
- **electronics**: TVs, laptops, keyboards, cell phones, remotes
- **appliances**: Refrigerators, microwaves, ovens, toasters, blenders
- **accessories**: Handbags, umbrellas, ties, backpacks, suitcases

## Referring Expression Characteristics

Referring expressions in RefCOCO-M typically include:

- **Spatial descriptions**: "left", "right", "top", "bottom", "middle", "center"
- **Relative positioning**: "next to", "behind", "in front of", "between"
- **Appearance details**: Colors, sizes, distinctive features
- **Contextual information**: Actions, poses, relationships with other objects

### Examples:
- "person on the left"
- "red car in the middle"
- "pizza slice on the right side of the plate"
- "cat sitting on the couch"
- "umbrella held by the person in blue"

## Mask Format

Segmentation masks are encoded using **Run-Length Encoding (RLE)** from the COCO format:

```python
{
    'counts': str,        # RLE-encoded binary mask
    'size': [H, W]        # Original mask dimensions
}
```

To decode RLE masks, use `pycocotools`:

```python
from pycocotools import mask as mask_utils

# Decode RLE to binary mask
rle = {'counts': '...', 'size': [height, width]}
binary_mask = mask_utils.decode(rle)  # Returns numpy array (H, W)
```

## Dataset Loading

### Using HuggingFace Datasets

```python
from datasets import load_dataset

# Load validation split
dataset = load_dataset("moondream/refcoco-m", split="validation")

# Access a sample
sample = dataset[0]
print(f"Image ID: {sample['image_id']}")
print(f"Filename: {sample['file_name']}")
print(f"Number of annotations: {len(sample['samples'])}")
```

### Using RefCOCO-M Toolkit

```python
from refcocom import RefCOCOMDataset

# Load with automatic processing
dataset = RefCOCOMDataset(split='validation')

# Access a sample (returns processed tensors)
sample = dataset[0]
print(f"Image shape: {sample['image'].shape}")
print(f"Masks: {len(sample['masks'])}")
print(f"Texts: {sample['texts']}")
```

## Citation

If you use RefCOCO-M in your research, please cite:

### RefCOCO-M Dataset
```bibtex
@misc{moondream-refcoco-m,
  title={RefCOCO-M: Refined RefCOCO with Improved Annotations},
  author={Moondream Team},
  year={2024},
  url={https://huggingface.co/datasets/moondream/refcoco-m},
  note={MIT License}
}
```

### Original RefCOCO Dataset
```bibtex
@inproceedings{yu2016modeling,
  title={Modeling context in referring expressions},
  author={Yu, Licheng and Poirson, Patrick and Yang, Shan and Berg, Alexander C and Berg, Tamara L},
  booktitle={European Conference on Computer Vision},
  pages={69--85},
  year={2016},
  organization={Springer},
  note={ArXiv: 1603.06180}
}
```

## Key Differences from Original RefCOCO

| Aspect | Original RefCOCO | RefCOCO-M |
|--------|-----------------|-----------|
| Mask Quality | Lower quality, outdated | High quality, modern annotations |
| Split Available | train, val, testA, testB | validation only |
| Referring Expressions | Some problematic expressions | Cleaned and filtered |
| Purpose | General benchmark | Precise segmentation evaluation |
| Annotations | ~142K expressions | 1,190 curated samples |

## Important Notes

1. **Validation Split Only**: RefCOCO-M currently provides only the validation split. For training, you may need to use the original RefCOCO train split or other datasets.

2. **Improved Masks**: The segmentation masks in RefCOCO-M are significantly more accurate than the original RefCOCO validation split, making it more reliable for evaluation.

3. **Multiple Expressions per Object**: Each annotated object has multiple (1-7) referring expressions, enabling robust evaluation across different linguistic formulations.

4. **COCO Image IDs**: Image IDs correspond to the COCO train2014 dataset, allowing cross-referencing with other COCO-based datasets.

## Usage Recommendations

### For Evaluation
- Use RefCOCO-M for precise segmentation quality assessment
- Report metrics on RefCOCO-M in addition to or instead of original RefCOCO validation
- Compare results with baseline models on the same split

### For Training
- Consider using original RefCOCO train split for training
- Fine-tune on RefCOCO-M if available
- Use data augmentation to increase training data diversity

### For Benchmarking
- Report all standard metrics (IoU, Dice, Accuracy@K)
- Include per-category breakdowns if relevant
- Compare against published baselines

## Additional Resources

- **Dataset Page**: https://huggingface.co/datasets/moondream/refcoco-m
- **Moondream Organization**: https://huggingface.co/moondream
- **Original RefCOCO Paper**: https://arxiv.org/abs/1603.06180
- **COCO Dataset**: https://cocodataset.org/

## License

RefCOCO-M is released under the **MIT License**, making it freely available for research and commercial use.

---

**Last Updated**: 2025
**Dataset Version**: 1.0
**Maintained by**: Moondream Team
