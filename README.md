# RefCOCO-M Toolkit

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](https://github.com/hafeezhmha/RefCOCO-M/releases)

> A comprehensive PyTorch toolkit for the RefCOCO-M dataset - the modernized version of RefCOCO with improved segmentation masks for referring expression segmentation tasks.

> **⚠️ Note:** This is v0.1.0 - a simple baseline implementation to get started with RefCOCO-M. More advanced architectures (cross-attention, FPN decoder, Swin Transformer) are planned for future releases. See the [Roadmap](#️-roadmap) for details.

## 🎯 What is RefCOCO-M?

RefCOCO-M is a refined version of the RefCOCO (UNC) validation split, addressing quality issues in the original benchmark:

- **Improved Segmentation Masks**: Modern, high-quality instance masks replacing outdated annotations
- **Cleaned Referring Expressions**: Filtered and improved natural language descriptions
- **1,190 Validation Samples**: Carefully curated for reliable evaluation
- **Benchmark Dataset**: For referring expression segmentation research

### Quality Improvement

<div align="center">
  <img src="assets/images/refcoco_comparison.png" alt="RefCOCO vs RefCOCO-M Comparison" width="600">
  <p><i>Comparison of original RefCOCO (top) vs RefCOCO-M (bottom) segmentation masks. Notice the significantly improved mask quality and precision in RefCOCO-M.</i></p>
</div>

## ✨ Features

This toolkit provides everything you need to work with RefCOCO-M:

- 🔄 **Easy Data Loading**: PyTorch Dataset with HuggingFace integration
- 📊 **Evaluation Metrics**: IoU, Dice, Precision, Recall, and more
- 🎨 **Visualization Tools**: Beautiful plots for images, masks, and predictions
- 🤖 **Baseline Model**: CLIP-based model for referring expression segmentation
- 🚀 **Training Scripts**: Complete training, inference, and evaluation pipelines
- 📚 **Examples**: Quick start guides and tutorials

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/hafeezhmha/RefCOCO-M.git
cd RefCOCO-M

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Basic Usage

```python
from refcocom import RefCOCOMDataset, visualize_sample

# Load dataset
dataset = RefCOCOMDataset(split='validation', return_raw=True)
print(f"Dataset size: {len(dataset)}")

# Get a sample
sample = dataset[0]
print(f"Referring expressions: {sample['texts']}")

# Visualize
visualize_sample(
    image=sample['image'],
    masks=sample['masks'],
    texts=sample['texts'],
    bboxes=sample['bboxes']
)
```

See [`examples/quick_start.py`](examples/quick_start.py) for more details.

## 📖 Usage Guide

### Dataset Loading

```python
from refcocom import RefCOCOMDataset
from torch.utils.data import DataLoader
from refcocom.dataset import collate_fn

# Create dataset
dataset = RefCOCOMDataset(
    split='validation',
    transform=None,  # Use default transforms
    return_raw=False,  # Return processed tensors
)

# Create dataloader
dataloader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=4,
)

# Get dataset statistics
stats = dataset.get_statistics()
print(f"Total samples: {stats['total_samples']}")
print(f"Categories: {stats['num_categories']}")
```

### Training a Model

```bash
# Basic training
python scripts/train.py \
    --batch-size 8 \
    --num-epochs 10 \
    --lr 1e-4 \
    --output-dir ./outputs

# Training with frozen CLIP
python scripts/train.py \
    --batch-size 16 \
    --freeze-clip \
    --num-epochs 20 \
    --loss-type combined
```

Or use the Python API:

```python
from refcocom.models import BaselineModel
import torch

# Create model
model = BaselineModel(
    clip_model_name='openai/clip-vit-base-patch32',
    freeze_clip=False,
)

# Training loop (simplified)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

for images, texts, gt_masks in dataloader:
    pred_masks = model(images, texts)
    loss_dict = model.compute_loss(pred_masks, gt_masks)

    loss = loss_dict['loss']
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

See [`examples/basic_training.py`](examples/basic_training.py) for a complete example.

### Inference

```bash
# Run inference on a single image
python scripts/infer.py \
    --checkpoint ./outputs/best_model.pt \
    --image ./path/to/image.jpg \
    --text "person wearing red shirt" \
    --output ./result.png
```

Or use the Python API:

```python
from refcocom.models import BaselineModel
import torch
from PIL import Image

# Load model
model = BaselineModel()
checkpoint = torch.load('checkpoint.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Run inference
image = load_and_preprocess_image('image.jpg')
pred_mask = model(image, ["person wearing red shirt"])
```

### Evaluation

```bash
# Evaluate a trained model
python scripts/evaluate.py \
    --checkpoint ./outputs/best_model.pt \
    --data-split validation \
    --batch-size 16 \
    --output-dir ./eval_results
```

The evaluation script computes:
- Mean IoU (Intersection over Union)
- Dice Score
- Precision and Recall
- Accuracy@0.5, Accuracy@0.7, Accuracy@0.9

### Visualization

```python
from refcocom import visualize_sample, plot_predictions
from refcocom.visualization import plot_dataset_statistics

# Visualize a dataset sample
visualize_sample(
    image=image,
    masks=gt_masks,
    texts=referring_expressions,
    bboxes=bounding_boxes,
    save_path='sample.png'
)

# Compare prediction with ground truth
plot_predictions(
    image=image,
    gt_mask=gt_mask,
    pred_mask=pred_mask,
    text="person on the left",
    iou_score=0.85,
    save_path='prediction.png'
)

# Plot dataset statistics
stats = dataset.get_statistics()
plot_dataset_statistics(stats, save_path='stats.png')
```

## 📊 Evaluation Metrics

The toolkit includes comprehensive metrics for segmentation evaluation:

```python
from refcocom.metrics import (
    compute_iou,
    compute_dice_score,
    compute_precision_recall,
    evaluate_segmentation,
    SegmentationMetrics
)

# Single prediction
iou = compute_iou(pred_mask, gt_mask)
dice = compute_dice_score(pred_mask, gt_mask)
pr = compute_precision_recall(pred_mask, gt_mask)

# Multiple predictions
metrics = evaluate_segmentation(
    pred_masks=[pred1, pred2, ...],
    gt_masks=[gt1, gt2, ...],
    iou_thresholds=[0.5, 0.7, 0.9]
)
print(f"Mean IoU: {metrics['mean_iou']:.4f}")
print(f"Accuracy@0.5: {metrics['accuracy@0.5']:.4f}")

# Accumulate metrics over batches
tracker = SegmentationMetrics()
for pred, gt in zip(predictions, ground_truths):
    tracker.update(pred, gt)
final_metrics = tracker.compute()
```

## 🏗️ Model Architecture

The baseline model uses a simple but effective architecture:

1. **CLIP Vision Encoder**: Extracts visual features from images
2. **CLIP Text Encoder**: Encodes referring expressions
3. **Cross-Modal Fusion**: Combines vision and language features
4. **Segmentation Decoder**: Upsampling network to generate masks

```python
from refcocom.models import BaselineModel

model = BaselineModel(
    clip_model_name='openai/clip-vit-base-patch32',
    freeze_clip=False,  # Fine-tune CLIP
    decoder_channels=256,  # Decoder hidden dimension
)

# Forward pass
pred_masks = model(images, texts)

# Compute loss
loss_dict = model.compute_loss(pred_masks, gt_masks, loss_type='combined')
```

## 📁 Project Structure

```
RefCOCO-M/
├── refcocom/              # Core package
│   ├── __init__.py
│   ├── dataset.py        # Dataset loader
│   ├── metrics.py        # Evaluation metrics
│   ├── visualization.py  # Visualization utilities
│   └── models/           # Model implementations
│       ├── __init__.py
│       └── baseline.py   # Baseline model
├── scripts/              # Standalone scripts
│   ├── train.py         # Training script
│   ├── evaluate.py      # Evaluation script
│   └── infer.py         # Inference script
├── examples/            # Usage examples
│   ├── quick_start.py
│   ├── visualize_samples.py
│   └── basic_training.py
├── tests/               # Unit tests
├── requirements.txt     # Dependencies
├── setup.py            # Package setup
├── LICENSE             # MIT License
└── README.md           # This file
```

## 🎓 Examples

### Example 1: Data Exploration

```bash
python examples/quick_start.py
```

### Example 2: Visualize Multiple Samples

```bash
python examples/visualize_samples.py --num-samples 10 --random --show-stats
```

### Example 3: Basic Training

```bash
python examples/basic_training.py
```

## 📊 Dataset Statistics

RefCOCO-M validation split contains:
- **1,190 images** with high-quality annotations (from COCO train2014)
- **Multiple referring expressions** per object (1-7 per instance)
- **Diverse object categories** across 10+ supercategories:
  - People, animals, vehicles, furniture, food, electronics, and more
- **Improved segmentation masks** with RLE encoding
- **Spatial descriptions**: left, right, top, bottom, and relative positioning
- **MIT Licensed**: Free for research and commercial use

## 📚 Documentation

- **[Quick Reference](docs/QUICKREF.md)** - Common tasks and quick commands
- **[Dataset Information](docs/DATASET_INFO.md)** - Detailed dataset structure and statistics
- **[Contributing Guide](CONTRIBUTING.md)** - How to contribute to this project
- **[Changelog](CHANGELOG.md)** - Version history and updates

## 🤝 Contributing

Contributions are welcome! This is an unofficial toolkit created for the community.

Areas for contribution:
- Additional model architectures
- Improved evaluation metrics
- Data augmentation techniques
- Benchmark comparisons
- Documentation improvements

## 📝 Citation

If you use this toolkit in your research, please cite:

```bibtex
@misc{refcocom-toolkit,
  title={RefCOCO-M Toolkit: A Comprehensive PyTorch Implementation},
  author={Hafeez},
  year={2025},
  url={https://github.com/hafeezhmha/RefCOCO-M}
}
```

Also cite the RefCOCO-M dataset:

```bibtex
@misc{moondream-refcoco-m,
  title={RefCOCO-M: Refined RefCOCO with Improved Annotations},
  author={Moondream Team},
  year={2024},
  url={https://huggingface.co/datasets/moondream/refcoco-m},
  note={MIT License}
}
```

And the original RefCOCO paper:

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

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- RefCOCO-M dataset by [Moondream](https://huggingface.co/datasets/moondream/refcoco-m)
- Original RefCOCO dataset by [UNC](https://github.com/lichengunc/refer)
- CLIP model by [OpenAI](https://github.com/openai/CLIP)
- HuggingFace for the datasets library

## 📮 Contact

For questions, issues, or suggestions:
- Open an issue on GitHub
- Email: hafeezhmha.dev@gmail.com

## 🗺️ Roadmap

### v0.2.0 - Architecture Improvements
- [ ] Cross-attention fusion (replace concatenation)
- [ ] FPN-style multi-scale decoder
- [ ] Focal loss for hard examples
- [ ] Advanced data augmentation

### v0.3.0 - Advanced Features
- [ ] Swin Transformer backbone option
- [ ] Transformer decoder architecture
- [ ] Multi-task learning support
- [ ] Model zoo with pretrained checkpoints

### Future
- [ ] Multi-GPU training support (DistributedDataParallel)
- [ ] Integration with other referring expression datasets (RefCOCO+, RefCOCOg)
- [ ] Web demo for interactive inference
- [ ] Comprehensive benchmarking suite
- [ ] Support for training split (when available)

---

**Made with ❤️ for the computer vision community**
