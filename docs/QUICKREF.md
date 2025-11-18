# Quick Reference Guide

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Basic Usage

### Load Dataset

```python
from refcocom import RefCOCOMDataset

# Raw data (PIL images, numpy masks)
dataset = RefCOCOMDataset(split='validation', return_raw=True)

# Processed data (tensors)
dataset = RefCOCOMDataset(split='validation', return_raw=False)

# Access samples
sample = dataset[0]
print(sample.keys())  # dict_keys(['image', 'masks', 'texts', 'bboxes', ...])
```

### Training

```bash
# Quick training
python scripts/train.py --batch-size 8 --num-epochs 10

# With options
python scripts/train.py \
    --batch-size 16 \
    --num-epochs 20 \
    --lr 1e-4 \
    --freeze-clip \
    --loss-type combined \
    --output-dir ./my_training
```

### Inference

```bash
python scripts/infer.py \
    --checkpoint outputs/best_model.pt \
    --image path/to/image.jpg \
    --text "person on the right" \
    --output result.png
```

### Evaluation

```bash
python scripts/evaluate.py \
    --checkpoint outputs/best_model.pt \
    --batch-size 16 \
    --output-dir ./eval_results
```

## Python API

### Dataset

```python
from refcocom import RefCOCOMDataset
from torch.utils.data import DataLoader
from refcocom.dataset import collate_fn

dataset = RefCOCOMDataset(split='validation')
loader = DataLoader(dataset, batch_size=8, collate_fn=collate_fn)

# Get statistics
stats = dataset.get_statistics()
print(f"Total samples: {stats['total_samples']}")
```

### Model

```python
from refcocom.models import BaselineModel

model = BaselineModel(
    clip_model_name='openai/clip-vit-base-patch32',
    freeze_clip=False,
)

# Forward pass
pred_masks = model(images, texts)

# Compute loss
loss_dict = model.compute_loss(pred_masks, gt_masks, loss_type='combined')

# Predict
binary_masks = model.predict(images, texts, threshold=0.5)
```

### Metrics

```python
from refcocom.metrics import compute_iou, evaluate_segmentation, SegmentationMetrics

# Single prediction
iou = compute_iou(pred_mask, gt_mask)

# Multiple predictions
metrics = evaluate_segmentation(pred_masks, gt_masks)

# Accumulate over batches
tracker = SegmentationMetrics()
for pred, gt in zip(predictions, ground_truths):
    tracker.update(pred, gt)
results = tracker.compute()
```

### Visualization

```python
from refcocom import visualize_sample, plot_predictions
from refcocom.visualization import plot_dataset_statistics

# Visualize dataset sample
visualize_sample(
    image=image,
    masks=masks,
    texts=texts,
    bboxes=bboxes,
    save_path='sample.png'
)

# Compare prediction and ground truth
plot_predictions(
    image=image,
    gt_mask=gt_mask,
    pred_mask=pred_mask,
    text="referring expression",
    iou_score=0.85
)

# Dataset statistics
stats = dataset.get_statistics()
plot_dataset_statistics(stats)
```

## Common Tasks

### Load and Visualize Data

```python
from refcocom import RefCOCOMDataset, visualize_sample

dataset = RefCOCOMDataset(split='validation', return_raw=True)
sample = dataset[0]

visualize_sample(
    image=sample['image'],
    masks=sample['masks'],
    texts=sample['texts'],
    bboxes=sample['bboxes']
)
```

### Train a Model

```python
import torch
from torch.utils.data import DataLoader
from refcocom import RefCOCOMDataset
from refcocom.dataset import collate_fn
from refcocom.models import BaselineModel

# Setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dataset = RefCOCOMDataset(split='validation')
loader = DataLoader(dataset, batch_size=8, collate_fn=collate_fn)

# Create model
model = BaselineModel().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

# Training loop
for epoch in range(10):
    for batch in loader:
        images = batch['images'].to(device)
        # ... get masks and texts from batch

        pred_masks = model(images, texts)
        loss_dict = model.compute_loss(pred_masks, gt_masks)

        loss_dict['loss'].backward()
        optimizer.step()
        optimizer.zero_grad()
```

### Evaluate Model

```python
import torch
from refcocom.metrics import SegmentationMetrics

model.eval()
metrics = SegmentationMetrics()

with torch.no_grad():
    for batch in dataloader:
        images = batch['images'].to(device)
        # ... get masks and texts

        pred_masks = model(images, texts)

        for pred, gt in zip(pred_masks, gt_masks):
            metrics.update(pred, gt)

results = metrics.compute()
print(f"Mean IoU: {results['mean_iou']:.4f}")
```

## File Structure

```
RefCOCO-M/
├── refcocom/              # Core package
│   ├── dataset.py        # Dataset loader
│   ├── metrics.py        # Evaluation metrics
│   ├── visualization.py  # Visualization tools
│   └── models/
│       └── baseline.py   # Baseline model
├── scripts/              # CLI scripts
│   ├── train.py         # Training
│   ├── evaluate.py      # Evaluation
│   └── infer.py         # Inference
└── examples/            # Examples
    ├── quick_start.py
    ├── visualize_samples.py
    └── basic_training.py
```

## Key Parameters

### Dataset
- `split`: 'validation' (default)
- `return_raw`: False (return tensors) or True (return raw data)
- `transform`: Custom transforms
- `cache_dir`: HuggingFace cache directory

### Model
- `clip_model_name`: 'openai/clip-vit-base-patch32' (default)
- `freeze_clip`: False (default), True to freeze CLIP weights
- `decoder_channels`: 256 (default)

### Training
- `batch_size`: 8 (default)
- `num_epochs`: 10 (default)
- `lr`: 1e-4 (default)
- `loss_type`: 'bce', 'dice', or 'combined' (default)

### Evaluation
- `threshold`: 0.5 (default) for binary mask
- `iou_thresholds`: [0.5, 0.7, 0.9] for accuracy computation

## Examples

See the `examples/` directory for complete examples:
- `quick_start.py`: Load and visualize data
- `visualize_samples.py`: Advanced visualization
- `basic_training.py`: Minimal training example

## Help

```bash
# Get help for any script
python scripts/train.py --help
python scripts/evaluate.py --help
python scripts/infer.py --help
```

## Common Issues

### CUDA Out of Memory
- Reduce batch size: `--batch-size 4`
- Freeze CLIP: `--freeze-clip`
- Use CPU: `--device cpu`

### Slow Training
- Increase batch size if memory allows
- Use multiple workers: `num_workers=4` in DataLoader
- Freeze CLIP for faster iterations

### Import Errors
- Make sure to install: `pip install -e .`
- Check dependencies: `pip install -r requirements.txt`
