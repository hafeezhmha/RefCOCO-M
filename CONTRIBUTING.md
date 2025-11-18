# Contributing to RefCOCO-M Toolkit

Thank you for your interest in contributing to the RefCOCO-M Toolkit! This document provides guidelines for contributions.

## How to Contribute

### Reporting Bugs

If you find a bug, please open an issue with:
- A clear, descriptive title
- Steps to reproduce the issue
- Expected behavior
- Actual behavior
- Your environment (OS, Python version, PyTorch version)
- Any relevant code snippets or error messages

### Suggesting Enhancements

We welcome suggestions for new features or improvements! Please open an issue with:
- A clear description of the feature
- Why it would be useful
- Example use cases
- Any implementation ideas you have

### Pull Requests

1. **Fork the repository** and create a new branch from `main`
2. **Make your changes** with clear, descriptive commit messages
3. **Add tests** if applicable
4. **Update documentation** to reflect your changes
5. **Ensure code quality**:
   - Follow PEP 8 style guidelines
   - Add type hints where appropriate
   - Include docstrings for new functions/classes
6. **Submit a pull request** with a clear description of your changes

## Development Setup

```bash
# Clone your fork
git clone https://github.com/yourusername/RefCOCO-M.git
cd RefCOCO-M

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e ".[dev]"

# Run tests
pytest tests/
```

## Code Style

- Follow PEP 8 guidelines
- Use meaningful variable and function names
- Add docstrings to all public functions and classes
- Keep functions focused and modular
- Add type hints for function parameters and returns

### Example:

```python
def compute_iou(
    pred_mask: Union[np.ndarray, torch.Tensor],
    gt_mask: Union[np.ndarray, torch.Tensor],
    threshold: float = 0.5,
) -> float:
    """Compute Intersection over Union (IoU) between predicted and ground truth masks.

    Args:
        pred_mask: Predicted binary mask (H, W) or probability mask
        gt_mask: Ground truth binary mask (H, W)
        threshold: Threshold for converting probability mask to binary

    Returns:
        IoU score between 0 and 1

    Example:
        >>> pred = torch.rand(224, 224) > 0.5
        >>> gt = torch.rand(224, 224) > 0.5
        >>> iou = compute_iou(pred, gt)
    """
    # Implementation...
```

## Areas for Contribution

We especially welcome contributions in these areas:

### High Priority
- Additional model architectures (Transformer-based, SAM integration, etc.)
- Multi-GPU training support
- Comprehensive unit tests
- Performance optimizations

### Medium Priority
- Data augmentation techniques
- Additional evaluation metrics
- Integration with other datasets (RefCOCO+, RefCOCOg)
- Model zoo with pretrained checkpoints

### Low Priority
- Web demo for interactive inference
- Additional visualization options
- Extended documentation and tutorials

## Questions?

If you have questions about contributing, feel free to:
- Open an issue for discussion
- Reach out via email

Thank you for contributing to the RefCOCO-M Toolkit!
