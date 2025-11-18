# Changelog

All notable changes to the RefCOCO-M Toolkit will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2025-01-18

### Added
- Initial release of RefCOCO-M Toolkit
- PyTorch Dataset implementation for RefCOCO-M
- HuggingFace datasets integration
- Comprehensive evaluation metrics (IoU, Dice, Precision, Recall, Accuracy@K)
- Visualization tools for images, masks, and predictions
- CLIP-based baseline model for referring expression segmentation
- Complete training pipeline with checkpointing
- Evaluation script with comprehensive metrics
- Inference script for single image predictions
- Three usage examples (quick_start, visualize_samples, basic_training)
- Unit tests for dataset functionality
- Extensive documentation:
  - README.md with full usage guide
  - QUICKREF.md for quick reference
  - DATASET_INFO.md with official dataset details
  - IMPROVEMENTS.md documenting HuggingFace integration
  - CONTRIBUTING.md with contribution guidelines
  - PROJECT_OVERVIEW.md with complete project summary
- Visual comparison image showing RefCOCO vs RefCOCO-M quality improvements
- Assets folder for documentation images
- MIT License
- requirements.txt with all dependencies
- setup.py for pip installation
- .gitignore for clean repository

### Features
- Data loading with automatic transforms
- RLE mask decoding
- Multiple referring expressions per object support
- Custom collate function for variable-length data
- Dataset statistics computation
- Batch IoU computation (optimized)
- Segmentation metrics accumulator class
- Beautiful visualization plots
- Model training with multiple loss functions (BCE, Dice, Combined)
- Checkpoint saving and best model tracking
- Progress bars with tqdm
- Configurable hyperparameters
- Support for CUDA and CPU

### Documentation
- Complete API documentation with examples
- Installation instructions
- Usage examples for all features
- Citation information for RefCOCO-M and original RefCOCO
- Contact information
- Roadmap for future enhancements
- Comparison with HuggingFace raw dataset access

### Project Structure
- Well-organized package structure
- Modular code design
- Type hints throughout
- Comprehensive docstrings
- Clean separation of concerns

## [Unreleased]

### Planned Features
- Multi-GPU training support (DistributedDataParallel)
- Additional model architectures (SAM, Transformer-based)
- Model zoo with pretrained checkpoints
- Integration with Weights & Biases
- Data augmentation utilities
- Support for RefCOCO+ and RefCOCOg datasets
- Mixed precision training (AMP)
- Web demo with Gradio/Streamlit
- Jupyter notebook tutorials
- Docker container

---

## Version History

- **v0.1.0** (2025-01-18): Initial release with complete toolkit

---

**Note**: This is the first public release of the RefCOCO-M Toolkit. Future versions will include additional features and improvements based on community feedback.
