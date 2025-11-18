from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="refcocom",
    version="0.1.0",
    author="Hafeez",
    author_email="hafeezhmha.dev@gmail.com",
    description="A comprehensive toolkit for the RefCOCO-M dataset",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/hafeezhmha/RefCOCO-M",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "datasets>=2.14.0",
        "transformers>=4.30.0",
        "huggingface-hub>=0.16.0",
        "Pillow>=9.5.0",
        "opencv-python>=4.8.0",
        "pycocotools>=2.0.6",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "numpy>=1.24.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "isort>=5.12.0",
        ],
        "tracking": [
            "wandb>=0.15.0",
            "tensorboard>=2.13.0",
        ],
    },
)
