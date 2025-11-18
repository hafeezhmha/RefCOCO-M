"""Inference script for RefCOCO-M models."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from refcocom.models import BaselineModel
from refcocom.visualization import visualize_sample


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Run inference on RefCOCO-M model')

    # Model arguments
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--clip-model', type=str, default='openai/clip-vit-base-patch32',
                        help='CLIP model used for training')

    # Input arguments
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--text', type=str, required=True,
                        help='Referring expression')

    # Output arguments
    parser.add_argument('--output', type=str, default=None,
                        help='Path to save output visualization')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Threshold for binary mask (default: 0.5)')

    # Device
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use for inference')

    return parser.parse_args()


def load_model(checkpoint_path, clip_model_name, device):
    """Load model from checkpoint."""
    print(f"Loading model from {checkpoint_path}...")

    # Create model
    model = BaselineModel(clip_model_name=clip_model_name)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch = checkpoint.get('epoch', 'unknown')
        print(f"Loaded checkpoint from epoch {epoch}")
    else:
        model.load_state_dict(checkpoint)
        print("Loaded checkpoint")

    model = model.to(device)
    model.eval()

    return model


def load_and_preprocess_image(image_path):
    """Load and preprocess image."""
    image = Image.open(image_path).convert('RGB')

    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    image_tensor = transform(image).unsqueeze(0)

    return image, image_tensor


def main():
    """Main inference function."""
    args = parse_args()

    print(f"Device: {args.device}")
    print(f"Image: {args.image}")
    print(f"Text: '{args.text}'")

    # Load model
    model = load_model(args.checkpoint, args.clip_model, args.device)

    # Load image
    print("\nLoading image...")
    original_image, image_tensor = load_and_preprocess_image(args.image)
    image_tensor = image_tensor.to(args.device)

    # Run inference
    print("Running inference...")
    with torch.no_grad():
        pred_mask = model(image_tensor, [args.text])

    # Post-process mask
    pred_mask = pred_mask.squeeze().cpu()
    binary_mask = (pred_mask > args.threshold).float()

    print(f"Prediction complete!")
    print(f"Mask shape: {pred_mask.shape}")
    print(f"Mask range: [{pred_mask.min():.3f}, {pred_mask.max():.3f}]")
    print(f"Positive pixels: {binary_mask.sum().item()}/{binary_mask.numel()}")

    # Visualize results
    print("\nVisualizing results...")
    visualize_sample(
        image=original_image,
        pred_mask=pred_mask.numpy(),
        texts=[args.text],
        title=f'Inference Result\n"{args.text}"',
        save_path=args.output,
    )

    if args.output:
        # Also save the mask separately
        mask_path = Path(args.output).parent / (Path(args.output).stem + '_mask.png')
        mask_image = Image.fromarray((binary_mask.numpy() * 255).astype('uint8'))
        mask_image.save(mask_path)
        print(f"Mask saved to: {mask_path}")


if __name__ == '__main__':
    main()
