"""Baseline model for RefCOCO-M referring expression segmentation."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor


class BaselineModel(nn.Module):
    """Simple baseline model for referring expression segmentation.

    This model uses CLIP for vision-language alignment and a simple decoder
    for segmentation mask generation.

    Architecture:
        1. CLIP visual encoder for image features
        2. CLIP text encoder for text features
        3. Cross-modal fusion
        4. Segmentation decoder

    Args:
        clip_model_name: Name of the CLIP model to use
        freeze_clip: Whether to freeze CLIP weights
        decoder_channels: Number of channels in decoder layers

    Example:
        >>> model = BaselineModel()
        >>> image = torch.randn(1, 3, 224, 224)
        >>> text = ["a person wearing a red shirt"]
        >>> mask = model(image, text)
        >>> print(mask.shape)  # (1, 1, 224, 224)
    """

    def __init__(
        self,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        freeze_clip: bool = False,
        decoder_channels: int = 256,
    ):
        super().__init__()

        # Load CLIP model
        self.clip = CLIPModel.from_pretrained(clip_model_name)
        self.clip_processor = CLIPProcessor.from_pretrained(clip_model_name)

        # Freeze CLIP if requested
        if freeze_clip:
            for param in self.clip.parameters():
                param.requires_grad = False

        # Get CLIP feature dimensions
        self.vision_dim = self.clip.vision_model.config.hidden_size
        self.text_dim = self.clip.text_model.config.hidden_size

        # Cross-modal fusion
        self.fusion = nn.Sequential(
            nn.Linear(self.vision_dim + self.text_dim, decoder_channels),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(decoder_channels, decoder_channels),
            nn.ReLU(),
        )

        # Segmentation decoder
        # Simple decoder that upsamples features to full resolution
        self.decoder = nn.ModuleList([
            # Upsample from 7x7 to 14x14
            self._make_decoder_block(decoder_channels, decoder_channels // 2),
            # 14x14 to 28x28
            self._make_decoder_block(decoder_channels // 2, decoder_channels // 4),
            # 28x28 to 56x56
            self._make_decoder_block(decoder_channels // 4, decoder_channels // 8),
            # 56x56 to 112x112
            self._make_decoder_block(decoder_channels // 8, decoder_channels // 16),
            # 112x112 to 224x224
            self._make_decoder_block(decoder_channels // 16, decoder_channels // 16),
        ])

        # Final segmentation head
        self.seg_head = nn.Conv2d(decoder_channels // 16, 1, kernel_size=1)

    def _make_decoder_block(self, in_channels: int, out_channels: int) -> nn.Module:
        """Create a decoder block with upsampling and convolutions."""
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def encode_image(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode images using CLIP vision encoder.

        Args:
            images: Input images (B, 3, H, W)

        Returns:
            Tuple of (pooled_features, spatial_features)
        """
        # Get vision outputs
        vision_outputs = self.clip.vision_model(pixel_values=images)

        # Pooled features (B, vision_dim)
        pooled = vision_outputs.pooler_output

        # Spatial features (B, num_patches, vision_dim)
        # For ViT-B/32, this is (B, 50, 768) for 224x224 images
        spatial = vision_outputs.last_hidden_state

        return pooled, spatial

    def encode_text(self, texts: list) -> torch.Tensor:
        """Encode texts using CLIP text encoder.

        Args:
            texts: List of text strings

        Returns:
            Text features (B, text_dim)
        """
        # Tokenize texts
        text_inputs = self.clip_processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        # Move to same device as model
        text_inputs = {k: v.to(next(self.parameters()).device) for k, v in text_inputs.items()}

        # Get text outputs
        text_outputs = self.clip.text_model(**text_inputs)

        # Pooled text features (B, text_dim)
        text_features = text_outputs.pooler_output

        return text_features

    def forward(
        self,
        images: torch.Tensor,
        texts: list,
        return_features: bool = False,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            images: Input images (B, 3, H, W)
            texts: List of referring expressions (length B)
            return_features: If True, return intermediate features

        Returns:
            Segmentation masks (B, 1, H, W) with values in [0, 1]
        """
        batch_size = images.shape[0]
        h, w = images.shape[2:]

        # Encode image and text
        pooled_vision, spatial_vision = self.encode_image(images)
        text_features = self.encode_text(texts)

        # Fuse vision and text features
        # Combine pooled vision and text features
        fused = torch.cat([pooled_vision, text_features], dim=1)  # (B, vision_dim + text_dim)
        fused = self.fusion(fused)  # (B, decoder_channels)

        # Reshape for spatial processing
        # Assuming ViT patch size of 32 for 224x224 images gives 7x7 patches
        spatial_size = int(spatial_vision.shape[1] ** 0.5)
        if spatial_size * spatial_size != spatial_vision.shape[1] - 1:  # -1 for CLS token
            # Handle CLS token
            spatial_features = spatial_vision[:, 1:, :]  # Remove CLS token
            spatial_size = int(spatial_features.shape[1] ** 0.5)

        # Broadcast fused features to spatial dimensions
        fused_spatial = fused.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        fused_spatial = fused_spatial.expand(batch_size, -1, spatial_size, spatial_size)

        # Decode to segmentation mask
        x = fused_spatial
        for decoder_block in self.decoder:
            x = decoder_block(x)

        # Final segmentation
        mask = self.seg_head(x)

        # Resize to original image size if needed
        if mask.shape[2:] != (h, w):
            mask = F.interpolate(mask, size=(h, w), mode='bilinear', align_corners=False)

        # Apply sigmoid to get probabilities
        mask = torch.sigmoid(mask)

        if return_features:
            return mask, {
                'vision_features': pooled_vision,
                'text_features': text_features,
                'fused_features': fused,
            }

        return mask

    def compute_loss(
        self,
        pred_masks: torch.Tensor,
        gt_masks: torch.Tensor,
        loss_type: str = 'bce',
    ) -> Dict[str, torch.Tensor]:
        """Compute segmentation loss.

        Args:
            pred_masks: Predicted masks (B, 1, H, W)
            gt_masks: Ground truth masks (B, 1, H, W) or (B, H, W)
            loss_type: Type of loss ('bce', 'dice', or 'combined')

        Returns:
            Dictionary with loss values
        """
        # Ensure gt_masks has correct shape
        if gt_masks.dim() == 3:
            gt_masks = gt_masks.unsqueeze(1)

        gt_masks = gt_masks.float()

        # Binary cross-entropy loss
        bce_loss = F.binary_cross_entropy(pred_masks, gt_masks, reduction='mean')

        # Dice loss
        intersection = (pred_masks * gt_masks).sum(dim=[2, 3])
        union = pred_masks.sum(dim=[2, 3]) + gt_masks.sum(dim=[2, 3])
        dice_score = (2.0 * intersection + 1e-7) / (union + 1e-7)
        dice_loss = 1.0 - dice_score.mean()

        if loss_type == 'bce':
            total_loss = bce_loss
        elif loss_type == 'dice':
            total_loss = dice_loss
        elif loss_type == 'combined':
            total_loss = 0.5 * bce_loss + 0.5 * dice_loss
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        return {
            'loss': total_loss,
            'bce_loss': bce_loss,
            'dice_loss': dice_loss,
        }

    def predict(
        self,
        images: torch.Tensor,
        texts: list,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        """Predict binary segmentation masks.

        Args:
            images: Input images (B, 3, H, W)
            texts: List of referring expressions
            threshold: Threshold for binarization

        Returns:
            Binary masks (B, 1, H, W)
        """
        self.eval()
        with torch.no_grad():
            masks = self.forward(images, texts)
            binary_masks = (masks > threshold).float()
        return binary_masks


def create_model(
    model_name: str = "baseline",
    **kwargs,
) -> nn.Module:
    """Create a model for referring expression segmentation.

    Args:
        model_name: Name of the model architecture
        **kwargs: Additional arguments for the model

    Returns:
        Model instance
    """
    if model_name == "baseline":
        return BaselineModel(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}")
