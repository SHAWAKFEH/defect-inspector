import numpy as np
import torch
from PIL import Image
from torchvision import models

WEIGHTS = models.ResNet18_Weights.DEFAULT
FEATURE_SIZE = 512


def load_feature_extractor() -> torch.nn.Module:
    """ResNet-18 pretrained on ImageNet, with its final layer removed."""
    model = models.resnet18(weights=WEIGHTS)
    model.fc = torch.nn.Identity()
    model.eval()
    return model


def preprocess(image: Image.Image) -> torch.Tensor:
    """Resize, convert to RGB and normalize, exactly as ResNet-18 expects."""
    return WEIGHTS.transforms()(image.convert("RGB"))


@torch.no_grad()
def embed(model: torch.nn.Module, images: list[Image.Image]) -> np.ndarray:
    """Turn a list of images into an array of shape (number of images, 512)."""
    batch = torch.stack([preprocess(image) for image in images])
    return model(batch).numpy()