"""The fine-tuned CNN: a ResNet-18 trained end to end to output P(DEFECT).

Training (scripts/finetune.py) and serving (defect_inspector/predictor.py)
import the same build_model() and preprocessing, so the model in production
sees images exactly the way it saw them during training.
"""

import torch
from PIL import Image
from torchvision import models, transforms

IMAGE_SIZE = 224
# ImageNet statistics: the pretrained backbone expects inputs normalized this way.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Used for validation, test and serving: no randomness, the whole part is kept in view.
eval_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)

# Used only for training. Castings are photographed from the top, so any rotation
# or mirror image is still a realistic part: this multiplies the variety the
# network sees without collecting new photos.
train_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180, fill=0),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)


def build_model(pretrained_weights: str | None = None) -> torch.nn.Module:
    """ResNet-18 whose last layer outputs one number: the DEFECT logit.

    pretrained_weights: optional path to the ImageNet ResNet-18 state dict, used
    once at the start of training. Serving loads our own fine-tuned weights instead.
    """
    model = models.resnet18(weights=None)
    if pretrained_weights:
        model.load_state_dict(torch.load(pretrained_weights, map_location="cpu"))
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    return model


def preprocess(image: Image.Image) -> torch.Tensor:
    """One PIL image -> normalized tensor of shape (3, 224, 224)."""
    return eval_transform(image.convert("RGB"))


@torch.no_grad()
def defect_probability(model: torch.nn.Module, image: Image.Image) -> float:
    """P(DEFECT) for one image."""
    logit = model(preprocess(image).unsqueeze(0))
    return torch.sigmoid(logit).item()
