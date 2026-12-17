"""Grad-CAM: which regions of the photo pushed the model towards DEFECT.

Idea: the last convolutional block (layer4) produces 512 feature maps of 7x7.
The gradient of the DEFECT logit with respect to each map says how much that
map matters for the decision. Weighting the maps by those importances and
summing gives a 7x7 "where did it look" map, which we upscale onto the photo.
Reference: Selvaraju et al., Grad-CAM (2017), https://arxiv.org/abs/1610.02391
"""

import base64
from io import BytesIO

import numpy as np
import torch
from PIL import Image

from defect_inspector.cnn import IMAGE_SIZE, preprocess


def grad_cam(model: torch.nn.Module, image: Image.Image) -> tuple[float, np.ndarray]:
    """Return (P(DEFECT), heatmap) where heatmap is IMAGE_SIZE x IMAGE_SIZE in [0, 1]."""
    store = {}

    def keep_activation(_module, _inputs, output):
        output.retain_grad()
        store["maps"] = output

    hook = model.layer4.register_forward_hook(keep_activation)
    try:
        model.eval()
        model.zero_grad()
        logit = model(preprocess(image).unsqueeze(0)).squeeze()
        logit.backward()
    finally:
        hook.remove()

    maps = store["maps"][0]                        # (512, 7, 7) feature maps
    weights = store["maps"].grad[0].mean(dim=(1, 2))  # importance of each map
    cam = torch.relu((weights[:, None, None] * maps).sum(dim=0)).detach()
    cam = torch.nn.functional.interpolate(
        cam[None, None], size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
    )[0, 0]
    if cam.max() > 0:
        cam = cam / cam.max()
    return torch.sigmoid(logit).item(), cam.numpy()


def heatmap_png(heatmap: np.ndarray) -> str:
    """Encode a [0, 1] heatmap as a transparent amber PNG (base64) for the web page.

    Colour carries no meaning beyond intensity, so a single hue with varying
    opacity is enough, and the part stays visible underneath.
    """
    h = np.clip(heatmap, 0, 1)
    rgba = np.zeros((*h.shape, 4), dtype=np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 255, 140, 0
    rgba[..., 3] = (np.where(h > 0.2, h, 0) * 200).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
