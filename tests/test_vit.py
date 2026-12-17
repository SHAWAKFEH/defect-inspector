import pytest
import torch

from defect_inspector.cnn import build_model

timm = pytest.importorskip("timm")  # training-only dependency: skipped in CI


def test_deit_tiny_outputs_one_logit():
    model = build_model(arch="deit_tiny").eval()  # random weights, no download
    assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 1)


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError):
        build_model(arch="vgg")
