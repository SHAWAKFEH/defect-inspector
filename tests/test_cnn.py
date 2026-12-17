import json

import numpy as np
import pytest
import torch
from PIL import Image

from defect_inspector.cnn import IMAGE_SIZE, build_model, defect_probability, preprocess
from defect_inspector.explain import grad_cam, heatmap_png
from defect_inspector.predictor import CNNPredictor


@pytest.fixture(scope="module")
def model():
    """Untrained network (random weights): enough to test shapes and wiring, no download."""
    torch.manual_seed(0)
    return build_model().eval()


def test_model_outputs_one_logit_per_image(model):
    batch = torch.zeros(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert model(batch).shape == (2, 1)


@pytest.mark.parametrize("size", [(512, 512), (300, 200)], ids=["square", "not_square"])
def test_preprocess_gives_fixed_size_rgb(size):
    image = Image.new("L", size, color=128)
    assert preprocess(image).shape == (3, IMAGE_SIZE, IMAGE_SIZE)


def test_defect_probability_is_a_probability(model):
    p = defect_probability(model, Image.new("RGB", (100, 100)))
    assert 0.0 <= p <= 1.0


def test_grad_cam_heatmap_shape_and_range(model):
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8))
    probability, cam = grad_cam(model, image)
    assert cam.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert cam.min() >= 0.0 and cam.max() <= 1.0
    assert probability == pytest.approx(defect_probability(model, image), abs=1e-5)


def test_heatmap_png_is_base64_png():
    encoded = heatmap_png(np.linspace(0, 1, IMAGE_SIZE * IMAGE_SIZE).reshape(IMAGE_SIZE, IMAGE_SIZE))
    import base64

    assert base64.b64decode(encoded).startswith(b"\x89PNG")


def test_predictor_loads_from_model_card(tmp_path, model):
    torch.save(model.state_dict(), tmp_path / "weights.pt")
    (tmp_path / "model_card.json").write_text(
        json.dumps({"weights": "weights.pt", "threshold": 0.3, "version": "test"})
    )
    predictor = CNNPredictor.from_file(tmp_path / "model_card.json")
    result = predictor.predict(Image.new("RGB", (64, 64)), explain=True)
    assert result["model_version"] == "test"
    assert result["label"] in {"DEFECT", "OK"}
    assert "heatmap_png" in result
    assert "heatmap_png" not in predictor.predict(Image.new("RGB", (64, 64)))
