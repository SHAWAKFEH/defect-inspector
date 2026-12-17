import numpy as np
import pytest
from PIL import Image

from defect_inspector.features import (
    FEATURE_SIZE,
    embed,
    load_feature_extractor,
    preprocess,
)


@pytest.fixture(scope="module")
def model():
    return load_feature_extractor()


def test_preprocess_gives_3_channel_224_image():
    gray = Image.new("L", (512, 512))
    tensor = preprocess(gray)
    assert tuple(tensor.shape) == (3, 224, 224)


def test_embed_returns_one_row_of_512_per_image(model):
    images = [Image.new("RGB", (300, 300)) for _ in range(3)]
    features = embed(model, images)
    assert features.shape == (3, FEATURE_SIZE)


def test_same_image_gives_same_features(model):
    image = Image.new("RGB", (300, 300), color=(120, 80, 40))
    first = embed(model, [image])
    second = embed(model, [image])
    assert np.allclose(first, second)