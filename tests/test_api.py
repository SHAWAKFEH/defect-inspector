from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from defect_inspector.api import app, get_predictor


class FakePredictor:
    """Stands in for the real Predictor, so tests don't need the model file."""

    def predict(self, image: Image.Image) -> dict:
        return {"label": "DEFECT", "defect_probability": 0.9, "threshold": 0.5}


@pytest.fixture
def client():
    app.dependency_overrides[get_predictor] = FakePredictor
    yield TestClient(app)
    app.dependency_overrides.clear()


def png_bytes() -> bytes:
    """A small real PNG image, created in memory."""
    buffer = BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_says_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_the_verdict(client):
    files = {"file": ("part.png", png_bytes(), "image/png")}
    response = client.post("/predict", files=files)
    assert response.status_code == 200
    assert response.json()["label"] == "DEFECT"


def test_non_image_upload_is_rejected(client):
    files = {"file": ("notes.txt", b"this is not an image", "text/plain")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400


def test_missing_file_is_rejected(client):
    response = client.post("/predict")
    assert response.status_code == 422

def test_home_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Defect Inspector" in response.text    

def test_fonts_are_served_locally(client):
    response = client.get("/static/fonts/barlow-400.woff2")
    assert response.status_code == 200
    assert "googleapis" not in client.get("/").text    