from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import pcb_defect.api.app as api_module


CLASS_NAMES = [
    "copper_burr",
    "missing_copper",
    "mouse_bite",
    "open",
    "scratch",
    "short",
    "spurious_copper",
    "stain",
]


class FakePredictor:
    """Mock predictor for API testing."""

    def predict(self, image):
        return {
            "predicted_class": "copper_burr",
            "confidence": 0.8,
            "probabilities": {
                name: (0.8 if name == "copper_burr" else 0.2 / 7)
                for name in CLASS_NAMES
            },
        }


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        api_module,
        "PCBPredictor",
        lambda backend: FakePredictor(),
    )

    with TestClient(api_module.app) as test_client:
        yield test_client


def create_test_image():
    """Create an in-memory JPEG image."""
    image = Image.new("RGB", (224, 224), color="white")
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    buffer.seek(0)
    return buffer


def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "model_loaded": True,
        "backend": "onnx",
    }


def test_predict_valid_image(client):
    image = create_test_image()

    response = client.post(
        "/predict",
        files={"file": ("test_roi.jpg", image, "image/jpeg")},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["filename"] == "test_roi.jpg"
    assert result["predicted_class"] == "copper_burr"
    assert result["confidence"] == pytest.approx(0.8)
    assert set(result["probabilities"]) == set(CLASS_NAMES)


def test_predict_empty_file(client):
    response = client.post(
        "/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )

    assert response.status_code == 400


def test_predict_invalid_image(client):
    response = client.post(
        "/predict",
        files={"file": ("invalid.jpg", b"not an image", "image/jpeg")},
    )

    assert response.status_code == 400