"""API-related tests."""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# Note: These tests require the API server to be running
# Run: python -m deployment.api.main


class TestAPIEndpoints:
    """Test API endpoints (requires running server)."""

    @pytest.fixture(autouse=True)
    def setup_client(self):
        """Setup test client."""
        try:
            from fastapi.testclient import TestClient
            from deployment.api.main import app
            self.client = TestClient(app)
            self.available = True
        except ImportError:
            self.available = False
            pytest.skip("FastAPI test client not available")

    def test_health_endpoint(self):
        """Test health check endpoint."""
        if not self.available:
            pytest.skip("API not available")

        response = self.client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data

    def test_predict_endpoint_no_file(self):
        """Test predict endpoint without file."""
        if not self.available:
            pytest.skip("API not available")

        response = self.client.post("/predict")
        assert response.status_code == 422  # Unprocessable Entity

    def test_predict_endpoint_with_image(self):
        """Test predict endpoint with image file."""
        if not self.available:
            pytest.skip("API not available")

        # Create a test image
        img = Image.new("RGB", (224, 224), color="red")
        img_bytes = io.BytesIO()
        img.save(img_bytes, format="JPEG")
        img_bytes.seek(0)

        response = self.client.post(
            "/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
        )

        # May fail if model not loaded, but endpoint should respond
        assert response.status_code in [200, 503]
