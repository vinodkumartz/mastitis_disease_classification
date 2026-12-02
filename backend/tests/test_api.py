"""Integration tests for Goat Mastitis Classification FastAPI backend."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import main as app_main
from app.model import MLPClassifier


class DummyBackbone(nn.Module):
    def __init__(self, out_dim: int = 384) -> None:
        super().__init__()
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        # Deterministic feature vector derived from input pixel mean
        val = x.mean(dim=(1, 2, 3), keepdim=True).view(batch, 1)
        return val.repeat(1, self.out_dim)


def _make_test_image_bytes(color: tuple[int, int, int] = (180, 120, 110), fmt: str = "JPEG") -> bytes:
    arr = np.zeros((160, 160, 3), dtype=np.uint8)
    arr[:, :] = (30, 30, 30)
    arr[40:120, 40:120] = color
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_mlp_checkpoint_bytes(input_dim: int = 384) -> bytes:
    model = MLPClassifier(input_dim=input_dim, hidden_dim=256, num_classes=2)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


@pytest.fixture()
def isolated_models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    mlp_path = models_dir / "mlp_classifier_best.pth"
    sub_mlp_path = models_dir / "subclinical" / "mlp_classifier_best.pth"

    monkeypatch.setattr(app_main, "MODELS_DIR", models_dir)
    monkeypatch.setattr(app_main, "DEFAULT_MLP_PATH", mlp_path)
    monkeypatch.setattr("app.model.MODELS_DIR", models_dir)
    monkeypatch.setattr("app.model.DEFAULT_MLP_PATH", mlp_path)
    monkeypatch.setattr("app.model.SUBCLINICAL_MLP_PATH", sub_mlp_path)
    monkeypatch.setattr("app.model.YOLO_CANDIDATE_PATHS", [])
    app_main.service.modes["clinical"].mlp_model = None
    app_main.service.modes["clinical"].mlp_path = None
    app_main.service.modes["clinical"].backbone_name = None
    app_main.service.modes["clinical"].load_error = None
    app_main.service.modes["subclinical"].mlp_model = None
    app_main.service.modes["subclinical"].mlp_path = None
    app_main.service.modes["subclinical"].backbone_name = None
    app_main.service.modes["subclinical"].load_error = None
    app_main.service.dino_model = None
    return models_dir, mlp_path


def test_health_and_predict_when_model_missing(isolated_models_dir):
    with TestClient(app_main.app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["mode"] == "clinical"
        assert body["model_loaded"] is False
        assert "not found" in body["error"].lower()
        assert set(body["modes"].keys()) == {"clinical", "subclinical"}

        sub_res = client.get("/api/health", params={"mode": "subclinical"})
        assert sub_res.status_code == 200
        sub_body = sub_res.json()
        assert sub_body["mode"] == "subclinical"
        assert sub_body["classes"] == ["Healthy", "Sub_clinical_Mastitis"]
        assert sub_body["model_loaded"] is False

        img_bytes = _make_test_image_bytes()
        pred_res = client.post(
            "/api/predict",
            files=[("files", ("sample.jpg", img_bytes, "image/jpeg"))],
        )
        assert pred_res.status_code == 503

        sub_pred_res = client.post(
            "/api/predict",
            files=[("files", ("sample.jpg", img_bytes, "image/jpeg"))],
            data={"mode": "subclinical"},
        )
        assert sub_pred_res.status_code == 503


def test_upload_checkpoint_and_batch_predict(isolated_models_dir):
    ckpt_bytes = _make_mlp_checkpoint_bytes(input_dim=384)

    with patch.object(
        app_main.service,
        "_load_backbone_for_dim",
        return_value=(DummyBackbone(384), "dummy:dino_vits16"),
    ):
        with TestClient(app_main.app) as client:
            upload_res = client.post(
                "/api/model/upload",
                files={"file": ("mlp_classifier_best.pth", ckpt_bytes, "application/octet-stream")},
            )
            assert upload_res.status_code == 200
            up_body = upload_res.json()
            assert up_body["model_loaded"] is True
            assert up_body["mode"] == "clinical"
            assert up_body["input_dim"] == 384
            assert up_body["backbone"] == "dummy:dino_vits16"

            img1 = _make_test_image_bytes((190, 140, 130), "JPEG")
            img2 = _make_test_image_bytes((220, 70, 70), "PNG")

            pred_res = client.post(
                "/api/predict",
                files=[
                    ("files", ("goat_1.jpg", img1, "image/jpeg")),
                    ("files", ("goat_2.png", img2, "image/png")),
                    ("files", ("notes.txt", b"not an image", "text/plain")),
                ],
                data={"include_previews": "true"},
            )
            assert pred_res.status_code == 200
            data = pred_res.json()
            summary = data["summary"]
            assert summary["mode"] == "clinical"
            assert summary["total"] == 3
            assert summary["succeeded"] == 2
            assert summary["failed"] == 1
            assert summary["healthy_count"] + summary["clinical_mastitis_count"] == 2

            r0, r1, r2 = data["results"]
            for item in (r0, r1):
                assert item["status"] == "success"
                assert item["mode"] == "clinical"
                assert item["prediction"] in {"Healthy", "Clinical_Mastitis"}
                assert 0.0 <= item["confidence"] <= 1.0
                assert set(item["probabilities"].keys()) == {"Healthy", "Clinical_Mastitis"}
                assert item["roi_info"]["method"] == "hsv_content_based"
                assert item["roi_info"]["rotation_angle"] is not None
                assert item["annotated_image_base64"].startswith("data:image/jpeg;base64,")
                assert item["roi_crop_base64"].startswith("data:image/jpeg;base64,")
                assert item["obb_image_base64"].startswith("data:image/jpeg;base64,")

            assert r2["status"] == "error"
            assert "Unsupported file extension" in r2["error"]


def test_subclinical_mode_upload_and_predict(isolated_models_dir):
    ckpt_bytes = _make_mlp_checkpoint_bytes(input_dim=384)

    with patch.object(
        app_main.service,
        "_load_backbone_for_dim",
        return_value=(DummyBackbone(384), "dummy:dino_vits16"),
    ):
        with TestClient(app_main.app) as client:
            modes_res = client.get("/api/modes")
            assert modes_res.status_code == 200
            assert "subclinical" in modes_res.json()["modes"]

            upload_res = client.post(
                "/api/model/upload",
                params={"mode": "subclinical"},
                files={"file": ("mlp_classifier_best.pth", ckpt_bytes, "application/octet-stream")},
            )
            assert upload_res.status_code == 200
            up_body = upload_res.json()
            assert up_body["model_loaded"] is True
            assert up_body["mode"] == "subclinical"
            assert up_body["classes"] == ["Healthy", "Sub_clinical_Mastitis"]

            img1 = _make_test_image_bytes((190, 140, 130), "JPEG")
            pred_res = client.post(
                "/api/predict",
                files=[("files", ("sub_goat_1.jpg", img1, "image/jpeg"))],
                data={"include_previews": "true", "mode": "subclinical"},
            )
            assert pred_res.status_code == 200
            data = pred_res.json()
            summary = data["summary"]
            assert summary["mode"] == "subclinical"
            assert summary["positive_class"] == "Sub_clinical_Mastitis"
            assert summary["healthy_count"] + summary["subclinical_mastitis_count"] == 1

            item = data["results"][0]
            assert item["status"] == "success"
            assert item["mode"] == "subclinical"
            assert item["prediction"] in {"Healthy", "Sub_clinical_Mastitis"}
            assert set(item["probabilities"].keys()) == {"Healthy", "Sub_clinical_Mastitis"}
            assert item["roi_crop_base64"].startswith("data:image/jpeg;base64,")
            assert item["annotated_image_base64"].startswith("data:image/jpeg;base64,")
            assert item["obb_image_base64"].startswith("data:image/jpeg;base64,")

