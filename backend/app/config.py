"""Configuration settings for the Goat Mastitis Classification backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(BACKEND_DIR / "models")))
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MLP_PATH = Path(
    os.getenv("MLP_MODEL_PATH", str(MODELS_DIR / "mlp_classifier_best.pth"))
)
SUBCLINICAL_MLP_PATH = Path(
    os.getenv(
        "SUBCLINICAL_MLP_MODEL_PATH",
        str(MODELS_DIR / "subclinical" / "mlp_classifier_best.pth"),
    )
)

YOLO_CANDIDATE_PATHS = [
    *(
        [Path(os.getenv("YOLO_MODEL_PATH"))]
        if os.getenv("YOLO_MODEL_PATH")
        else []
    ),
    MODELS_DIR / "best.pt",
    MODELS_DIR / "yolo26n-obb.pt",
    MODELS_DIR / "yolov8n.pt",
]

# Backbone override: "auto", "dino_vits16", "timm_dinov2", "dino_vitb16", "resnet50"
DINO_BACKBONE = os.getenv("DINO_BACKBONE", "auto")

# Pipeline constants matching dinov2_MLP_notebook_pipeline.ipynb
CLASS_NAMES = ["Healthy", "Clinical_Mastitis"]
SUBCLINICAL_CLASS_NAMES = ["Healthy", "Sub_clinical_Mastitis"]
HIDDEN_DIM = 256
ROI_CONF_THRESHOLD = 0.20
ROI_EXPANSION = 0.50
IMAGE_INPUT_SIZE = 224
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
MAX_UPLOAD_FILES = 100


@dataclass(frozen=True)
class ClassificationModeConfig:
    """Metadata and default checkpoint configuration for a classification task."""

    key: str
    label: str
    short_label: str
    description: str
    class_names: tuple[str, str]
    positive_class: str
    positive_label: str


CLASSIFICATION_MODES: dict[str, ClassificationModeConfig] = {
    "clinical": ClassificationModeConfig(
        key="clinical",
        label="Healthy vs Clinical Mastitis",
        short_label="Clinical Mastitis",
        description=(
            "Binary udder image classification between Healthy and Clinical Mastitis "
            "using ROI extraction, DINO/DINOv2 features, and an MLP classifier."
        ),
        class_names=("Healthy", "Clinical_Mastitis"),
        positive_class="Clinical_Mastitis",
        positive_label="Clinical Mastitis",
    ),
    "subclinical": ClassificationModeConfig(
        key="subclinical",
        label="Healthy vs Sub-clinical Mastitis",
        short_label="Sub-clinical Mastitis",
        description=(
            "Binary udder image classification between Healthy and Sub-clinical Mastitis "
            "following dinov2_MLP_notebook_pipeline.ipynb."
        ),
        class_names=("Healthy", "Sub_clinical_Mastitis"),
        positive_class="Sub_clinical_Mastitis",
        positive_label="Sub-clinical Mastitis",
    ),
}

DEFAULT_MODE = "clinical"

