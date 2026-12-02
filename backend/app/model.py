"""DINOv2 + MLP classification pipeline matching dinov2_MLP_notebook_pipeline.ipynb."""

from __future__ import annotations

import base64
import io
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from .config import (
    CLASS_NAMES,
    CLASSIFICATION_MODES,
    DEFAULT_MLP_PATH,
    DEFAULT_MODE,
    DINO_BACKBONE,
    HIDDEN_DIM,
    IMAGE_INPUT_SIZE,
    MODELS_DIR,
    ROI_CONF_THRESHOLD,
    ROI_EXPANSION,
    SUBCLINICAL_MLP_PATH,
    YOLO_CANDIDATE_PATHS,
)


class MLPClassifier(nn.Module):
    """MLP classification head matching dinov2_MLP_notebook_pipeline.ipynb."""

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = HIDDEN_DIM,
        num_classes: int = len(CLASS_NAMES),
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


@dataclass
class ROIResult:
    roi_bgr: np.ndarray
    bbox: tuple[int, int, int, int]
    method: str
    det_confidence: float | None = None
    obb_center: tuple[int, int] | None = None
    obb_size: tuple[int, int] | None = None
    rotation_angle: float | None = None


@dataclass
class ModeModelState:
    mode: str
    mlp_model: MLPClassifier | None = None
    mlp_path: Path | None = None
    input_dim: int | None = None
    hidden_dim: int | None = None
    num_classes: int | None = None
    dino_model: nn.Module | None = None
    backbone_name: str | None = None
    load_error: str | None = None


def build_dino_transforms() -> transforms.Compose:
    """Image preprocessing matching Cell 5 of dinov2_MLP_notebook_pipeline.ipynb."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_INPUT_SIZE, IMAGE_INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def extract_state_dict(raw_checkpoint: Any) -> dict[str, torch.Tensor]:
    """Normalize raw state_dict or wrapped training checkpoint."""
    if isinstance(raw_checkpoint, dict):
        for key in ("state_dict", "model_state_dict"):
            if key in raw_checkpoint and isinstance(raw_checkpoint[key], dict):
                raw_checkpoint = raw_checkpoint[key]
                break

    if not isinstance(raw_checkpoint, dict):
        raise ValueError("Checkpoint is not a valid PyTorch state_dict dictionary.")

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in raw_checkpoint.items():
        name = k.removeprefix("module.")
        cleaned[name] = v

    required_keys = {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}
    missing = required_keys - set(cleaned.keys())
    if missing:
        raise ValueError(
            f"Checkpoint is missing required MLPClassifier layers: {sorted(missing)}"
        )
    return cleaned


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw uploaded bytes into a BGR OpenCV image array."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is not None and img_bgr.size > 0:
        return img_bgr

    # Fallback through PIL for formats like GIF or WEBP edge cases
    with Image.open(io.BytesIO(image_bytes)) as pil_img:
        rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def encode_bgr_to_data_url(img_bgr: np.ndarray, max_width: int = 900) -> str:
    """Encode a BGR image as a JPEG data URL, resizing large images for fast UI display."""
    h, w = img_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        img_bgr = cv2.resize(
            img_bgr, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA
        )
    ok, buffer = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise ValueError("Failed to encode preview image.")
    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_roi_content_based(
    img_bgr: np.ndarray, expansion_factor: float = ROI_EXPANSION
) -> ROIResult:
    """Content-based ROI extraction using HSV morphology matching the notebook fallback."""
    h, w = img_bgr.shape[:2]
    try:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 30, 50], dtype=np.uint8)
        upper = np.array([180, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return ROIResult(
                roi_bgr=img_bgr,
                bbox=(0, 0, w, h),
                method="full_image",
                obb_center=(w // 2, h // 2),
                obb_size=(w, h),
                rotation_angle=0.0,
            )

        largest_contour = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest_contour)
        if bw <= 1 or bh <= 1:
            return ROIResult(
                roi_bgr=img_bgr,
                bbox=(0, 0, w, h),
                method="full_image",
                obb_center=(w // 2, h // 2),
                obb_size=(w, h),
                rotation_angle=0.0,
            )

        pad_x = int(bw * expansion_factor)
        pad_y = int(bh * expansion_factor)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)
        roi = img_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return ROIResult(
                roi_bgr=img_bgr,
                bbox=(0, 0, w, h),
                method="full_image",
                obb_center=(w // 2, h // 2),
                obb_size=(w, h),
                rotation_angle=0.0,
            )

        obb_center = ((x1 + x2) // 2, (y1 + y2) // 2)
        obb_size = (x2 - x1, y2 - y1)
        angle = 0.0
        try:
            (rcx, rcy), (rbw, rbh), rangle = cv2.minAreaRect(largest_contour)
            if rbw > 1 and rbh > 1:
                obb_center = (int(rcx), int(rcy))
                obb_size = (
                    max(1, int(rbw * (1.0 + expansion_factor))),
                    max(1, int(rbh * (1.0 + expansion_factor))),
                )
                angle = float(rangle)
        except Exception:
            pass

        return ROIResult(
            roi_bgr=roi,
            bbox=(x1, y1, x2, y2),
            method="hsv_content_based",
            obb_center=obb_center,
            obb_size=obb_size,
            rotation_angle=round(angle, 2),
        )
    except Exception:
        return ROIResult(
            roi_bgr=img_bgr,
            bbox=(0, 0, w, h),
            method="full_image",
            obb_center=(w // 2, h // 2),
            obb_size=(w, h),
            rotation_angle=0.0,
        )


def estimate_rotation_angle(mask: np.ndarray) -> float:
    """Estimate rotation angle of detected region using fitEllipse (Cell 26)."""
    try:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0
        largest_contour = max(contours, key=cv2.contourArea)
        if len(largest_contour) >= 5:
            ellipse = cv2.fitEllipse(largest_contour)
            return float(ellipse[2])
        return 0.0
    except Exception:
        return 0.0


def draw_rotated_box(
    img: np.ndarray,
    center: tuple[int, int],
    width: int,
    height: int,
    angle: float,
    color: tuple[int, int, int],
    thickness: int = 3,
) -> np.ndarray | None:
    """Draw a rotated bounding box on image (Cell 26)."""
    try:
        angle_rad = np.radians(angle)
        half_w = width / 2.0
        half_h = height / 2.0
        corners_local = np.array(
            [
                [-half_w, -half_h],
                [half_w, -half_h],
                [half_w, half_h],
                [-half_w, half_h],
            ]
        )
        rot_matrix = np.array(
            [
                [np.cos(angle_rad), -np.sin(angle_rad)],
                [np.sin(angle_rad), np.cos(angle_rad)],
            ]
        )
        corners_rotated = corners_local @ rot_matrix.T
        corners_image = (corners_rotated + np.array(center)).astype(np.int32)
        cv2.polylines(img, [corners_image], True, color, thickness)
        return corners_image
    except Exception:
        return None


def render_annotated_roi(
    img_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    prediction_label: str,
    confidence: float,
) -> np.ndarray:
    """Draw rectangular ROI boundary markers and prediction banner on image (Cell 25)."""
    annotated = img_bgr.copy()
    h, w = annotated.shape[:2]
    x1, y1, x2, y2 = bbox

    # Main ROI rectangle (green) and inner border (cyan/yellow)
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
    if (x2 - x1) > 12 and (y2 - y1) > 12:
        cv2.rectangle(annotated, (x1 + 5, y1 + 5), (x2 - 5, y2 - 5), (255, 255, 0), 2)

    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    small_w = max(8, int((x2 - x1) * 0.3))
    small_h = max(8, int((y2 - y1) * 0.3))
    cv2.rectangle(
        annotated,
        (center_x - small_w // 2, center_y - small_h // 2),
        (center_x + small_w // 2, center_y + small_h // 2),
        (0, 0, 255),
        2,
    )

    cross_size = max(12, min(25, min(w, h) // 16))
    cv2.line(
        annotated,
        (center_x - cross_size, center_y),
        (center_x + cross_size, center_y),
        (255, 255, 0),
        2,
    )
    cv2.line(
        annotated,
        (center_x, center_y - cross_size),
        (center_x, center_y + cross_size),
        (255, 255, 0),
        2,
    )

    box_w = x2 - x1
    box_h = y2 - y1
    coverage = (box_w * box_h) / max(1, w * h) * 100.0
    roi_text = f"ROI: {box_w}x{box_h} ({coverage:.1f}%)"
    font_scale = max(0.5, min(0.85, w / 800.0))
    thickness = 2
    (tw, th), _ = cv2.getTextSize(roi_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    tx = max(6, min(x1, w - tw - 14))
    ty = max(th + 14, y1 - 8)
    cv2.rectangle(annotated, (tx - 4, ty - th - 6), (tx + tw + 6, ty + 6), (0, 0, 0), -1)
    cv2.putText(
        annotated,
        roi_text,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 255, 0),
        thickness,
    )

    banner_color = (46, 175, 76) if prediction_label == "Healthy" else (48, 59, 225)
    pred_text = f"{prediction_label}: {confidence * 100:.2f}%"
    (pw, ph), _ = cv2.getTextSize(pred_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.rectangle(annotated, (0, h - ph - 18), (pw + 22, h), banner_color, -1)
    cv2.putText(
        annotated,
        pred_text,
        (10, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
    )
    return annotated


def render_obb_roi(
    img_bgr: np.ndarray,
    roi_result: ROIResult,
    prediction_label: str,
    confidence: float,
) -> np.ndarray:
    """Draw Oriented Bounding Box (OBB) visualization matching Cell 26 of notebook."""
    annotated = img_bgr.copy()
    h, w = annotated.shape[:2]
    x1, y1, x2, y2 = roi_result.bbox

    cx, cy = roi_result.obb_center or ((x1 + x2) // 2, (y1 + y2) // 2)
    box_w, box_h = roi_result.obb_size or (max(1, x2 - x1), max(1, y2 - y1))
    angle = float(roi_result.rotation_angle or 0.0)

    # 1. Green rotated OBB boundary
    corners = draw_rotated_box(annotated, (cx, cy), box_w, box_h, angle, (0, 255, 0), 3)

    # 2. Blue axis-aligned reference rectangle
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)

    # 3. Red center point
    cv2.circle(annotated, (cx, cy), 6, (0, 0, 255), -1)
    cv2.circle(annotated, (cx, cy), 10, (0, 0, 255), 2)

    # 4. Cyan rotation arc
    arc_r = max(16, min(40, min(w, h) // 10))
    cv2.ellipse(annotated, (cx, cy), (arc_r, arc_r), 0, 0, angle, (255, 255, 0), 2)

    # 5. Yellow corner circles
    if corners is not None:
        for corner in corners:
            cv2.circle(annotated, (int(corner[0]), int(corner[1])), 5, (0, 255, 255), 2)

    # 6. Orange rotation angle arrow
    angle_rad = np.radians(angle)
    arrow_len = max(24, min(60, min(w, h) // 6))
    ex = int(cx + arrow_len * np.cos(angle_rad))
    ey = int(cy + arrow_len * np.sin(angle_rad))
    cv2.arrowedLine(annotated, (cx, cy), (ex, ey), (0, 165, 255), 2, tipLength=0.3)

    coverage = (box_w * box_h) / max(1, w * h) * 100.0
    font_scale = max(0.48, min(0.75, w / 850.0))
    thickness = 2
    obb_text = f"OBB: {box_w}x{box_h} | Angle: {angle:.1f} deg | Cov: {coverage:.1f}%"
    (tw, th), _ = cv2.getTextSize(obb_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    tx = max(6, min(x1, w - tw - 14))
    ty = max(th + 14, y1 - 8)
    cv2.rectangle(annotated, (tx - 4, ty - th - 6), (tx + tw + 6, ty + 6), (0, 0, 0), -1)
    cv2.putText(annotated, obb_text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)

    banner_color = (46, 175, 76) if prediction_label == "Healthy" else (48, 59, 225)
    pred_text = f"{prediction_label}: {confidence * 100:.2f}%"
    (pw, ph), _ = cv2.getTextSize(pred_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.rectangle(annotated, (0, h - ph - 18), (pw + 22, h), banner_color, -1)
    cv2.putText(annotated, pred_text, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
    return annotated


class MastitisInferenceService:
    """Manages ROI detection, DINO/DINOv2 feature extraction, and per-mode MLP prediction."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transforms = build_dino_transforms()

        self.modes: dict[str, ModeModelState] = {
            mode_key: ModeModelState(mode=mode_key)
            for mode_key in CLASSIFICATION_MODES
        }
        self._backbone_cache: dict[int, tuple[nn.Module, str]] = {}

        self.roi_model: Any = None
        self.roi_model_name: str | None = None

    # Backward-compatible properties delegating to the default ("clinical") mode
    @property
    def mlp_model(self) -> MLPClassifier | None:
        return self.modes[DEFAULT_MODE].mlp_model

    @mlp_model.setter
    def mlp_model(self, value: MLPClassifier | None) -> None:
        self.modes[DEFAULT_MODE].mlp_model = value

    @property
    def mlp_path(self) -> Path | None:
        return self.modes[DEFAULT_MODE].mlp_path

    @mlp_path.setter
    def mlp_path(self, value: Path | None) -> None:
        self.modes[DEFAULT_MODE].mlp_path = value

    @property
    def input_dim(self) -> int | None:
        return self.modes[DEFAULT_MODE].input_dim

    @input_dim.setter
    def input_dim(self, value: int | None) -> None:
        self.modes[DEFAULT_MODE].input_dim = value

    @property
    def hidden_dim(self) -> int | None:
        return self.modes[DEFAULT_MODE].hidden_dim

    @hidden_dim.setter
    def hidden_dim(self, value: int | None) -> None:
        self.modes[DEFAULT_MODE].hidden_dim = value

    @property
    def num_classes(self) -> int | None:
        return self.modes[DEFAULT_MODE].num_classes

    @num_classes.setter
    def num_classes(self, value: int | None) -> None:
        self.modes[DEFAULT_MODE].num_classes = value

    @property
    def dino_model(self) -> nn.Module | None:
        return self.modes[DEFAULT_MODE].dino_model

    @dino_model.setter
    def dino_model(self, value: nn.Module | None) -> None:
        self.modes[DEFAULT_MODE].dino_model = value
        if value is None:
            self._backbone_cache.clear()
            for state in self.modes.values():
                state.dino_model = None

    @property
    def backbone_name(self) -> str | None:
        return self.modes[DEFAULT_MODE].backbone_name

    @backbone_name.setter
    def backbone_name(self, value: str | None) -> None:
        self.modes[DEFAULT_MODE].backbone_name = value

    @property
    def load_error(self) -> str | None:
        return self.modes[DEFAULT_MODE].load_error

    @load_error.setter
    def load_error(self, value: str | None) -> None:
        self.modes[DEFAULT_MODE].load_error = value

    @staticmethod
    def validate_mode(mode: str | None) -> str:
        normalized = (mode or DEFAULT_MODE).strip().lower()
        if normalized not in CLASSIFICATION_MODES:
            raise ValueError(
                f"Unsupported classification mode '{mode}'. "
                f"Expected one of: {sorted(CLASSIFICATION_MODES.keys())}"
            )
        return normalized

    def resolve_mlp_path(self, mode: str, explicit_path: Path | None = None) -> Path:
        mode = self.validate_mode(mode)
        if explicit_path is not None:
            return explicit_path

        if mode == "clinical":
            if DEFAULT_MLP_PATH.exists():
                return DEFAULT_MLP_PATH
            alt = MODELS_DIR / "clinical" / "mlp_classifier_best.pth"
            if alt.exists():
                return alt
            return DEFAULT_MLP_PATH

        # Sub-clinical mode
        if os.getenv("SUBCLINICAL_MLP_MODEL_PATH"):
            return SUBCLINICAL_MLP_PATH
        primary = MODELS_DIR / "subclinical" / "mlp_classifier_best.pth"
        if primary.exists():
            return primary
        alt = MODELS_DIR / "mlp_subclinical_best.pth"
        if alt.exists():
            return alt
        return primary

    def get_upload_target_path(self, mode: str) -> Path:
        mode = self.validate_mode(mode)
        if mode == "clinical":
            return DEFAULT_MLP_PATH
        if os.getenv("SUBCLINICAL_MLP_MODEL_PATH"):
            return SUBCLINICAL_MLP_PATH
        return MODELS_DIR / "subclinical" / "mlp_classifier_best.pth"

    def _load_yolo_if_available(self) -> None:
        self.roi_model = None
        self.roi_model_name = None
        for candidate in YOLO_CANDIDATE_PATHS:
            if candidate.exists():
                try:
                    from ultralytics import YOLO

                    self.roi_model = YOLO(str(candidate))
                    self.roi_model_name = candidate.name
                    return
                except Exception:
                    continue

    def _load_backbone_for_dim(self, feature_dim: int) -> tuple[nn.Module, str]:
        if feature_dim in self._backbone_cache:
            return self._backbone_cache[feature_dim]

        for state in self.modes.values():
            if (
                state.dino_model is not None
                and state.input_dim == feature_dim
                and state.backbone_name is not None
            ):
                self._backbone_cache[feature_dim] = (
                    state.dino_model,
                    state.backbone_name,
                )
                return state.dino_model, state.backbone_name

        candidates: list[str] = []
        if DINO_BACKBONE != "auto":
            candidates.append(DINO_BACKBONE)

        if feature_dim == 384:
            candidates.extend(["dino_vits16", "timm_dino_vits16", "timm_dinov2_vits14"])
        elif feature_dim == 768:
            candidates.extend(["timm_dinov2_vitb14", "dino_vitb16", "timm_dino_vitb16"])
        elif feature_dim == 2048:
            candidates.append("resnet50")
        else:
            candidates.extend(["timm_dinov2_vitb14", "dino_vits16", "resnet50"])

        errors: list[str] = []
        for choice in dict.fromkeys(candidates):
            try:
                model, label = self._init_single_backbone(choice)
                model = model.to(self.device)
                model.eval()
                self._backbone_cache[feature_dim] = (model, label)
                return model, label
            except Exception as exc:
                errors.append(f"{choice}: {exc}")

        raise RuntimeError(
            f"Unable to load a feature extractor matching input_dim={feature_dim}. "
            f"Tried: {'; '.join(errors)}"
        )

    def _init_single_backbone(self, choice: str) -> tuple[nn.Module, str]:
        if choice in ("timm_dinov2", "timm_dinov2_vitb14"):
            import timm

            m = timm.create_model("vit_base_patch16_dinov2.lvd142m", pretrained=True)
            return m, "timm:vit_base_patch16_dinov2.lvd142m"

        if choice == "timm_dinov2_vits14":
            import timm

            m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True)
            return m, "timm:vit_small_patch14_dinov2.lvd142m"

        if choice == "timm_dino_vits16":
            import timm

            m = timm.create_model("vit_small_patch16_224.dino", pretrained=True)
            return m, "timm:vit_small_patch16_224.dino"

        if choice == "timm_dino_vitb16":
            import timm

            m = timm.create_model("vit_base_patch16_224.dino", pretrained=True)
            return m, "timm:vit_base_patch16_224.dino"

        if choice == "dino_vits16":
            m = torch.hub.load("facebookresearch/dino:main", "dino_vits16")
            return m, "torch.hub:facebookresearch/dino:dino_vits16"

        if choice == "dino_vitb16":
            m = torch.hub.load("facebookresearch/dino:main", "dino_vitb16")
            return m, "torch.hub:facebookresearch/dino:dino_vitb16"

        if choice == "resnet50":
            from torchvision.models import ResNet50_Weights, resnet50

            base = resnet50(weights=ResNet50_Weights.DEFAULT)
            m = nn.Sequential(*list(base.children())[:-1])
            return m, "torchvision:resnet50"

        raise ValueError(f"Unknown backbone option: {choice}")

    def _load_single_mode(self, mode: str, mlp_path: Path | None = None) -> None:
        state = self.modes[mode]
        target_path = self.resolve_mlp_path(mode, mlp_path)

        if not target_path.exists():
            state.mlp_model = None
            state.mlp_path = target_path
            state.input_dim = None
            state.hidden_dim = None
            state.num_classes = None
            state.dino_model = None
            state.backbone_name = None
            state.load_error = (
                f"Trained model file for '{mode}' not found at '{target_path}'. "
                "Place 'mlp_classifier_best.pth' in the expected folder or upload it via the UI."
            )
            return

        try:
            raw_ckpt = torch.load(target_path, map_location=self.device)
            state_dict = extract_state_dict(raw_ckpt)

            fc1_w = state_dict["fc1.weight"]
            fc2_w = state_dict["fc2.weight"]
            hidden_dim, input_dim = int(fc1_w.shape[0]), int(fc1_w.shape[1])
            num_classes = int(fc2_w.shape[0])

            backbone, backbone_name = self._load_backbone_for_dim(input_dim)

            mlp = MLPClassifier(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_classes=num_classes,
            )
            mlp.load_state_dict(state_dict)
            mlp = mlp.to(self.device)
            mlp.eval()

            state.mlp_model = mlp
            state.mlp_path = target_path
            state.input_dim = input_dim
            state.hidden_dim = hidden_dim
            state.num_classes = num_classes
            state.dino_model = backbone
            state.backbone_name = backbone_name
            state.load_error = None
        except Exception as exc:
            state.mlp_model = None
            state.mlp_path = target_path
            state.load_error = str(exc)

    def load_models(
        self, mlp_path: Path | None = None, mode: str | None = None
    ) -> dict[str, Any]:
        """Load MLP checkpoint(s), matching DINO/DINOv2 backbone, and optional YOLO ROI model."""
        with self._lock:
            self._load_yolo_if_available()
            if mode is None and mlp_path is None:
                for mode_key in CLASSIFICATION_MODES:
                    self._load_single_mode(mode_key)
                return self._build_status_unlocked(DEFAULT_MODE)

            target_mode = self.validate_mode(mode)
            self._load_single_mode(target_mode, mlp_path=mlp_path)
            return self._build_status_unlocked(target_mode)

    def _build_mode_summary_unlocked(self, mode: str) -> dict[str, Any]:
        cfg = CLASSIFICATION_MODES[mode]
        state = self.modes[mode]
        expected_path = state.mlp_path or self.resolve_mlp_path(mode)
        return {
            "mode": mode,
            "mode_label": cfg.label,
            "short_label": cfg.short_label,
            "description": cfg.description,
            "positive_class": cfg.positive_class,
            "positive_label": cfg.positive_label,
            "model_loaded": state.mlp_model is not None and state.dino_model is not None,
            "model_path": str(expected_path),
            "device": str(self.device),
            "backbone": state.backbone_name,
            "input_dim": state.input_dim,
            "hidden_dim": state.hidden_dim,
            "num_classes": state.num_classes,
            "classes": list(cfg.class_names),
            "roi_mode": f"yolo:{self.roi_model_name}"
            if self.roi_model is not None
            else "hsv_content_based",
            "yolo_model": self.roi_model_name,
            "error": state.load_error,
        }

    def _build_status_unlocked(self, mode: str = DEFAULT_MODE) -> dict[str, Any]:
        mode = self.validate_mode(mode)
        active = self._build_mode_summary_unlocked(mode)
        active["modes"] = {
            mode_key: self._build_mode_summary_unlocked(mode_key)
            for mode_key in CLASSIFICATION_MODES
        }
        return active

    def get_status(self, mode: str = DEFAULT_MODE) -> dict[str, Any]:
        return self._build_status_unlocked(mode)

    def extract_roi(self, img_bgr: np.ndarray) -> ROIResult:
        """Extract ROI using YOLO if loaded, else HSV content-based fallback."""
        h, w = img_bgr.shape[:2]
        if self.roi_model is not None:
            try:
                results = self.roi_model(
                    img_bgr, conf=ROI_CONF_THRESHOLD, verbose=False
                )[0]
                boxes_obj = results.boxes
                is_obb = False
                if (boxes_obj is None or len(boxes_obj) == 0) and getattr(
                    results, "obb", None
                ) is not None:
                    boxes_obj = results.obb
                    is_obb = True

                if boxes_obj is not None and len(boxes_obj) > 0:
                    scores = boxes_obj.conf.cpu().numpy()
                    best_idx = int(np.argmax(scores))
                    best_conf = float(scores[best_idx])
                    if best_conf >= ROI_CONF_THRESHOLD:
                        xyxy = boxes_obj.xyxy.cpu().numpy()[best_idx]
                        x1, y1, x2, y2 = xyxy
                        box_w = x2 - x1
                        box_h = y2 - y1
                        pad_x = int(box_w * ROI_EXPANSION)
                        pad_y = int(box_h * ROI_EXPANSION)
                        ix1 = max(0, int(x1 - pad_x))
                        iy1 = max(0, int(y1 - pad_y))
                        ix2 = min(w, int(x2 + pad_x))
                        iy2 = min(h, int(y2 + pad_y))
                        roi = img_bgr[iy1:iy2, ix1:ix2]
                        if roi.size > 0:
                            obb_center = ((ix1 + ix2) // 2, (iy1 + iy2) // 2)
                            obb_size = (ix2 - ix1, iy2 - iy1)
                            angle = 0.0
                            if is_obb and hasattr(boxes_obj, "xywhr"):
                                xywhr = boxes_obj.xywhr.cpu().numpy()[best_idx]
                                obb_center = (int(xywhr[0]), int(xywhr[1]))
                                obb_size = (
                                    max(1, int(xywhr[2] * (1.0 + ROI_EXPANSION))),
                                    max(1, int(xywhr[3] * (1.0 + ROI_EXPANSION))),
                                )
                                angle = float(np.degrees(xywhr[4]))
                            else:
                                hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
                                lower = np.array([0, 30, 50], dtype=np.uint8)
                                upper = np.array([180, 255, 255], dtype=np.uint8)
                                mask = cv2.inRange(hsv, lower, upper)
                                bbox_mask = np.zeros_like(mask)
                                cv2.rectangle(
                                    bbox_mask,
                                    (int(x1), int(y1)),
                                    (int(x2), int(y2)),
                                    255,
                                    -1,
                                )
                                obj_mask = cv2.bitwise_and(mask, bbox_mask)
                                angle = estimate_rotation_angle(obj_mask)

                            return ROIResult(
                                roi_bgr=roi,
                                bbox=(ix1, iy1, ix2, iy2),
                                method="yolo",
                                det_confidence=best_conf,
                                obb_center=obb_center,
                                obb_size=obb_size,
                                rotation_angle=round(angle, 2),
                            )
            except Exception:
                pass

        return extract_roi_content_based(img_bgr, expansion_factor=ROI_EXPANSION)

    def predict_image_bytes(
        self,
        image_bytes: bytes,
        filename: str,
        include_previews: bool = True,
        mode: str = DEFAULT_MODE,
    ) -> dict[str, Any]:
        """Run full ROI -> DINOv2 feature extraction -> MLP classification for one image."""
        mode = self.validate_mode(mode)
        cfg = CLASSIFICATION_MODES[mode]
        state = self.modes[mode]

        if state.mlp_model is None or state.dino_model is None:
            raise RuntimeError(
                state.load_error
                or f"Model for '{mode}' is not loaded. Place 'mlp_classifier_best.pth' in the expected directory."
            )

        img_bgr = decode_image_bytes(image_bytes)
        orig_h, orig_w = img_bgr.shape[:2]

        roi_result = self.extract_roi(img_bgr)
        roi_h, roi_w = roi_result.roi_bgr.shape[:2]
        coverage_percent = round(
            (roi_w * roi_h) / max(1, orig_w * orig_h) * 100.0, 2
        )

        roi_rgb = cv2.cvtColor(roi_result.roi_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(roi_rgb)
        img_tensor = self.transforms(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            feat = state.dino_model(img_tensor)
            if isinstance(feat, tuple):
                feat = feat[0]
            feat = feat.view(feat.size(0), -1)

            if state.input_dim is not None and feat.shape[1] != state.input_dim:
                raise RuntimeError(
                    f"Feature dimension mismatch: backbone '{state.backbone_name}' produced "
                    f"{feat.shape[1]} dims, but MLP expects {state.input_dim}."
                )

            logits = state.mlp_model(feat)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        class_names = cfg.class_names
        pred_idx = int(np.argmax(probs))
        pred_label = (
            class_names[pred_idx]
            if pred_idx < len(class_names)
            else f"Class_{pred_idx}"
        )
        confidence = float(probs[pred_idx])

        prob_map = {
            (class_names[i] if i < len(class_names) else f"Class_{i}"): round(
                float(probs[i]), 6
            )
            for i in range(len(probs))
        }

        annotated_b64 = None
        roi_crop_b64 = None
        obb_b64 = None
        if include_previews:
            annotated_img = render_annotated_roi(
                img_bgr, roi_result.bbox, pred_label, confidence
            )
            annotated_b64 = encode_bgr_to_data_url(annotated_img)
            roi_crop_b64 = encode_bgr_to_data_url(roi_result.roi_bgr, max_width=512)
            obb_img = render_obb_roi(img_bgr, roi_result, pred_label, confidence)
            obb_b64 = encode_bgr_to_data_url(obb_img)

        return {
            "filename": filename,
            "mode": mode,
            "status": "success",
            "prediction": pred_label,
            "label_code": pred_idx,
            "confidence": round(confidence, 6),
            "probabilities": prob_map,
            "roi_info": {
                "method": roi_result.method,
                "bbox": list(roi_result.bbox),
                "roi_width": roi_w,
                "roi_height": roi_h,
                "original_width": orig_w,
                "original_height": orig_h,
                "coverage_percent": coverage_percent,
                "detection_confidence": roi_result.det_confidence,
                "rotation_angle": roi_result.rotation_angle,
            },
            "annotated_image_base64": annotated_b64,
            "roi_crop_base64": roi_crop_b64,
            "obb_image_base64": obb_b64,
            "error": None,
        }

