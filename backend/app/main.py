"""FastAPI application for Goat Mastitis Classification (DINOv2 + MLP)."""

from __future__ import annotations

import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import (
    ALLOWED_EXTENSIONS,
    CLASSIFICATION_MODES,
    DEFAULT_MLP_PATH,
    DEFAULT_MODE,
    MAX_UPLOAD_FILES,
    MODELS_DIR,
)
from .model import MastitisInferenceService

service = MastitisInferenceService()


def _validate_mode_or_400(mode: str | None) -> str:
    try:
        return service.validate_mode(mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.load_models()
    yield


app = FastAPI(
    title="Goat Mastitis Classification API",
    description=(
        "DINOv2 + MLP classification pipeline with YOLO/HSV ROI extraction "
        "for Healthy vs Clinical Mastitis and Healthy vs Sub-clinical Mastitis."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.api_route("/", methods=["GET", "HEAD"])
def root() -> dict[str, Any]:
    """Root endpoint returning API status and available endpoints."""
    return {
        "status": "ok",
        "service": "CapriScan AI — Goat Mastitis Classification API",
        "version": "2.0.0",
        "endpoints": {
            "health": "/api/health",
            "modes": "/api/modes",
            "predict": "/api/predict",
            "docs": "/docs",
        },
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Avoid 404 noise in logs when browsers request /favicon.ico."""
    return Response(status_code=204)


@app.get("/api/modes")
def list_modes() -> dict[str, Any]:
    """List available classification modes and their loaded model status."""
    status = service.get_status(DEFAULT_MODE)
    return {
        "status": "ok",
        "default_mode": DEFAULT_MODE,
        "modes": status["modes"],
    }


@app.get("/api/health")
@app.get("/api/modes/{mode}/health")
def health(mode: str = DEFAULT_MODE) -> dict[str, Any]:
    """Return service health and model status for the requested mode."""
    normalized_mode = _validate_mode_or_400(mode)
    status = service.get_status(normalized_mode)
    return {
        "status": "ok",
        **status,
    }


@app.post("/api/model/reload")
@app.post("/api/modes/{mode}/reload")
def reload_model(mode: str = DEFAULT_MODE) -> dict[str, Any]:
    """Reload MLP checkpoint(s) and optional YOLO weights from backend/models/."""
    if mode.strip().lower() == "all":
        status = service.load_models()
        return {
            "status": "ok" if status["model_loaded"] else "model_missing",
            **status,
        }

    normalized_mode = _validate_mode_or_400(mode)
    status = service.load_models(mode=normalized_mode)
    return {
        "status": "ok" if status["model_loaded"] else "model_missing",
        **status,
    }


async def _handle_upload_model(file: UploadFile, mode: str) -> dict[str, Any]:
    normalized_mode = _validate_mode_or_400(mode)
    filename = file.filename or "mlp_classifier_best.pth"
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pth", ".pt"}:
        raise HTTPException(
            status_code=400,
            detail="Invalid checkpoint format. Please upload a PyTorch .pth or .pt file.",
        )

    target_path = (
        DEFAULT_MLP_PATH
        if normalized_mode == "clinical"
        else service.get_upload_target_path(normalized_mode)
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    temp_path = target_path.parent / f".upload_tmp_{normalized_mode}.pth"
    backup_path = target_path.parent / f".backup_mlp_{normalized_mode}.pth"

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded checkpoint file is empty.")

    temp_path.write_bytes(contents)

    had_existing = target_path.exists()
    if had_existing:
        shutil.copy2(target_path, backup_path)

    shutil.move(str(temp_path), str(target_path))
    status = service.load_models(mlp_path=target_path, mode=normalized_mode)

    if not status["model_loaded"]:
        if had_existing and backup_path.exists():
            shutil.move(str(backup_path), str(target_path))
            service.load_models(mlp_path=target_path, mode=normalized_mode)
        elif target_path.exists():
            target_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=f"Failed to load uploaded checkpoint: {status.get('error')}",
        )

    backup_path.unlink(missing_ok=True)
    return {
        "status": "ok",
        "message": (
            f"Model '{filename}' loaded successfully for "
            f"{CLASSIFICATION_MODES[normalized_mode].label}."
        ),
        **status,
    }


@app.post("/api/model/upload")
async def upload_model(
    file: UploadFile = File(...),
    mode: str = Query(DEFAULT_MODE),
    mode_form: str | None = Form(None, alias="mode"),
) -> dict[str, Any]:
    """Upload a trained mlp_classifier_best.pth checkpoint and activate it for a mode."""
    selected_mode = mode_form or mode
    return await _handle_upload_model(file=file, mode=selected_mode)


@app.post("/api/modes/{mode}/upload")
async def upload_model_for_mode(
    mode: str,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Upload a trained mlp_classifier_best.pth checkpoint for a specific mode."""
    return await _handle_upload_model(file=file, mode=mode)


async def _handle_predict(
    files: list[UploadFile],
    include_previews: bool,
    mode: str,
) -> dict[str, Any]:
    normalized_mode = _validate_mode_or_400(mode)
    mode_cfg = CLASSIFICATION_MODES[normalized_mode]
    mode_status = service.get_status(normalized_mode)

    if not mode_status["model_loaded"]:
        raise HTTPException(
            status_code=503,
            detail=(
                mode_status.get("error")
                or f"Trained model for '{mode_cfg.label}' is not loaded yet. "
                "Place 'mlp_classifier_best.pth' in the expected models folder or upload it in the UI."
            ),
        )

    if not files:
        raise HTTPException(status_code=400, detail="No image files were uploaded.")
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files ({len(files)}). Maximum {MAX_UPLOAD_FILES} images per batch.",
        )

    start_time = time.perf_counter()
    results: list[dict[str, Any]] = []
    healthy_count = 0
    positive_count = 0
    succeeded = 0
    failed = 0
    conf_sum = 0.0
    coverage_sum = 0.0

    for upload in files:
        filename = upload.filename or "unnamed_image"
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            failed += 1
            results.append(
                {
                    "filename": filename,
                    "mode": normalized_mode,
                    "status": "error",
                    "prediction": None,
                    "label_code": None,
                    "confidence": None,
                    "probabilities": None,
                    "roi_info": None,
                    "annotated_image_base64": None,
                    "roi_crop_base64": None,
                    "obb_image_base64": None,
                    "error": f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
                }
            )
            continue

        try:
            image_bytes = await upload.read()
            if not image_bytes:
                raise ValueError("Uploaded file is empty.")

            pred = service.predict_image_bytes(
                image_bytes=image_bytes,
                filename=filename,
                include_previews=include_previews,
                mode=normalized_mode,
            )
            results.append(pred)
            succeeded += 1
            conf_sum += float(pred["confidence"])
            coverage_sum += float(pred["roi_info"]["coverage_percent"])
            if pred["prediction"] == "Healthy":
                healthy_count += 1
            elif pred["prediction"] == mode_cfg.positive_class:
                positive_count += 1
        except Exception as exc:
            failed += 1
            results.append(
                {
                    "filename": filename,
                    "mode": normalized_mode,
                    "status": "error",
                    "prediction": None,
                    "label_code": None,
                    "confidence": None,
                    "probabilities": None,
                    "roi_info": None,
                    "annotated_image_base64": None,
                    "roi_crop_base64": None,
                    "obb_image_base64": None,
                    "error": str(exc),
                }
            )

    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 1)
    avg_conf = round(conf_sum / succeeded, 6) if succeeded > 0 else 0.0
    avg_cov = round(coverage_sum / succeeded, 2) if succeeded > 0 else 0.0
    healthy_pct = round((healthy_count / succeeded) * 100.0, 2) if succeeded > 0 else 0.0
    positive_pct = round((positive_count / succeeded) * 100.0, 2) if succeeded > 0 else 0.0

    summary: dict[str, Any] = {
        "mode": normalized_mode,
        "mode_label": mode_cfg.label,
        "positive_class": mode_cfg.positive_class,
        "positive_label": mode_cfg.positive_label,
        "total": len(files),
        "succeeded": succeeded,
        "failed": failed,
        "healthy_count": healthy_count,
        "positive_count": positive_count,
        "clinical_mastitis_count": positive_count if normalized_mode == "clinical" else 0,
        "subclinical_mastitis_count": positive_count if normalized_mode == "subclinical" else 0,
        "class_counts": {
            "Healthy": healthy_count,
            mode_cfg.positive_class: positive_count,
        },
        "class_percentages": {
            "Healthy": healthy_pct,
            mode_cfg.positive_class: positive_pct,
        },
        "average_confidence": avg_conf,
        "average_roi_coverage": avg_cov,
        "processing_time_ms": elapsed_ms,
    }

    return {
        "mode": normalized_mode,
        "summary": summary,
        "results": results,
    }


@app.post("/api/predict")
async def predict_images(
    files: list[UploadFile] = File(...),
    include_previews: bool = Form(True),
    mode: str = Query(DEFAULT_MODE),
    mode_form: str | None = Form(None, alias="mode"),
) -> dict[str, Any]:
    """Classify one or more uploaded images under the selected mode."""
    selected_mode = mode_form or mode
    return await _handle_predict(
        files=files, include_previews=include_previews, mode=selected_mode
    )


@app.post("/api/modes/{mode}/predict")
async def predict_images_for_mode(
    mode: str,
    files: list[UploadFile] = File(...),
    include_previews: bool = Form(True),
) -> dict[str, Any]:
    """Classify one or more uploaded images under the path-specified mode."""
    return await _handle_predict(
        files=files, include_previews=include_previews, mode=mode
    )

