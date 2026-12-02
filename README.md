# Goat Mastitis Classification — DINOv2 + MLP Web App

Full-stack web application built from `dinov2_MLP_notebook_pipeline.ipynb` using **FastAPI** (backend) and **React + Vite** (frontend) for single and multi-image classification across **both research modes**:

1. **Healthy vs Clinical Mastitis** (`/clinical`) — `Healthy` vs `Clinical_Mastitis`
2. **Healthy vs Sub-clinical Mastitis** (`/subclinical`) — `Healthy` vs `Sub_clinical_Mastitis`

## Project Structure

- `.venv/` — Python 3.11 virtual environment with PyTorch, TorchVision, timm, Ultralytics, OpenCV, and FastAPI
- `backend/` — FastAPI inference service (`app/main.py`, `app/model.py`, `app/config.py`)
- `backend/models/` — Place trained MLP weights and optional YOLO ROI weights here:
  - Clinical Mastitis (`Healthy` vs `Clinical_Mastitis`): `backend/models/mlp_classifier_best.pth`
  - Sub-clinical Mastitis (`Healthy` vs `Sub_clinical_Mastitis`): `backend/models/subclinical/mlp_classifier_best.pth` (or `backend/models/mlp_subclinical_best.pth`)
  - Optional YOLO ROI model (shared across both modes): `backend/models/best.pt`, `backend/models/yolo26n-obb.pt`, or `backend/models/yolov8n.pt`
- `frontend/` — React + Vite web UI with two dedicated mode pages, drag-and-drop multi-image upload, side-by-side ROI Marked + Extracted ROI Image + OBB Rotated previews, complete per-mode results table & summary metrics, and CSV export

## Setup & Model Placement

1. Copy your trained **Clinical Mastitis** MLP weights to `backend/models/mlp_classifier_best.pth`.
2. Copy your trained **Sub-clinical Mastitis** MLP weights (saved by `dinov2_MLP_notebook_pipeline.ipynb`) to `backend/models/subclinical/mlp_classifier_best.pth`.
   - Alternatively, you can upload each `.pth` checkpoint directly inside its corresponding page in the web UI using **Upload Weights (.pth)**.
3. *(Optional)* Copy your YOLO ROI weights (`best.pt` or `yolo26n-obb.pt`) into `backend/models/`. If omitted, the backend automatically uses the notebook's HSV content-based ROI fallback (`extract_roi_content_based`).

> The backend automatically inspects `fc1.weight` inside each `mlp_classifier_best.pth` checkpoint to match the exact feature dimension used during training (`384` for `dino_vits16`, `768` for `vit_base_patch16_dinov2.lvd142m`, or `2048` for `resnet50`).

## Running the App

### 1. Start the FastAPI Backend

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

Or in a single command without activating the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

> **Note:** Always use `python -m uvicorn ...` (or `.\.venv\Scripts\python.exe -m uvicorn ...`) rather than bare `uvicorn` so it uses `.venv\Scripts\python.exe` cleanly.

### 2. Start the React Vite Frontend

In a second terminal:

```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173/clinical` (Healthy vs Clinical Mastitis) or `http://localhost:5173/subclinical` (Healthy vs Sub-clinical Mastitis) in your browser.

## Deployment (Render + Vercel)

### 1. Deploy Backend on Render (Docker)

- Root `Dockerfile`, `.dockerignore`, and `render.yaml` are configured for Render.
- Create a **New Web Service** on Render from your GitHub repo:
  - **Runtime:** `Docker` (leave Root Directory blank so Render uses `./Dockerfile`)
  - **Health Check Path:** `/api/health`
  - Both `backend/models/mlp_classifier_best.pth` and `backend/models/subclinical/mlp_classifier_best.pth` are copied into the image and pre-cached with `dino_vits16`.
- Copy your Render backend URL (e.g. `https://capriscan-mastitis-api.onrender.com`).

### 2. Deploy Frontend on Vercel

- Import the same GitHub repo on Vercel:
  - **Root Directory:** `frontend`
  - **Framework Preset:** `Vite` (Build Command: `npm run build`, Output Directory: `dist`)
  - **Environment Variable:** `VITE_API_BASE_URL=https://capriscan-mastitis-api.onrender.com`
- `frontend/vercel.json` handles SPA routing so `/clinical` and `/subclinical` work directly and on page refresh.

