# Trained Model Weights Directory

Place your trained checkpoints from `dinov2_MLP_notebook_pipeline.ipynb` in this folder:

1. **Clinical Mastitis (`Healthy` vs `Clinical_Mastitis`) — MLP Classifier weights**:
   - `backend/models/mlp_classifier_best.pth`

2. **Sub-clinical Mastitis (`Healthy` vs `Sub_clinical_Mastitis`) — MLP Classifier weights**:
   - `backend/models/subclinical/mlp_classifier_best.pth` (or `backend/models/mlp_subclinical_best.pth`)
   - Saved in the notebook via `torch.save(classifier.state_dict(), MODELS_DIR / "mlp_classifier_best.pth")`.
   - The backend automatically inspects `fc1.weight` inside each `mlp_classifier_best.pth` to match the exact feature dimension (`384` for `dino_vits16`, `768` for `vit_base_patch16_dinov2.lvd142m`, or `2048` for `resnet50`).

3. **Optional — YOLO ROI detection weights (shared across both modes)**:
   - `backend/models/best.pt`, `backend/models/yolo26n-obb.pt`, or `backend/models/yolov8n.pt`
   - If not provided, the backend automatically uses the notebook's HSV content-based ROI fallback (`extract_roi_content_based`).

You can either copy the `.pth` files here and click **Reload Model** in the web UI, or upload each `.pth` file directly from its corresponding page in the web UI.

