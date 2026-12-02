export const CLASSIFICATION_MODES = {
  clinical: {
    key: "clinical",
    path: "/clinical",
    title: "Healthy vs Clinical Mastitis",
    shortTitle: "Clinical Mastitis",
    badgeText: "Study 1 · Clinical",
    subtitle:
      "DINO / DINOv2 + MLP Classification Pipeline for Healthy vs Clinical Mastitis",
    positiveClass: "Clinical_Mastitis",
    positiveLabel: "Clinical Mastitis",
    defaultModelHint: "backend/models/mlp_classifier_best.pth",
    csvFilename: "clinical_mastitis_predictions.csv",
    accentTone: "clinical",
  },
  subclinical: {
    key: "subclinical",
    path: "/subclinical",
    title: "Healthy vs Sub-clinical Mastitis",
    shortTitle: "Sub-clinical Mastitis",
    badgeText: "Study 2 · Sub-clinical",
    subtitle:
      "DINOv2 + MLP + OBB/ROI Pipeline (dinov2_MLP_notebook_pipeline.ipynb) for Healthy vs Sub-clinical Mastitis",
    positiveClass: "Sub_clinical_Mastitis",
    positiveLabel: "Sub-clinical Mastitis",
    defaultModelHint: "backend/models/subclinical/mlp_classifier_best.pth",
    csvFilename: "subclinical_mastitis_predictions.csv",
    accentTone: "subclinical",
  },
};

export const MODE_ORDER = ["clinical", "subclinical"];
