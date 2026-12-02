import React, { useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Download,
  ImagePlus,
  LayoutGrid,
  Loader2,
  Scan,
  ShieldAlert,
  Sparkles,
  Table2,
  Trash2,
  Upload,
} from "lucide-react";

const ACCEPTED_TYPES = ".jpg,.jpeg,.png,.bmp,.gif,.webp,image/*";

export function formatPct(val) {
  if (typeof val !== "number" || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(2)}%`;
}

function formatNum(val, suffix = "") {
  if (typeof val !== "number" || Number.isNaN(val)) return "—";
  return `${val}${suffix}`;
}

function downloadPredictionsCsv(results, modeConfig) {
  const positiveKey = modeConfig.positiveClass;
  const header = [
    "image",
    "mode",
    "prediction",
    "confidence",
    "label_code",
    "healthy_prob",
    `${positiveKey.toLowerCase()}_prob`,
    "roi_method",
    "roi_bbox",
    "roi_width",
    "roi_height",
    "original_width",
    "original_height",
    "roi_coverage_percent",
    "rotation_angle_deg",
    "detection_confidence",
  ];

  const rows = results
    .filter((r) => r.status === "success")
    .map((r) => [
      `"${String(r.filename || "").replaceAll('"', '""')}"`,
      r.mode || modeConfig.key,
      r.prediction,
      r.confidence,
      r.label_code,
      r.probabilities?.Healthy ?? "",
      r.probabilities?.[positiveKey] ?? "",
      r.roi_info?.method ?? "",
      `"${JSON.stringify(r.roi_info?.bbox ?? [])}"`,
      r.roi_info?.roi_width ?? "",
      r.roi_info?.roi_height ?? "",
      r.roi_info?.original_width ?? "",
      r.roi_info?.original_height ?? "",
      r.roi_info?.coverage_percent ?? "",
      r.roi_info?.rotation_angle ?? "",
      r.roi_info?.detection_confidence ?? "",
    ]);

  const csv = [header.join(","), ...rows.map((row) => row.join(","))].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = modeConfig.csvFilename;
  link.click();
  URL.revokeObjectURL(url);
}

export default function ClassificationPage({
  modeConfig,
  modeHealth,
  backendOffline,
  pageState,
  onUpdatePageState,
  onAddFiles,
  onRemoveQueuedFile,
  onClearQueue,
  onRunPrediction,
  predicting,
  onOpenLightbox,
}) {
  const [dragActive, setDragActive] = useState(false);
  const imageInputRef = useRef(null);

  const {
    queuedFiles,
    includePreviews,
    batchResponse,
    errorBanner,
    infoBanner,
    filterTab,
    resultDisplayMode,
    cardViewMode,
  } = pageState;

  const modelLoaded = Boolean(modeHealth?.model_loaded);
  const positiveClass = modeConfig.positiveClass;
  const positiveLabel = modeConfig.positiveLabel;

  const filteredResults = useMemo(() => {
    const items = batchResponse?.results || [];
    if (filterTab === "healthy") {
      return items.filter((r) => r.prediction === "Healthy");
    }
    if (filterTab === "positive") {
      return items.filter((r) => r.prediction === positiveClass);
    }
    if (filterTab === "errors") {
      return items.filter((r) => r.status === "error");
    }
    return items;
  }, [batchResponse, filterTab, positiveClass]);

  const positiveCount = useMemo(() => {
    if (!batchResponse?.summary) return 0;
    const summary = batchResponse.summary;
    if (typeof summary.positive_count === "number") {
      return summary.positive_count;
    }
    if (modeConfig.key === "clinical") {
      return summary.clinical_mastitis_count ?? 0;
    }
    return summary.subclinical_mastitis_count ?? 0;
  }, [batchResponse, modeConfig.key]);

  const healthyPct =
    batchResponse?.summary?.class_percentages?.Healthy ??
    (batchResponse?.summary?.succeeded > 0
      ? Math.round(
          (batchResponse.summary.healthy_count /
            batchResponse.summary.succeeded) *
            10000
        ) / 100
      : 0);

  const positivePct =
    batchResponse?.summary?.class_percentages?.[positiveClass] ??
    (batchResponse?.summary?.succeeded > 0
      ? Math.round((positiveCount / batchResponse.summary.succeeded) * 10000) /
        100
      : 0);

  return (
    <div className="mode-page">
      <section className={`mode-hero ${modeConfig.accentTone}`}>
        <div className="mode-hero-copy">
          <span className={`mode-tag ${modeConfig.accentTone}`}>
            {modeConfig.badgeText}
          </span>
          <h2>{modeConfig.title}</h2>
          <p>{modeConfig.subtitle}</p>
        </div>

        <div className="mode-hero-classes">
          <div className="class-chip healthy">
            <span className="class-code">0</span>
            <span>Healthy</span>
          </div>
          <span className="vs-label">vs</span>
          <div className={`class-chip ${modeConfig.accentTone}`}>
            <span className="class-code">1</span>
            <span>{positiveClass}</span>
          </div>
        </div>
      </section>

      {backendOffline && (
        <div className="alert-banner error">
          <div>
            <div className="alert-title">
              <AlertTriangle size={18} />
              FastAPI Backend Unreachable
            </div>
            <div className="alert-body">
              Start the backend server inside <code>.venv</code> with{" "}
              <code>
                .venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend
                --host 127.0.0.1 --port 8000 --reload
              </code>{" "}
              and click <strong>Reload Model</strong>.
            </div>
          </div>
        </div>
      )}

      {!backendOffline && modeHealth && !modelLoaded && (
        <div className="alert-banner warning">
          <div>
            <div className="alert-title">
              <AlertTriangle size={18} />
              Trained {modeConfig.shortTitle} MLP Checkpoint Not Loaded Yet
            </div>
            <div className="alert-body">
              Place your trained <code>mlp_classifier_best.pth</code> for{" "}
              <strong>{modeConfig.title}</strong> into{" "}
              <code>{modeHealth.model_path || modeConfig.defaultModelHint}</code>{" "}
              and click <strong>Reload Model</strong>, or click{" "}
              <strong>Upload Weights (.pth)</strong> in the top bar.
              {modeHealth.error ? (
                <div style={{ marginTop: 6 }}>
                  <strong>Status detail:</strong> {modeHealth.error}
                </div>
              ) : null}
            </div>
          </div>
        </div>
      )}

      {errorBanner && (
        <div className="alert-banner error">
          <div>
            <div className="alert-title">
              <ShieldAlert size={18} />
              Error
            </div>
            <div className="alert-body">{errorBanner}</div>
          </div>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onUpdatePageState({ errorBanner: null })}
          >
            Dismiss
          </button>
        </div>
      )}

      {infoBanner && (
        <div className="alert-banner info">
          <div>
            <div className="alert-title">
              <CheckCircle2 size={18} />
              Model Updated
            </div>
            <div className="alert-body">{infoBanner}</div>
          </div>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onUpdatePageState({ infoBanner: null })}
          >
            Dismiss
          </button>
        </div>
      )}

      <section className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <Upload size={18} />
              Upload Single or Multiple Udder Images ({modeConfig.shortTitle})
            </h3>
            <p className="card-subtitle">
              Extracts the ROI (YOLO / HSV fallback), computes DINO / DINOv2
              embeddings, and classifies into <strong>Healthy</strong> vs{" "}
              <strong>{positiveClass}</strong>.
            </p>
          </div>
        </div>

        <div
          className={`dropzone ${dragActive ? "active" : ""}`}
          onClick={() => imageInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            onAddFiles(e.dataTransfer.files);
          }}
        >
          <div className="dropzone-icon">
            <ImagePlus size={24} />
          </div>
          <h3>Drop udder images here or click to browse</h3>
          <p>
            Select one or many images (.jpg, .jpeg, .png, .bmp, .gif, .webp) for{" "}
            <strong>{modeConfig.title}</strong>
          </p>
          <input
            ref={imageInputRef}
            type="file"
            accept={ACCEPTED_TYPES}
            multiple
            hidden
            onChange={(e) => {
              onAddFiles(e.target.files);
              e.target.value = "";
            }}
          />
        </div>

        {queuedFiles.length > 0 && (
          <>
            <div className="queue-controls">
              <label className="toggle-label">
                <input
                  type="checkbox"
                  checked={includePreviews}
                  onChange={(e) =>
                    onUpdatePageState({ includePreviews: e.target.checked })
                  }
                />
                Generate ROI image, ROI boundary markers &amp; OBB previews
              </label>

              <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn"
                  onClick={onClearQueue}
                  disabled={predicting}
                >
                  <Trash2 size={15} />
                  Clear ({queuedFiles.length})
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={onRunPrediction}
                  disabled={predicting || !modelLoaded || backendOffline}
                  title={
                    !modelLoaded
                      ? `Load ${modeConfig.shortTitle} mlp_classifier_best.pth before classifying`
                      : `Run ${modeConfig.title} classification`
                  }
                >
                  {predicting ? (
                    <>
                      <Loader2 size={16} className="spin" />
                      Classifying {queuedFiles.length} image
                      {queuedFiles.length > 1 ? "s" : ""}...
                    </>
                  ) : (
                    <>
                      <Sparkles size={16} />
                      Classify {queuedFiles.length} Image
                      {queuedFiles.length > 1 ? "s" : ""}
                    </>
                  )}
                </button>
              </div>
            </div>

            <div className="queue-grid">
              {queuedFiles.map((item) => (
                <div className="queue-item" key={item.id}>
                  <img src={item.previewUrl} alt={item.file.name} />
                  <button
                    type="button"
                    className="queue-remove"
                    aria-label={`Remove ${item.file.name}`}
                    onClick={() => onRemoveQueuedFile(item.id)}
                  >
                    ×
                  </button>
                  <div className="queue-item-name" title={item.file.name}>
                    {item.file.name}
                  </div>
                </div>
              ))}
            </div>
          </>
        )}
      </section>

      {batchResponse && (
        <>
          <section className="summary-grid">
            <div className="stat-card">
              <div className="stat-label">Classification Mode</div>
              <div className="stat-value stat-mode">
                {batchResponse.summary.mode_label || modeConfig.title}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Processed</div>
              <div className="stat-value">
                {batchResponse.summary.succeeded} / {batchResponse.summary.total}
              </div>
              {batchResponse.summary.failed > 0 && (
                <div className="stat-sub">
                  {batchResponse.summary.failed} failed
                </div>
              )}
            </div>
            <div className="stat-card">
              <div className="stat-label">Healthy (0)</div>
              <div className="stat-value healthy">
                {batchResponse.summary.healthy_count}
              </div>
              <div className="stat-sub">{healthyPct}% of batch</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">{positiveLabel} (1)</div>
              <div className={`stat-value ${modeConfig.accentTone}`}>
                {positiveCount}
              </div>
              <div className="stat-sub">{positivePct}% of batch</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Avg Confidence</div>
              <div className="stat-value">
                {formatPct(batchResponse.summary.average_confidence)}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Avg ROI Coverage</div>
              <div className="stat-value">
                {formatNum(batchResponse.summary.average_roi_coverage, "%")}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Batch Time</div>
              <div className="stat-value">
                {batchResponse.summary.processing_time_ms} ms
              </div>
            </div>
          </section>

          <section className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">
                  <Activity size={18} />
                  Classification &amp; ROI Results — {modeConfig.title}
                </h3>
                <p className="card-subtitle">
                  Showing both the marked detection view and extracted ROI image,
                  plus probabilities, bounding box coordinates, coverage %, and
                  OBB rotation angle. Click any image to zoom.
                </p>
              </div>

              <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
                <div className="filter-tabs" aria-label="Result filter">
                  <button
                    type="button"
                    className={`filter-tab ${filterTab === "all" ? "active" : ""}`}
                    onClick={() => onUpdatePageState({ filterTab: "all" })}
                  >
                    All ({batchResponse.results.length})
                  </button>
                  <button
                    type="button"
                    className={`filter-tab ${
                      filterTab === "healthy" ? "active" : ""
                    }`}
                    onClick={() => onUpdatePageState({ filterTab: "healthy" })}
                  >
                    Healthy ({batchResponse.summary.healthy_count})
                  </button>
                  <button
                    type="button"
                    className={`filter-tab ${
                      filterTab === "positive" ? "active" : ""
                    }`}
                    onClick={() => onUpdatePageState({ filterTab: "positive" })}
                  >
                    {positiveLabel} ({positiveCount})
                  </button>
                  {batchResponse.summary.failed > 0 && (
                    <button
                      type="button"
                      className={`filter-tab ${
                        filterTab === "errors" ? "active" : ""
                      }`}
                      onClick={() => onUpdatePageState({ filterTab: "errors" })}
                    >
                      Errors ({batchResponse.summary.failed})
                    </button>
                  )}
                </div>

                <div className="filter-tabs" aria-label="Layout toggle">
                  <button
                    type="button"
                    className={`filter-tab ${
                      resultDisplayMode === "both" ? "active" : ""
                    }`}
                    onClick={() => onUpdatePageState({ resultDisplayMode: "both" })}
                  >
                    Cards + Table
                  </button>
                  <button
                    type="button"
                    className={`filter-tab ${
                      resultDisplayMode === "cards" ? "active" : ""
                    }`}
                    onClick={() => onUpdatePageState({ resultDisplayMode: "cards" })}
                  >
                    <LayoutGrid size={13} style={{ marginRight: 4, verticalAlign: "-2px" }} />
                    Cards
                  </button>
                  <button
                    type="button"
                    className={`filter-tab ${
                      resultDisplayMode === "table" ? "active" : ""
                    }`}
                    onClick={() => onUpdatePageState({ resultDisplayMode: "table" })}
                  >
                    <Table2 size={13} style={{ marginRight: 4, verticalAlign: "-2px" }} />
                    Table
                  </button>
                </div>

                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    downloadPredictionsCsv(batchResponse.results, modeConfig)
                  }
                  disabled={batchResponse.summary.succeeded === 0}
                >
                  <Download size={14} />
                  Export CSV
                </button>
              </div>
            </div>

            {batchResponse.summary.succeeded > 0 && (
              <div className="batch-dist-bar">
                <div className="batch-dist-labels">
                  <span>
                    Healthy: <strong>{batchResponse.summary.healthy_count}</strong>{" "}
                    ({healthyPct}%)
                  </span>
                  <span>
                    {positiveClass}: <strong>{positiveCount}</strong> (
                    {positivePct}%)
                  </span>
                </div>
                <div className="prob-track">
                  <div
                    className="prob-fill-healthy"
                    style={{ width: `${healthyPct}%` }}
                  />
                  <div
                    className={`prob-fill-${modeConfig.accentTone}`}
                    style={{ width: `${positivePct}%` }}
                  />
                </div>
              </div>
            )}

            {(resultDisplayMode === "both" || resultDisplayMode === "cards") && (
              <div className="results-grid">
                {filteredResults.map((item) => {
                  const hasAnnotated = Boolean(item.annotated_image_base64);
                  const hasCrop = Boolean(item.roi_crop_base64);
                  const hasObb = Boolean(item.obb_image_base64);
                  const activeView =
                    cardViewMode[item._id] ||
                    (hasAnnotated ? "annotated" : "original");
                  const primarySrc =
                    activeView === "annotated" && hasAnnotated
                      ? item.annotated_image_base64
                      : activeView === "obb" && hasObb
                      ? item.obb_image_base64
                      : item.originalPreviewUrl;

                  const healthyProb = item.probabilities?.Healthy ?? 0;
                  const positiveProb = item.probabilities?.[positiveClass] ?? 0;
                  const isHealthy = item.prediction === "Healthy";

                  return (
                    <article className="result-card" key={item._id}>
                      <div className="result-visuals-split">
                        <div
                          className="result-media"
                          onClick={() =>
                            primarySrc &&
                            onOpenLightbox({
                              src: primarySrc,
                              caption: `${item.filename} (${
                                activeView === "obb"
                                  ? "OBB Detection"
                                  : activeView === "annotated"
                                  ? "ROI Marked"
                                  : "Original"
                              }) — ${item.prediction || "Error"} (${formatPct(
                                item.confidence
                              )})`,
                            })
                          }
                        >
                          {primarySrc ? (
                            <img src={primarySrc} alt={item.filename} />
                          ) : (
                            <span className="no-preview-text">
                              No preview available
                            </span>
                          )}

                          {item.status === "success" &&
                            (hasAnnotated || hasObb || item.originalPreviewUrl) && (
                              <div
                                className="view-switcher"
                                onClick={(e) => e.stopPropagation()}
                              >
                                {hasAnnotated && (
                                  <button
                                    type="button"
                                    className={`view-btn ${
                                      activeView === "annotated" ? "active" : ""
                                    }`}
                                    onClick={() =>
                                      onUpdatePageState({
                                        cardViewMode: {
                                          ...cardViewMode,
                                          [item._id]: "annotated",
                                        },
                                      })
                                    }
                                  >
                                    ROI Marked
                                  </button>
                                )}
                                {hasObb && (
                                  <button
                                    type="button"
                                    className={`view-btn ${
                                      activeView === "obb" ? "active" : ""
                                    }`}
                                    onClick={() =>
                                      onUpdatePageState({
                                        cardViewMode: {
                                          ...cardViewMode,
                                          [item._id]: "obb",
                                        },
                                      })
                                    }
                                  >
                                    OBB
                                  </button>
                                )}
                                {item.originalPreviewUrl && (
                                  <button
                                    type="button"
                                    className={`view-btn ${
                                      activeView === "original" ? "active" : ""
                                    }`}
                                    onClick={() =>
                                      onUpdatePageState({
                                        cardViewMode: {
                                          ...cardViewMode,
                                          [item._id]: "original",
                                        },
                                      })
                                    }
                                  >
                                    Original
                                  </button>
                                )}
                              </div>
                            )}
                        </div>

                        <div
                          className="roi-crop-panel"
                          onClick={() =>
                            hasCrop &&
                            onOpenLightbox({
                              src: item.roi_crop_base64,
                              caption: `${item.filename} — Extracted ROI Image (${item.roi_info?.roi_width}×${item.roi_info?.roi_height}, ${item.roi_info?.coverage_percent}% coverage)`,
                            })
                          }
                          title={hasCrop ? "Click to enlarge Extracted ROI Image" : undefined}
                        >
                          <div className="roi-panel-label">
                            <Scan size={12} />
                            ROI Image
                          </div>
                          {hasCrop ? (
                            <img
                              src={item.roi_crop_base64}
                              alt={`ROI crop for ${item.filename}`}
                            />
                          ) : (
                            <span className="no-preview-text">
                              {item.status === "error"
                                ? "Unavailable"
                                : "ROI preview disabled"}
                            </span>
                          )}
                          {item.roi_info && (
                            <div className="roi-panel-foot">
                              {item.roi_info.roi_width}×{item.roi_info.roi_height} ·{" "}
                              {item.roi_info.coverage_percent}%
                            </div>
                          )}
                        </div>
                      </div>

                      <div className="result-body">
                        <div className="result-top">
                          <div>
                            <div className="result-filename">{item.filename}</div>
                            <div className="result-mode-label">
                              Mode: {modeConfig.title}
                              {item.label_code !== null &&
                              item.label_code !== undefined
                                ? ` · Label Code: ${item.label_code}`
                                : ""}
                            </div>
                          </div>
                          {item.status === "success" ? (
                            <span
                              className={`badge ${
                                isHealthy ? "healthy" : modeConfig.accentTone
                              }`}
                            >
                              {item.prediction} · {formatPct(item.confidence)}
                            </span>
                          ) : (
                            <span className="badge error">Error</span>
                          )}
                        </div>

                        {item.status === "success" ? (
                          <>
                            <div className="prob-row">
                              <div className="prob-header">
                                <span>Healthy: {formatPct(healthyProb)}</span>
                                <span>
                                  {positiveClass}: {formatPct(positiveProb)}
                                </span>
                              </div>
                              <div className="prob-track">
                                <div
                                  className="prob-fill-healthy"
                                  style={{ width: `${healthyProb * 100}%` }}
                                />
                                <div
                                  className={`prob-fill-${modeConfig.accentTone}`}
                                  style={{ width: `${positiveProb * 100}%` }}
                                />
                              </div>
                            </div>

                            {item.roi_info && (
                              <div className="roi-meta">
                                <div>
                                  ROI Method:{" "}
                                  <strong>{item.roi_info.method}</strong>
                                </div>
                                <div>
                                  Coverage:{" "}
                                  <strong>
                                    {item.roi_info.coverage_percent}%
                                  </strong>
                                </div>
                                <div>
                                  ROI Size:{" "}
                                  <strong>
                                    {item.roi_info.roi_width}×
                                    {item.roi_info.roi_height}
                                  </strong>
                                </div>
                                <div>
                                  Original:{" "}
                                  <strong>
                                    {item.roi_info.original_width}×
                                    {item.roi_info.original_height}
                                  </strong>
                                </div>
                                <div>
                                  BBox:{" "}
                                  <strong>
                                    [{item.roi_info.bbox?.join(", ")}]
                                  </strong>
                                </div>
                                <div>
                                  OBB Angle:{" "}
                                  <strong>
                                    {item.roi_info.rotation_angle !== null &&
                                    item.roi_info.rotation_angle !== undefined
                                      ? `${item.roi_info.rotation_angle}°`
                                      : "—"}
                                  </strong>
                                </div>
                                {item.roi_info.detection_confidence !== null &&
                                  item.roi_info.detection_confidence !==
                                    undefined && (
                                    <div>
                                      YOLO Conf:{" "}
                                      <strong>
                                        {formatPct(
                                          item.roi_info.detection_confidence
                                        )}
                                      </strong>
                                    </div>
                                  )}
                              </div>
                            )}
                          </>
                        ) : (
                          <div className="error-msg">{item.error}</div>
                        )}
                      </div>
                    </article>
                  );
                })}
              </div>
            )}

            {(resultDisplayMode === "both" || resultDisplayMode === "table") && (
              <div
                className="results-table-wrap"
                style={resultDisplayMode === "both" ? { marginTop: 22 } : undefined}
              >
                <div className="results-table-header">
                  <h4>Complete Classification Output Table ({modeConfig.title})</h4>
                  <span>{filteredResults.length} row(s)</span>
                </div>
                <div className="table-scroll">
                  <table className="results-table">
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>Image</th>
                        <th>ROI Image</th>
                        <th>ROI Marked</th>
                        <th>Prediction</th>
                        <th>Code</th>
                        <th>Confidence</th>
                        <th>Healthy Prob</th>
                        <th>{positiveClass} Prob</th>
                        <th>ROI Method</th>
                        <th>ROI Size</th>
                        <th>Original</th>
                        <th>Coverage</th>
                        <th>OBB Angle</th>
                        <th>BBox</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredResults.map((item, idx) => {
                        const isSuccess = item.status === "success";
                        const isHealthy = item.prediction === "Healthy";
                        return (
                          <tr key={`${item._id}-row`}>
                            <td>{idx + 1}</td>
                            <td className="td-filename">{item.filename}</td>
                            <td>
                              {item.roi_crop_base64 ? (
                                <img
                                  className="table-thumb"
                                  src={item.roi_crop_base64}
                                  alt={`ROI ${item.filename}`}
                                  onClick={() =>
                                    onOpenLightbox({
                                      src: item.roi_crop_base64,
                                      caption: `${item.filename} — ROI Image`,
                                    })
                                  }
                                />
                              ) : (
                                "—"
                              )}
                            </td>
                            <td>
                              {item.annotated_image_base64 ? (
                                <img
                                  className="table-thumb"
                                  src={item.annotated_image_base64}
                                  alt={`Marked ${item.filename}`}
                                  onClick={() =>
                                    onOpenLightbox({
                                      src: item.annotated_image_base64,
                                      caption: `${item.filename} — ROI Marked`,
                                    })
                                  }
                                />
                              ) : (
                                "—"
                              )}
                            </td>
                            <td>
                              {isSuccess ? (
                                <span
                                  className={`badge ${
                                    isHealthy ? "healthy" : modeConfig.accentTone
                                  }`}
                                >
                                  {item.prediction}
                                </span>
                              ) : (
                                <span className="badge error">
                                  Error: {item.error}
                                </span>
                              )}
                            </td>
                            <td>{item.label_code ?? "—"}</td>
                            <td>{formatPct(item.confidence)}</td>
                            <td>{formatPct(item.probabilities?.Healthy)}</td>
                            <td>
                              {formatPct(item.probabilities?.[positiveClass])}
                            </td>
                            <td>{item.roi_info?.method ?? "—"}</td>
                            <td>
                              {item.roi_info
                                ? `${item.roi_info.roi_width}×${item.roi_info.roi_height}`
                                : "—"}
                            </td>
                            <td>
                              {item.roi_info
                                ? `${item.roi_info.original_width}×${item.roi_info.original_height}`
                                : "—"}
                            </td>
                            <td>
                              {item.roi_info
                                ? `${item.roi_info.coverage_percent}%`
                                : "—"}
                            </td>
                            <td>
                              {item.roi_info?.rotation_angle !== null &&
                              item.roi_info?.rotation_angle !== undefined
                                ? `${item.roi_info.rotation_angle}°`
                                : "—"}
                            </td>
                            <td className="td-mono">
                              {item.roi_info?.bbox
                                ? `[${item.roi_info.bbox.join(", ")}]`
                                : "—"}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
