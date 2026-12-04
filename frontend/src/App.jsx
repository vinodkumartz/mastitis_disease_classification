import React, { useCallback, useEffect, useRef, useState } from "react";
import { FileUp, Loader2, Microscope, RefreshCw } from "lucide-react";
import icarLogo from "../ICAR-logo.png";
import {
  fetchHealth,
  predictImages,
  reloadModel,
  uploadModelWeights,
} from "./api.js";
import ClassificationPage from "./components/ClassificationPage.jsx";
import { CLASSIFICATION_MODES, MODE_ORDER } from "./modes.js";

function createInitialPageState() {
  return {
    queuedFiles: [],
    includePreviews: true,
    batchResponse: null,
    errorBanner: null,
    infoBanner: null,
    filterTab: "all",
    resultDisplayMode: "both",
    cardViewMode: {},
  };
}

function getInitialModeFromLocation() {
  if (typeof window === "undefined") return "clinical";
  const path = `${window.location.pathname} ${window.location.hash}`.toLowerCase();
  if (path.includes("subclinical") || path.includes("sub-clinical")) {
    return "subclinical";
  }
  return "clinical";
}

export default function App() {
  const [activeMode, setActiveMode] = useState(getInitialModeFromLocation);
  const [healthByMode, setHealthByMode] = useState({
    clinical: null,
    subclinical: null,
  });
  const [backendOffline, setBackendOffline] = useState(false);
  const [checkingHealth, setCheckingHealth] = useState(true);
  const [reloadingModel, setReloadingModel] = useState(false);
  const [uploadingModel, setUploadingModel] = useState(false);
  const [predictingMode, setPredictingMode] = useState(null);

  const [statesByMode, setStatesByMode] = useState(() => ({
    clinical: createInitialPageState(),
    subclinical: createInitialPageState(),
  }));
  const [lightbox, setLightbox] = useState(null);

  const modelInputRef = useRef(null);
  const statesRef = useRef(statesByMode);
  statesRef.current = statesByMode;

  const activeConfig = CLASSIFICATION_MODES[activeMode] || CLASSIFICATION_MODES.clinical;
  const activeHealth = healthByMode[activeMode] || null;
  const activePageState = statesByMode[activeMode];

  const applyHealthPayload = useCallback((payload) => {
    if (!payload) return;
    if (payload.modes) {
      setHealthByMode({
        clinical: payload.modes.clinical || null,
        subclinical: payload.modes.subclinical || null,
      });
    } else if (payload.mode) {
      setHealthByMode((prev) => ({
        ...prev,
        [payload.mode]: payload,
      }));
    }
  }, []);

  const refreshHealth = useCallback(
    async (mode = activeMode) => {
      setCheckingHealth(true);
      try {
        const data = await fetchHealth(mode);
        applyHealthPayload(data);
        setBackendOffline(false);
      } catch {
        setBackendOffline(true);
        setHealthByMode({ clinical: null, subclinical: null });
      } finally {
        setCheckingHealth(false);
      }
    },
    [activeMode, applyHealthPayload]
  );

  useEffect(() => {
    refreshHealth(activeMode);
  }, [refreshHealth, activeMode]);

  useEffect(() => {
    const onPopState = () => {
      setActiveMode(getInitialModeFromLocation());
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  useEffect(() => {
    return () => {
      Object.values(statesRef.current).forEach((st) => {
        st.queuedFiles.forEach((item) => URL.revokeObjectURL(item.previewUrl));
      });
    };
  }, []);

  const switchMode = (nextMode) => {
    if (!CLASSIFICATION_MODES[nextMode]) return;
    setActiveMode(nextMode);
    const targetPath = CLASSIFICATION_MODES[nextMode].path;
    if (window.location.pathname !== targetPath) {
      window.history.pushState({ mode: nextMode }, "", targetPath);
    }
  };

  const updatePageState = useCallback((mode, patch) => {
    setStatesByMode((prev) => ({
      ...prev,
      [mode]: {
        ...prev[mode],
        ...patch,
      },
    }));
  }, []);

  const addFilesToQueue = useCallback((mode, fileList) => {
    const incoming = Array.from(fileList || []).filter(
      (f) =>
        f.type.startsWith("image/") ||
        /\.(jpe?g|png|bmp|gif|webp)$/i.test(f.name || "")
    );
    if (incoming.length === 0) return;

    setStatesByMode((prev) => ({
      ...prev,
      [mode]: {
        ...prev[mode],
        errorBanner: null,
        queuedFiles: [
          ...prev[mode].queuedFiles,
          ...incoming.map((file, idx) => ({
            id: `${file.name}-${file.size}-${Date.now()}-${idx}`,
            file,
            previewUrl: URL.createObjectURL(file),
          })),
        ],
      },
    }));
  }, []);

  const removeQueuedFile = useCallback((mode, id) => {
    setStatesByMode((prev) => {
      const current = prev[mode];
      const target = current.queuedFiles.find((item) => item.id === id);
      if (target) URL.revokeObjectURL(target.previewUrl);
      return {
        ...prev,
        [mode]: {
          ...current,
          queuedFiles: current.queuedFiles.filter((item) => item.id !== id),
        },
      };
    });
  }, []);

  const clearQueue = useCallback((mode) => {
    setStatesByMode((prev) => {
      prev[mode].queuedFiles.forEach((item) =>
        URL.revokeObjectURL(item.previewUrl)
      );
      return {
        ...prev,
        [mode]: {
          ...prev[mode],
          queuedFiles: [],
        },
      };
    });
  }, []);

  const handleReloadModel = async () => {
    setReloadingModel(true);
    updatePageState(activeMode, { errorBanner: null, infoBanner: null });
    try {
      const data = await reloadModel(activeMode);
      applyHealthPayload(data);
      setBackendOffline(false);
      if (data.model_loaded) {
        updatePageState(activeMode, {
          infoBanner: `${activeConfig.title} model loaded (${data.backbone}, input_dim=${data.input_dim}, device=${data.device}).`,
        });
      }
    } catch (err) {
      updatePageState(activeMode, {
        errorBanner: err.message || "Failed to reload model.",
      });
    } finally {
      setReloadingModel(false);
    }
  };

  const handleUploadWeights = async (event) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    setUploadingModel(true);
    updatePageState(activeMode, { errorBanner: null, infoBanner: null });
    try {
      const data = await uploadModelWeights(file, activeMode);
      applyHealthPayload(data);
      setBackendOffline(false);
      updatePageState(activeMode, {
        infoBanner:
          data.message ||
          `Checkpoint '${file.name}' uploaded and activated for ${activeConfig.title}.`,
      });
    } catch (err) {
      updatePageState(activeMode, {
        errorBanner: err.message || "Failed to upload checkpoint file.",
      });
    } finally {
      setUploadingModel(false);
    }
  };

  const handleRunPrediction = async (mode) => {
    const current = statesRef.current[mode];
    if (!current || current.queuedFiles.length === 0) return;

    setPredictingMode(mode);
    updatePageState(mode, { errorBanner: null, infoBanner: null });

    try {
      const rawFiles = current.queuedFiles.map((item) => item.file);
      const originalByName = {};
      current.queuedFiles.forEach((item) => {
        if (!originalByName[item.file.name]) {
          originalByName[item.file.name] = item.previewUrl;
        }
      });

      const response = await predictImages(
        rawFiles,
        current.includePreviews,
        mode
      );
      const enrichedResults = response.results.map((r, index) => ({
        ...r,
        _id: `${mode}-${r.filename}-${index}-${Date.now()}`,
        originalPreviewUrl:
          current.queuedFiles[index]?.previewUrl ||
          originalByName[r.filename] ||
          null,
      }));

      updatePageState(mode, {
        batchResponse: {
          mode,
          summary: response.summary,
          results: enrichedResults,
        },
        filterTab: "all",
        cardViewMode: {},
      });
    } catch (err) {
      updatePageState(mode, {
        errorBanner: err.message || "Prediction failed.",
      });
    } finally {
      setPredictingMode(null);
    }
  };

  const modelLoaded = Boolean(activeHealth?.model_loaded);

  return (
    <div className="app-shell">
      <div className="icar-header">
        <div className="icar-header-inner">
          <div className="icar-logo-wrap">
            <img
              src={icarLogo}
              alt="ICAR Logo"
              className="icar-logo"
            />
          </div>
          <div className="icar-title-wrap">
            <h2>Indian Council of Agricultural Research (ICAR), New Delhi</h2>
          </div>
          <div className="icar-spacer" aria-hidden="true" />
        </div>
      </div>

      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-icon">
              <Microscope size={22} />
            </div>
            <div>
              <h1>CapriScan AI — Goat Mastitis Classifier</h1>
              <p>DINOv2 + MLP Pipeline · Clinical &amp; Sub-clinical Research</p>
            </div>
          </div>

          <nav className="mode-nav" aria-label="Classification pages">
            {MODE_ORDER.map((modeKey) => {
              const cfg = CLASSIFICATION_MODES[modeKey];
              const isActive = activeMode === modeKey;
              const isReady = Boolean(healthByMode[modeKey]?.model_loaded);
              return (
                <button
                  key={modeKey}
                  type="button"
                  className={`mode-nav-btn ${isActive ? "active" : ""} ${cfg.accentTone}`}
                  onClick={() => switchMode(modeKey)}
                >
                  <span
                    className={`nav-dot ${
                      backendOffline ? "offline" : isReady ? "online" : "warning"
                    }`}
                  />
                  <span>{cfg.title}</span>
                </button>
              );
            })}
          </nav>

          <div className="status-bar">
            {backendOffline ? (
              <span className="pill offline">
                <span className="dot" />
                Backend Offline
              </span>
            ) : modelLoaded ? (
              <span className="pill online">
                <span className="dot" />
                {activeConfig.shortTitle} Ready
              </span>
            ) : (
              <span className="pill warning">
                <span className="dot" />
                Awaiting {activeConfig.shortTitle} (.pth)
              </span>
            )}

            <button
              type="button"
              className="btn btn-sm"
              onClick={handleReloadModel}
              disabled={reloadingModel || checkingHealth}
            >
              <RefreshCw
                size={14}
                className={reloadingModel || checkingHealth ? "spin" : ""}
              />
              Reload Model
            </button>

            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={() => modelInputRef.current?.click()}
              disabled={uploadingModel || backendOffline}
            >
              {uploadingModel ? (
                <Loader2 size={14} className="spin" />
              ) : (
                <FileUp size={14} />
              )}
              Upload Weights (.pth)
            </button>

            <input
              ref={modelInputRef}
              type="file"
              accept=".pth,.pt"
              hidden
              onChange={handleUploadWeights}
            />
          </div>
        </div>
      </header>

      <main className="main-content">
        <ClassificationPage
          modeConfig={activeConfig}
          modeHealth={activeHealth}
          backendOffline={backendOffline}
          pageState={activePageState}
          onUpdatePageState={(patch) => updatePageState(activeMode, patch)}
          onAddFiles={(files) => addFilesToQueue(activeMode, files)}
          onRemoveQueuedFile={(id) => removeQueuedFile(activeMode, id)}
          onClearQueue={() => clearQueue(activeMode)}
          onRunPrediction={() => handleRunPrediction(activeMode)}
          predicting={predictingMode === activeMode}
          onOpenLightbox={setLightbox}
        />
      </main>

      {lightbox && (
        <div
          className="lightbox-backdrop"
          onClick={() => setLightbox(null)}
        >
          <div
            className="lightbox-content"
            onClick={(e) => e.stopPropagation()}
          >
            <img src={lightbox.src} alt={lightbox.caption} />
            <div className="lightbox-caption">
              <span>{lightbox.caption}</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setLightbox(null)}
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

