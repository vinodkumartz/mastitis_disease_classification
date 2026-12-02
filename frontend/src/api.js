const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");

async function parseJsonResponse(res) {
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text || `HTTP ${res.status}` };
  }
  if (!res.ok) {
    const message = data?.detail || data?.error || `Request failed (${res.status})`;
    const err = new Error(message);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

export async function fetchModes() {
  const res = await fetch(`${API_BASE}/api/modes`);
  return parseJsonResponse(res);
}

export async function fetchHealth(mode = "clinical") {
  const res = await fetch(
    `${API_BASE}/api/health?mode=${encodeURIComponent(mode)}`
  );
  return parseJsonResponse(res);
}

export async function reloadModel(mode = "clinical") {
  const res = await fetch(
    `${API_BASE}/api/model/reload?mode=${encodeURIComponent(mode)}`,
    { method: "POST" }
  );
  return parseJsonResponse(res);
}

export async function uploadModelWeights(file, mode = "clinical") {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("mode", mode);
  const res = await fetch(
    `${API_BASE}/api/model/upload?mode=${encodeURIComponent(mode)}`,
    {
      method: "POST",
      body: formData,
    }
  );
  return parseJsonResponse(res);
}

export async function predictImages(
  files,
  includePreviews = true,
  mode = "clinical"
) {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  formData.append("include_previews", String(includePreviews));
  formData.append("mode", mode);
  const res = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    body: formData,
  });
  return parseJsonResponse(res);
}

