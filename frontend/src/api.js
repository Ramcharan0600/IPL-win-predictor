// Base URL of the API. Empty = same origin (Vite proxy in development, or the API serving the built app).
const BASE = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

async function request(path, options) {
  let res;
  try {
    res = await fetch(BASE + path, options);
  } catch {
    throw new Error("Cannot reach the API. Is the backend running?");
  }
  let data = null;
  try {
    data = await res.json();
  } catch {
    /* non-JSON body */
  }
  if (res.ok && data === null) {
    throw new Error("The server did not return JSON for " + path + ". Is the API running and is this path proxied?");
  }
  if (!res.ok) {
    const e = data?.error;
    const detail = e?.details?.map((d) => (d.field ? `${d.field}: ${d.message}` : d.message ?? d)).join("; ");
    throw new Error(e ? `${e.message}${detail ? " " + detail : ""}` : `Request failed (HTTP ${res.status})`);
  }
  return data;
}

const post = (path, body) =>
  request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const getHealth = () => request("/health");
export const getModelInfo = () => request("/model-info");
export const getModels = () => request("/models");
export const getOptions = () => request("/options");
export async function getDocumentation() {
  let res;
  try { res = await fetch(BASE + "/documentation"); } catch { throw new Error("Cannot reach the API. Is the backend running?"); }
  if (!res.ok) throw new Error(`Documentation not available (HTTP ${res.status})`);
  return res.text();
}
export const getProject = () => request("/project");
export const getSamples = () => request("/samples");
export const predictWin = (body) => post("/predict", body);
export const predictScore = (body) => post("/predict-score", body);
export const winCurve = (body) => post("/win-curve", body);
