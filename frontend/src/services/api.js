import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "http://localhost:8000",
  timeout: 15000,
});

export async function getHealth() {
  const response = await api.get("/health");
  return response.data;
}

export async function getAuthStatus() {
  const response = await api.get("/auth/status");
  return response.data;
}

export async function getDriveFiles() {
  const response = await api.get("/drive/files");
  return response.data;
}

export function connectGoogleDrive() {
  window.location.href = `${api.defaults.baseURL}/auth/google`;
}

export async function syncDrive(forceFull = false, background = false) {
  const response = await api.post(
    "/sync-drive",
    { force_full: forceFull, background },
    { timeout: background ? 15000 : 120000 }
  );
  return response.data;
}

export async function getSyncStatus() {
  const response = await api.get("/sync-status");
  return response.data;
}

export async function getDocuments() {
  const response = await api.get("/documents");
  return response.data;
}

export async function askQuestion(
  query,
  topK = 5,
  filters = null,
  history = []
) {
  const payload = { query, top_k: topK };
  if (filters && Object.keys(filters).length > 0) {
    payload.filters = filters;
  }
  if (history && history.length > 0) {
    payload.history = history.slice(-6).map((m) => ({
      role: m.role,
      content: m.content,
    }));
  }
  const response = await api.post("/ask", payload, { timeout: 90000 });
  return response.data;
}

export default api;
