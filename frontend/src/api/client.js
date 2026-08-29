// [Adiya] API client — STUB.
// Base URL for the FastAPI backend (see backend/main.py).

const BASE_URL = "http://localhost:8000";

export async function uploadPaper(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${BASE_URL}/upload`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`Upload failed: ${res.status}`);
  return res.json();
}

export async function listPapers() {
  const res = await fetch(`${BASE_URL}/papers`);
  if (!res.ok) throw new Error(`Failed to list papers: ${res.status}`);
  return res.json();
}

// TODO(Adiya): add queryPapers(), comparePapers(), getGaps() once
// Anushka's /query, /compare, /gaps endpoints are implemented.
