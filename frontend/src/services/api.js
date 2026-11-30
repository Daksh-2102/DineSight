/**
 * Centralized API client for DineSight AI FastAPI backend.
 * Uses Vite proxy (/api) by default or configurable VITE_API_BASE_URL.
 */

const BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

export class ApiError extends Error {
  constructor(message, status = 0, data = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.data = data;
  }
}

export async function apiRequest(endpoint, options = {}) {
  const url = `${BASE_URL}${endpoint}`;
  const headers = {
    'Content-Type': 'application/json',
    ...(options.headers || {}),
  };

  try {
    const res = await fetch(url, { ...options, headers });
    
    // Read raw response text once to avoid "body stream already read" TypeError
    const rawText = await res.text();
    let parsedBody = null;
    if (rawText) {
      try {
        parsedBody = JSON.parse(rawText);
      } catch {
        parsedBody = null;
      }
    }

    if (!res.ok) {
      const errMsg = (parsedBody && parsedBody.detail)
        ? (typeof parsedBody.detail === 'string' ? parsedBody.detail : JSON.stringify(parsedBody.detail))
        : rawText
          ? rawText.slice(0, 150)
          : `API request failed with HTTP ${res.status}`;

      throw new ApiError(errMsg, res.status, parsedBody);
    }

    return parsedBody;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError(
      'Cannot connect to backend server. Please ensure FastAPI is running on http://127.0.0.1:8000',
      0,
      null
    );
  }
}
