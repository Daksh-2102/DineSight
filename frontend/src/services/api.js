/**
 * Centralized API client for DineSight AI FastAPI backend.
 * Uses Vite proxy (/api) by default or configurable VITE_API_BASE_URL.
 */

const BASE_URL = import.meta.env.VITE_API_BASE_URL || '';
const TOKEN_KEY = 'dinesight_auth_token';

export function getAuthToken() {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setAuthToken(token) {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    // Ignore storage errors
  }
}

export function clearAuthToken() {
  setAuthToken(null);
}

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
  const token = getAuthToken();
  const headers = {
    'Content-Type': 'application/json',
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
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
