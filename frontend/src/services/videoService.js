import { apiRequest } from './api';

const BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

export const videoService = {
  getSources: () => apiRequest('/api/video/sources'),

  getRois: (sessionId = null) => {
    const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : '';
    return apiRequest(`/api/video/rois${query}`);
  },

  getStatus: () => apiRequest('/api/video/status'),

  getStreamUrl: () => `${BASE_URL}/api/video/feed`,

  start: (payload = {}) =>
    apiRequest('/api/video/start', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  pause: () =>
    apiRequest('/api/video/pause', {
      method: 'POST',
    }),

  resume: () =>
    apiRequest('/api/video/resume', {
      method: 'POST',
    }),

  restart: () =>
    apiRequest('/api/video/restart', {
      method: 'POST',
    }),

  stop: () =>
    apiRequest('/api/video/stop', {
      method: 'POST',
    }),

  listSessions: () => apiRequest('/api/sessions'),

  deleteSession: (sessionId, confirm = true) =>
    apiRequest(`/api/sessions/${encodeURIComponent(sessionId)}?confirm=${confirm}`, {
      method: 'DELETE',
    }),
};
