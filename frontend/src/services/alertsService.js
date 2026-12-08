import { apiRequest } from './api';

export const alertsService = {
  getActiveAlerts: (sessionId = null) => {
    const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : '';
    return apiRequest(`/api/alerts/active${query}`);
  },

  getThresholds: () => apiRequest('/api/alerts/thresholds'),

  updateThresholds: (thresholds) =>
    apiRequest('/api/alerts/thresholds', {
      method: 'PUT',
      body: JSON.stringify(thresholds),
    }),
};
