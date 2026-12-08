import { apiRequest, getAuthToken } from './api';

const BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

export const analyticsService = {
  getOverview: (sessionId = null) => {
    const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : '';
    return apiRequest(`/api/analytics/overview${query}`);
  },

  getOccupancyHistory: (limit = 100, offset = 0, startTime = null, endTime = null, sessionId = null) => {
    const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (startTime) params.append('start_time', startTime);
    if (endTime) params.append('end_time', endTime);
    if (sessionId) params.append('session_id', sessionId);
    return apiRequest(`/api/analytics/occupancy?${params.toString()}`);
  },

  getTableUtilization: (sessionId = null) => {
    const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : '';
    return apiRequest(`/api/analytics/table-utilization${query}`);
  },

  getPeakHours: (sessionId = null) => {
    const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : '';
    return apiRequest(`/api/analytics/peak-hours${query}`);
  },

  downloadReport: async (period = 'daily', format = 'csv', sessionId = null) => {
    const token = getAuthToken();
    const params = new URLSearchParams({ period, format });
    if (sessionId) params.append('session_id', sessionId);
    const res = await fetch(`${BASE_URL}/api/analytics/export?${params.toString()}`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!res.ok) {
      throw new Error(`Export failed (HTTP ${res.status})`);
    }
    const blob = await res.blob();
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const slug = sessionId ? `${sessionId.toLowerCase()}_` : '';
    a.download = `dinesight_${slug}${period}_report.${format}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.URL.revokeObjectURL(url);
  },
};
