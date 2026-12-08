import { apiRequest } from './api';

export const tableService = {
  getTables: (activeOnly = true, sessionId = null) => {
    const params = new URLSearchParams({ active_only: String(activeOnly) });
    if (sessionId) params.append('session_id', sessionId);
    return apiRequest(`/api/tables?${params.toString()}`);
  },

  getTableStates: (sessionId = null) => {
    const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : '';
    return apiRequest(`/api/tables/states${query}`);
  },

  getTableById: (tableId) =>
    apiRequest(`/api/tables/${tableId}`),

  getTableHistory: (tableId, limit = 50, offset = 0, sessionId = null) => {
    const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (sessionId) params.append('session_id', sessionId);
    return apiRequest(`/api/tables/${tableId}/history?${params.toString()}`);
  },
};
