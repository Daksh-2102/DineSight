import { apiRequest } from './api';

export const eventService = {
  getEvents: ({ tableId, eventType, startTime, endTime, sessionId, limit = 50, offset = 0 } = {}) => {
    const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (tableId) params.append('table_id', tableId);
    if (eventType) params.append('event_type', eventType);
    if (startTime) params.append('start_time', startTime);
    if (endTime) params.append('end_time', endTime);
    if (sessionId) params.append('session_id', sessionId);
    return apiRequest(`/api/events?${params.toString()}`);
  },

  getFootfall: (limit = 50, offset = 0, sessionId = null) => {
    const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (sessionId) params.append('session_id', sessionId);
    return apiRequest(`/api/events/footfall?${params.toString()}`);
  },

  getHealth: () => apiRequest('/api/health'),
};
