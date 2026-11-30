import { apiRequest } from './api';

export const eventService = {
  getEvents: ({ tableId, eventType, startTime, endTime, limit = 50, offset = 0 } = {}) => {
    const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (tableId) params.append('table_id', tableId);
    if (eventType) params.append('event_type', eventType);
    if (startTime) params.append('start_time', startTime);
    if (endTime) params.append('end_time', endTime);
    return apiRequest(`/api/events?${params.toString()}`);
  },

  getFootfall: (limit = 50, offset = 0) => 
    apiRequest(`/api/events/footfall?limit=${limit}&offset=${offset}`),

  getHealth: () => 
    apiRequest('/api/health'),
};
