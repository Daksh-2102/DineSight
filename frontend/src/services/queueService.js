import { apiRequest } from './api';

export const queueService = {
  getCurrentQueue: (sessionId = null) => {
    const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : '';
    return apiRequest(`/api/queue/current${query}`);
  },

  getQueueStatistics: (startTime = null, endTime = null, sessionId = null) => {
    const params = new URLSearchParams();
    if (startTime) params.append('start_time', startTime);
    if (endTime) params.append('end_time', endTime);
    if (sessionId) params.append('session_id', sessionId);
    const query = params.toString() ? `?${params.toString()}` : '';
    return apiRequest(`/api/queue/statistics${query}`);
  },

  getQueueHistory: (limit = 50, offset = 0, sessionId = null) => {
    const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (sessionId) params.append('session_id', sessionId);
    return apiRequest(`/api/queue/history?${params.toString()}`);
  },
};
