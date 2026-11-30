import { apiRequest } from './api';

export const queueService = {
  getCurrentQueue: () => 
    apiRequest('/api/queue/current'),

  getQueueStatistics: (startTime, endTime) => {
    const params = new URLSearchParams();
    if (startTime) params.append('start_time', startTime);
    if (endTime) params.append('end_time', endTime);
    const query = params.toString() ? `?${params.toString()}` : '';
    return apiRequest(`/api/queue/statistics${query}`);
  },

  getQueueHistory: (limit = 50, offset = 0) => 
    apiRequest(`/api/queue/history?limit=${limit}&offset=${offset}`),
};
