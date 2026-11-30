import { apiRequest } from './api';

export const analyticsService = {
  getOverview: () => 
    apiRequest('/api/analytics/overview'),

  getOccupancyHistory: (limit = 100, offset = 0, startTime = null, endTime = null) => {
    const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (startTime) params.append('start_time', startTime);
    if (endTime) params.append('end_time', endTime);
    return apiRequest(`/api/analytics/occupancy?${params.toString()}`);
  },

  getTableUtilization: () => 
    apiRequest('/api/analytics/table-utilization'),
};
