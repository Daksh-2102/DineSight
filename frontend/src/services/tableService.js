import { apiRequest } from './api';

export const tableService = {
  getTables: (activeOnly = true) => 
    apiRequest(`/api/tables?active_only=${activeOnly}`),

  getTableStates: () => 
    apiRequest('/api/tables/states'),

  getTableById: (tableId) => 
    apiRequest(`/api/tables/${tableId}`),

  getTableHistory: (tableId, limit = 50, offset = 0) => 
    apiRequest(`/api/tables/${tableId}/history?limit=${limit}&offset=${offset}`),
};
