import { apiRequest } from './api';

export const authService = {
  login: (username, password) =>
    apiRequest('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    }),

  me: () => apiRequest('/api/auth/me'),

  listUsers: () => apiRequest('/api/auth/users'),
};
