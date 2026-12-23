import { apiRequest, getAuthToken } from './api';

const BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

const postJson = (path, body) =>
  apiRequest(path, {
    method: 'POST',
    body: JSON.stringify(body),
  });

const putJson = (path, body) =>
  apiRequest(path, {
    method: 'PUT',
    body: JSON.stringify(body),
  });

export const supervisorService = {
  // Module 1: Temporal Events, Clips, Pose Body Language & VLM
  getSupervisorVideos: () => apiRequest('/api/supervisor/videos'),
  getManagerInsights: () => apiRequest('/api/supervisor/manager-insights'),

  analyzeBehaviorAndVlm: (videoId, cameraId = 'cam_main', useLocalVlm = true, maxSampledFrames = 18) =>
    postJson('/api/supervisor/behavior-analyze', {
      video_id: videoId,
      camera_id: cameraId,
      max_sampled_frames: maxSampledFrames,
      use_local_vlm: useLocalVlm,
    }),

  analyzeVideo: (videoId, cameraId = 'cam_main', maxFrames = 120) =>
    postJson('/api/supervisor/analyze-video', {
      video_id: videoId,
      camera_id: cameraId,
      max_frames: maxFrames,
      frame_stride: 2,
      record_clips: true,
    }),

  getEvents: (params = {}) => {
    const qs = new URLSearchParams();
    if (params.camera_id) qs.set('camera_id', params.camera_id);
    if (params.event_type) qs.set('event_type', params.event_type);
    if (params.severity) qs.set('severity', params.severity);
    if (params.search) qs.set('search', params.search);
    if (params.limit) qs.set('limit', String(params.limit));
    if (params.offset !== undefined && params.offset !== null) qs.set('offset', String(params.offset));
    const qStr = qs.toString();
    return apiRequest(`/api/supervisor/events${qStr ? `?${qStr}` : ''}`);
  },

  triggerEventVlm: (eventId) =>
    postJson(`/api/supervisor/events/${encodeURIComponent(eventId)}/vlm-describe`, {}),

  batchDescribeVlm: (maxEvents = 3) =>
    postJson(`/api/supervisor/events/batch-vlm-describe?max_events=${encodeURIComponent(maxEvents)}`, {}),

  getZones: (roisPath = 'config/rois_1796713816471.json') =>
    apiRequest(`/api/supervisor/zones?rois_path=${encodeURIComponent(roisPath)}`),

  getClipMetadata: (clipId) =>
    apiRequest(`/api/supervisor/clips/${encodeURIComponent(clipId)}`),

  fetchAuthenticatedClipBlobUrl: async (clipId) => {
    const token = getAuthToken();
    const res = await fetch(`${BASE_URL}/api/supervisor/clips/${encodeURIComponent(clipId)}/stream`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!res.ok) {
      throw new Error(`Failed to load clip (${res.status})`);
    }
    const buf = await res.arrayBuffer();
    const mp4Blob = new Blob([buf], { type: 'video/mp4' });
    return URL.createObjectURL(mp4Blob);
  },

  // Module 2: Waiter Analytics & WSQI / RSQI
  getWaiterAnalytics: (sessionId = null) =>
    apiRequest(
      sessionId
        ? `/api/supervisor/waiters?session_id=${encodeURIComponent(sessionId)}`
        : '/api/supervisor/waiters'
    ),

  correctTrackRole: (payload) => postJson('/api/supervisor/waiters/correct-role', payload),

  getServiceIndices: (sessionId = null) =>
    apiRequest(
      sessionId
        ? `/api/supervisor/indices?session_id=${encodeURIComponent(sessionId)}`
        : '/api/supervisor/indices'
    ),

  updateIndexWeights: (payload) => putJson('/api/supervisor/wsqi/weights', payload),

  // Module 3: Intelligent Video Search
  searchVideos: (payload) => postJson('/api/supervisor/search', payload),
  submitSearchFeedback: (payload) => postJson('/api/supervisor/search/feedback', payload),

  // Module 4: Incidents & Notifications
  getIncidents: (params = {}) => {
    const qs = new URLSearchParams();
    if (params.status) qs.set('status', params.status);
    if (params.severity) qs.set('severity', params.severity);
    if (params.workflow_state) qs.set('workflow_state', params.workflow_state);
    const qStr = qs.toString();
    return apiRequest(`/api/supervisor/incidents${qStr ? `?${qStr}` : ''}`);
  },
  getIncidentStats: () => apiRequest('/api/supervisor/incidents/stats'),
  actOnIncident: (incidentId, payload) =>
    postJson(`/api/supervisor/incidents/${encodeURIComponent(incidentId)}/action`, payload),

  // Module 5 & 6: CRM, Governance, Retention & Audited Reports
  getCrmInsights: (windowMinutes = 30) =>
    apiRequest(`/api/supervisor/crm/insights?window_minutes=${windowMinutes}`),
  importCrmCsv: (csvText, sourceName = 'dashboard_csv') =>
    postJson('/api/supervisor/crm/import-csv', { csv_text: csvText, source_name: sourceName }),
  loadSampleCrm: () => postJson('/api/supervisor/crm/load-sample', {}),
  getAuditLogs: (limit = 100) =>
    apiRequest(`/api/supervisor/admin/audit-logs?limit=${limit}`),
  getModels: () => apiRequest('/api/supervisor/admin/models'),
  updateModelStatus: (modelName, status, notes = null) =>
    putJson(`/api/supervisor/admin/models/${encodeURIComponent(modelName)}`, { status, notes }),
  getRetention: () => apiRequest('/api/supervisor/admin/retention'),
  updateRetention: (payload) => putJson('/api/supervisor/admin/retention', payload),
  runRetentionPurge: () => postJson('/api/supervisor/admin/retention/purge', {}),

  downloadSupervisorReport: async (format = 'csv') => {
    const token = getAuthToken();
    const res = await fetch(`${BASE_URL}/api/supervisor/reports/export?format=${format}`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!res.ok) throw new Error(`Export failed (${res.status})`);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `dinesight_supervisor_report.${format}`;
    a.click();
    URL.revokeObjectURL(url);
  },

  // Module 6: IoT Table Voice Box
  getVoiceDevices: (sessionId = null) =>
    apiRequest(
      sessionId
        ? `/api/voice-box/devices?session_id=${encodeURIComponent(sessionId)}`
        : '/api/voice-box/devices'
    ),
  submitVoiceCommand: (payload) => postJson('/api/voice-box/command', payload),
  getVoiceRequests: (status = null) =>
    apiRequest(
      status
        ? `/api/voice-box/requests?status=${encodeURIComponent(status)}`
        : '/api/voice-box/requests'
    ),
  updateVoiceRequestStatus: (requestId, status) =>
    postJson(`/api/voice-box/requests/${encodeURIComponent(requestId)}/status`, { status }),
};
