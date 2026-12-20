import { apiRequest, getAuthToken } from './api';

const BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

export const intelligenceService = {
  getVideos: () => apiRequest('/api/intelligence/videos'),

  classifyVideo: (videoId, bypassSceneGate = false, maxAnnotatedFrames = 40) =>
    apiRequest('/api/intelligence/classify', {
      method: 'POST',
      body: JSON.stringify({
        video_id: videoId,
        bypass_scene_gate: bypassSceneGate,
        max_annotated_frames: maxAnnotatedFrames,
      }),
    }),

  getResults: () => apiRequest('/api/intelligence/results'),

  getResultByVideo: (videoId) => apiRequest(`/api/intelligence/results/${encodeURIComponent(videoId)}`),

  startBatch: (bypassSceneGate = false, maxAnnotatedFrames = 40) =>
    apiRequest('/api/intelligence/batch/start', {
      method: 'POST',
      body: JSON.stringify({
        bypass_scene_gate: bypassSceneGate,
        max_annotated_frames: maxAnnotatedFrames,
      }),
    }),

  getBatchStatus: () => apiRequest('/api/intelligence/batch/status'),

  getBatchResults: () => apiRequest('/api/intelligence/batch/results'),

  getAnnotatedStreamUrl: (videoId, cacheBust = '') =>
    `${BASE_URL}/api/intelligence/annotated-stream/${encodeURIComponent(videoId)}${cacheBust ? `?t=${cacheBust}` : ''}`,

  getAnnotatedDownloadUrl: (videoId) =>
    `${BASE_URL}/api/intelligence/annotated-video/${encodeURIComponent(videoId)}`,

  downloadBatchExport: async (format = 'csv') => {
    const token = getAuthToken();
    const res = await fetch(`${BASE_URL}/api/intelligence/batch/export?format=${encodeURIComponent(format)}`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!res.ok) {
      throw new Error(`Batch export failed (HTTP ${res.status})`);
    }
    const blob = await res.blob();
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `dinesight_phase1_batch_summary.${format}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.URL.revokeObjectURL(url);
  },
};
