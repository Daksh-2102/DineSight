import React, { createContext, useContext, useState, useEffect, useCallback } from 'react';
import { eventService } from '../services/eventService';
import { analyticsService } from '../services/analyticsService';
import { authService } from '../services/authService';
import { videoService } from '../services/videoService';
import { getAuthToken, setAuthToken, clearAuthToken } from '../services/api';

const SystemContext = createContext(null);

export function SystemProvider({ children }) {
  const [backendHealth, setBackendHealth] = useState({ status: 'checking', database: 'unknown' });
  const [pipelineOverview, setPipelineOverview] = useState(null);
  const [videoStatus, setVideoStatus] = useState(null);
  const [videoSources, setVideoSources] = useState([]);
  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [roiLayout, setRoiLayout] = useState(null);
  const [refreshInterval, setRefreshInterval] = useState(3000); // ms
  const [lastSync, setLastSync] = useState(null);

  // Theme state ('dark' | 'light'), persisted in localStorage
  const [theme, setTheme] = useState(() => {
    try {
      const saved = localStorage.getItem('dinesight_theme');
      return saved === 'light' || saved === 'dark' ? saved : 'dark';
    } catch {
      return 'dark';
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem('dinesight_theme', theme);
    } catch {}
    document.documentElement.classList.remove('light', 'dark');
    document.documentElement.classList.add(theme);
  }, [theme]);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  }, []);

  // Role-based authentication state ('owner' | 'manager')
  const [user, setUser] = useState(null);
  const [authChecking, setAuthChecking] = useState(Boolean(getAuthToken()));

  // Verify stored JWT on mount
  useEffect(() => {
    const token = getAuthToken();
    if (!token) {
      setAuthChecking(false);
      return;
    }
    let mounted = true;
    authService
      .me()
      .then((userData) => {
        if (mounted) setUser(userData);
      })
      .catch(() => {
        clearAuthToken();
        if (mounted) setUser(null);
      })
      .finally(() => {
        if (mounted) setAuthChecking(false);
      });
    return () => {
      mounted = false;
    };
  }, []);

  const login = useCallback(async (username, password) => {
    const resp = await authService.login(username, password);
    setAuthToken(resp.access_token);
    setUser(resp.user);
    return resp.user;
  }, []);

  const logout = useCallback(() => {
    clearAuthToken();
    setUser(null);
  }, []);

  const syncSystemState = useCallback(async (requestedSid = activeSessionId) => {
    try {
      const [health, vStatus, sessData, sourcesData] = await Promise.all([
        eventService.getHealth(),
        videoService.getStatus().catch(() => null),
        videoService.listSessions().catch(() => ({ sessions: [] })),
        videoService.getSources().catch(() => ({ sources: [] })),
      ]);

      setBackendHealth(health);
      if (vStatus) setVideoStatus(vStatus);
      setSessions(sessData?.sessions || []);
      setVideoSources(sourcesData?.sources || []);

      const effectiveSid =
        requestedSid ||
        (vStatus?.is_live ? vStatus.active_session_id : null) ||
        sessData?.active_session_id ||
        sessData?.sessions?.[0]?.session_id ||
        null;

      const [overview, rois] = await Promise.all([
        analyticsService.getOverview(effectiveSid),
        videoService.getRois(effectiveSid).catch(() => null),
      ]);

      setPipelineOverview(overview);
      if (rois) setRoiLayout(rois);
      if (!requestedSid && overview?.session_id) {
        setActiveSessionId(overview.session_id);
      }
      setLastSync(new Date());
    } catch (err) {
      setBackendHealth({ status: 'unreachable', error: err.message });
      setPipelineOverview((prev) => (prev ? { ...prev, pipeline_status: 'OFFLINE' } : null));
    }
  }, [activeSessionId]);

  useEffect(() => {
    syncSystemState(activeSessionId);
    const interval = setInterval(() => syncSystemState(activeSessionId), 4000);
    return () => clearInterval(interval);
  }, [activeSessionId, syncSystemState]);

  const isConnected = backendHealth.status === 'healthy';
  const isPipelineActive = Boolean(
    videoStatus?.is_live || pipelineOverview?.pipeline_status === 'RUNNING'
  );
  const isAuthenticated = Boolean(user);
  const isOwner = user?.role === 'owner';

  return (
    <SystemContext.Provider
      value={{
        backendHealth,
        pipelineOverview,
        videoStatus,
        videoSources,
        sessions,
        activeSessionId,
        setActiveSessionId,
        roiLayout,
        refreshSystemState: () => syncSystemState(activeSessionId),
        refreshInterval,
        setRefreshInterval,
        lastSync,
        isConnected,
        isPipelineActive,
        user,
        authChecking,
        isAuthenticated,
        isOwner,
        theme,
        setTheme,
        toggleTheme,
        login,
        logout,
      }}
    >
      {children}
    </SystemContext.Provider>
  );
}

export function useSystem() {
  const ctx = useContext(SystemContext);
  if (!ctx) throw new Error('useSystem must be used within a SystemProvider');
  return ctx;
}
