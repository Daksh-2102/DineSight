import React, { createContext, useContext, useState, useEffect } from 'react';
import { eventService } from '../services/eventService';
import { analyticsService } from '../services/analyticsService';

const SystemContext = createContext(null);

export function SystemProvider({ children }) {
  const [backendHealth, setBackendHealth] = useState({ status: 'checking', database: 'unknown' });
  const [pipelineOverview, setPipelineOverview] = useState(null);
  const [refreshInterval, setRefreshInterval] = useState(3000); // ms
  const [lastSync, setLastSync] = useState(null);

  useEffect(() => {
    let mounted = true;

    async function checkHealthAndStatus() {
      try {
        const health = await eventService.getHealth();
        if (mounted) setBackendHealth(health);

        const overview = await analyticsService.getOverview();
        if (mounted) {
          setPipelineOverview(overview);
          setLastSync(new Date());
        }
      } catch (err) {
        if (mounted) {
          setBackendHealth({ status: 'unreachable', error: err.message });
          setPipelineOverview(prev => prev ? { ...prev, pipeline_status: 'OFFLINE' } : null);
        }
      }
    }

    checkHealthAndStatus();
    const interval = setInterval(checkHealthAndStatus, 6000);

    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  const isConnected = backendHealth.status === 'healthy';
  const isPipelineActive = pipelineOverview?.pipeline_status === 'RUNNING';

  return (
    <SystemContext.Provider value={{
      backendHealth,
      pipelineOverview,
      refreshInterval,
      setRefreshInterval,
      lastSync,
      isConnected,
      isPipelineActive,
    }}>
      {children}
    </SystemContext.Provider>
  );
}

export function useSystem() {
  const ctx = useContext(SystemContext);
  if (!ctx) throw new Error('useSystem must be used within a SystemProvider');
  return ctx;
}
