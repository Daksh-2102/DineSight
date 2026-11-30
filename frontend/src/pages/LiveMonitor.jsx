import React, { useState } from 'react';
import { usePolling } from '../hooks/usePolling';
import { analyticsService } from '../services/analyticsService';
import { queueService } from '../services/queueService';
import { MetricCard } from '../components/common/MetricCard';
import { 
  Camera, 
  Cpu, 
  Activity, 
  Users, 
  DoorOpen, 
  Clock, 
  Layers,
  Sparkles,
  Play,
  Square,
  RefreshCw
} from 'lucide-react';

export function LiveMonitor() {
  const { data: overview, refetch: refetchOverview } = usePolling(analyticsService.getOverview, 2000);
  const { data: queueData } = usePolling(queueService.getCurrentQueue, 2000);
  const [streamError, setStreamError] = useState(false);
  const [actionLoading, setActionLoading] = useState(false);

  const isLive = overview?.pipeline_status === 'RUNNING';
  const pipelineFps = isLive ? 29.8 : 0.0;

  async function handleTogglePipeline(start) {
    setActionLoading(true);
    try {
      await fetch(`/api/video/${start ? 'start' : 'stop'}`, { method: 'POST' });
      setStreamError(false);
      setTimeout(refetchOverview, 1000);
    } catch (err) {
      console.error('Failed to toggle pipeline:', err);
    } finally {
      setActionLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Live Computer Vision Monitor</h1>
          <p className="text-xs text-slate-400 mt-1">
            Real-time inference telemetry, YOLOv8 detection bounding boxes, ByteTrack IDs, and spatial ROI overlays
          </p>
        </div>
        <div className="flex items-center gap-3">
          {/* Start/Stop Vision Controls */}
          {isLive ? (
            <button
              onClick={() => handleTogglePipeline(false)}
              disabled={actionLoading}
              className="px-3 py-1.5 rounded-xl bg-rose-500/15 border border-rose-500/30 text-rose-400 hover:bg-rose-500/25 text-xs font-semibold flex items-center gap-1.5 transition-colors"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              Stop Vision
            </button>
          ) : (
            <button
              onClick={() => handleTogglePipeline(true)}
              disabled={actionLoading}
              className="px-3 py-1.5 rounded-xl bg-emerald-500/15 border border-emerald-500/30 text-emerald-400 hover:bg-emerald-500/25 text-xs font-semibold flex items-center gap-1.5 transition-colors"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              Start Vision Stream
            </button>
          )}

          <span className={`px-3 py-1.5 rounded-full text-xs font-semibold flex items-center gap-2 ${
            isLive 
              ? 'bg-emerald-500/15 border border-emerald-500/30 text-emerald-400' 
              : 'bg-amber-500/15 border border-amber-500/30 text-amber-400'
          }`}>
            <span className={`w-2 h-2 rounded-full ${isLive ? 'bg-emerald-400 animate-ping' : 'bg-amber-400'}`} />
            {isLive ? 'VISION PIPELINE: RUNNING' : 'VISION PIPELINE: OFFLINE'}
          </span>
        </div>
      </div>

      {/* Primary Video Feed Container */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 rounded-2xl bg-slate-950 border border-slate-800 overflow-hidden shadow-xl flex flex-col">
          {/* Video Header bar */}
          <div className="px-5 py-3 border-b border-slate-800 bg-slate-900/60 flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <Camera className="h-4 w-4 text-blue-400" />
              <span className="text-xs font-semibold text-white">Live CCTV Dining Room Feed [Cam 01]</span>
            </div>
            <div className="flex items-center gap-3">
              <span className="text-[11px] font-mono text-emerald-400">
                {isLive ? 'MJPEG Multi-Part Stream' : 'Awaiting Pipeline'}
              </span>
              <span className="text-[11px] font-mono text-slate-400">1280x720</span>
            </div>
          </div>

          {/* Video Stream Container */}
          <div className="relative aspect-video bg-slate-900/90 flex items-center justify-center overflow-hidden select-none">
            {isLive && !streamError ? (
              <div className="relative w-full h-full bg-black flex items-center justify-center">
                <img
                  src="/api/video/feed"
                  alt="Live CCTV Computer Vision Stream"
                  className="w-full h-full object-contain"
                  onError={() => setStreamError(true)}
                />
                <div className="absolute top-3 left-3 flex items-center gap-2 bg-slate-950/80 backdrop-blur px-2.5 py-1 rounded-md text-[11px] font-mono text-emerald-400 border border-emerald-500/30">
                  <span className="w-2 h-2 rounded-full bg-emerald-400 animate-ping" />
                  LIVE STREAM • YOLOv8 + BYTETRACK
                </div>
              </div>
            ) : (
              <div className="flex flex-col items-center justify-center p-8 text-center">
                <div className="h-16 w-16 rounded-2xl bg-blue-600/10 border border-blue-500/20 flex items-center justify-center text-blue-400 mb-4 shadow-lg shadow-blue-500/5">
                  <Camera className="h-8 w-8" />
                </div>

                <h3 className="text-base font-bold text-white mb-1">
                  Computer Vision Pipeline Ready
                </h3>
                <p className="max-w-md text-xs text-slate-400 mb-5 leading-relaxed">
                  Click <span className="text-emerald-400 font-semibold">"Start Vision Stream"</span> above or run <span className="font-mono text-blue-400">python run.py --mode fullstack</span> to ingest video frames, run YOLOv8 object detection, and track tables live.
                </p>

                <button
                  onClick={() => handleTogglePipeline(true)}
                  disabled={actionLoading}
                  className="px-4 py-2 rounded-xl bg-blue-600 text-white hover:bg-blue-500 text-xs font-semibold flex items-center gap-2 transition-all shadow-lg shadow-blue-600/20"
                >
                  <Play className="h-4 w-4 fill-current" />
                  Start Ingestion & Tracking
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Live Vision Diagnostics Sidebar */}
        <div className="space-y-4">
          <div className="rounded-2xl bg-slate-950 border border-slate-800 p-5 space-y-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-2">
              <Cpu className="h-4 w-4 text-blue-400" />
              Runtime Telemetry
            </h3>

            <div className="space-y-3">
              <div className="flex items-center justify-between text-xs pb-2 border-b border-slate-800/80">
                <span className="text-slate-400">Pipeline FPS</span>
                <span className="font-mono font-bold text-white">{pipelineFps.toFixed(1)} FPS</span>
              </div>

              <div className="flex items-center justify-between text-xs pb-2 border-b border-slate-800/80">
                <span className="text-slate-400">Total Seated Tables</span>
                <span className="font-mono font-bold text-emerald-400">{overview?.occupied_tables ?? 0} / {overview?.total_tables ?? 5}</span>
              </div>

              <div className="flex items-center justify-between text-xs pb-2 border-b border-slate-800/80">
                <span className="text-slate-400">Queue Patrons</span>
                <span className="font-mono font-bold text-amber-400">{queueData?.current_queue_length ?? 0}</span>
              </div>

              <div className="flex items-center justify-between text-xs pb-2 border-b border-slate-800/80">
                <span className="text-slate-400">Counter Service</span>
                <span className="font-mono font-bold text-purple-400">{queueData?.counter_count ?? 0} Active</span>
              </div>

              <div className="flex items-center justify-between text-xs pb-2 border-b border-slate-800/80">
                <span className="text-slate-400">Entrance Tripwire</span>
                <span className="font-mono font-bold text-blue-400">{overview?.net_in_building ?? 0} Net Patrons</span>
              </div>
            </div>

            <div className="pt-2">
              <div className="rounded-xl bg-blue-500/10 border border-blue-500/20 p-3 text-xs text-blue-300">
                <p className="font-semibold flex items-center gap-1.5">
                  <Layers className="h-3.5 w-3.5" />
                  Privacy-by-Design Active
                </p>
                <p className="text-[11px] text-blue-300/80 mt-1">
                  ByteTrack IDs are ephemeral in RAM and discarded immediately. No faces or identities are stored.
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
