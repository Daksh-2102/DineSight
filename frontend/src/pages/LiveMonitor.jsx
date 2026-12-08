import React, { useState, useEffect, useCallback } from 'react';
import { usePolling } from '../hooks/usePolling';
import { useSystem } from '../context/SystemContext';
import { videoService } from '../services/videoService';
import { analyticsService } from '../services/analyticsService';
import { queueService } from '../services/queueService';
import {
  Camera,
  Cpu,
  Layers,
  Play,
  Pause,
  RotateCcw,
  Square,
  Film,
  Sliders,
} from 'lucide-react';

function formatTimeSec(sec) {
  const total = Math.max(0, Math.floor(Number(sec || 0)));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

export function LiveMonitor() {
  const {
    activeSessionId,
    setActiveSessionId,
    videoSources,
    refreshSystemState,
  } = useSystem();

  const fetchOverview = useCallback(() => analyticsService.getOverview(activeSessionId), [activeSessionId]);
  const fetchQueue = useCallback(() => queueService.getCurrentQueue(activeSessionId), [activeSessionId]);

  const { data: overview, refetch: refetchOverview } = usePolling(fetchOverview, 2000);
  const { data: queueData } = usePolling(fetchQueue, 2000);
  const { data: videoStatus, refetch: refetchVideoStatus } = usePolling(videoService.getStatus, 1500);

  const [selectedSourceId, setSelectedSourceId] = useState('cctv_1796713816471');
  const [selectedPreset, setSelectedPreset] = useState('balanced');
  const [streamError, setStreamError] = useState(false);
  const [actionError, setActionError] = useState(null);
  const [actionLoading, setActionLoading] = useState(false);

  useEffect(() => {
    if (videoStatus?.source_id) {
      setSelectedSourceId(videoStatus.source_id);
    } else if (videoSources?.length > 0 && !videoSources.some((s) => s.source_id === selectedSourceId)) {
      setSelectedSourceId(videoSources[0].source_id);
    }
  }, [videoStatus?.source_id, videoSources]);

  const isLive = Boolean(videoStatus?.is_live);
  const isPaused = Boolean(videoStatus?.is_paused);
  const pipelineFps = Number(videoStatus?.pipeline_fps ?? 0.0);
  const deviceName = videoStatus?.device_name || 'CPU';
  const useHalf = Boolean(videoStatus?.use_half);
  const droppedFrames = videoStatus?.dropped_frames ?? 0;
  const reconnectCount = videoStatus?.reconnect_count ?? 0;
  const progressPct = Number(videoStatus?.progress_pct ?? 0.0);
  const videoTimestampSec = Number(videoStatus?.video_timestamp_sec ?? 0.0);
  const videoDurationSec = Number(videoStatus?.video_duration_sec ?? 0.0);
  const currentFrame = videoStatus?.current_frame ?? 0;
  const totalFrames = videoStatus?.total_frames ?? 0;
  const meanInfMs = Number(videoStatus?.mean_inference_ms ?? 0.0);
  const customerCount = videoStatus?.customer_count ?? overview?.estimated_customers ?? 0;

  const qSupported = overview?.queue_supported ?? videoStatus?.queue_supported ?? true;
  const eSupported = overview?.entrance_supported ?? videoStatus?.entrance_supported ?? true;

  async function runVideoControl(fn) {
    setActionLoading(true);
    setActionError(null);
    try {
      const res = await fn();
      if (res?.session_id) {
        setActiveSessionId(res.session_id);
      }
      setStreamError(false);
      setTimeout(() => {
        refetchOverview();
        refetchVideoStatus();
        refreshSystemState();
      }, 600);
    } catch (err) {
      setActionError(err.message || 'Failed to control vision pipeline.');
    } finally {
      setActionLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      {/* Header & Pipeline Testing Controls */}
      <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Live Computer Vision Monitor</h1>
          <p className="text-xs text-slate-400 mt-1">
            Real-time YOLOv8n + ByteTrack inference, calibrated spatial ROIs, and authenticated video testing controls
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {/* Source Selector */}
          <div className="flex items-center gap-2 bg-slate-900 border border-slate-800 rounded-xl px-3 py-1.5 text-xs">
            <Film className="h-3.5 w-3.5 text-blue-400" />
            <select
              value={selectedSourceId}
              onChange={(e) => setSelectedSourceId(e.target.value)}
              disabled={actionLoading}
              className="bg-transparent text-slate-200 text-xs focus:outline-none cursor-pointer"
            >
              {(videoSources.length > 0
                ? videoSources
                : [{ source_id: 'cctv_1796713816471', label: '1796713816471.mp4 (6 Tables)' }]
              ).map((src) => (
                <option key={src.source_id} value={src.source_id} className="bg-slate-950 text-slate-200">
                  {src.label}
                </option>
              ))}
            </select>
          </div>

          {/* Preset Selector */}
          <div className="flex items-center gap-1.5 bg-slate-900 border border-slate-800 rounded-xl px-2.5 py-1.5 text-xs">
            <Sliders className="h-3.5 w-3.5 text-purple-400" />
            <select
              value={selectedPreset}
              onChange={(e) => setSelectedPreset(e.target.value)}
              disabled={actionLoading}
              className="bg-transparent text-slate-200 text-xs focus:outline-none cursor-pointer"
            >
              <option value="accurate" className="bg-slate-950">Accurate (640, 1x)</option>
              <option value="balanced" className="bg-slate-950">Balanced (480, 1/2)</option>
              <option value="fast" className="bg-slate-950">Fast CPU (320, 1/3)</option>
            </select>
          </div>

          {/* Start / Pause / Resume / Restart / Stop */}
          {!isLive ? (
            <button
              onClick={() =>
                runVideoControl(() =>
                  videoService.start({
                    source_id: selectedSourceId,
                    preset: selectedPreset,
                    loop: false,
                  })
                )
              }
              disabled={actionLoading}
              className="px-3.5 py-1.5 rounded-xl bg-emerald-500/15 border border-emerald-500/35 text-emerald-300 hover:bg-emerald-500/25 text-xs font-semibold flex items-center gap-1.5 transition-colors"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              Start Video
            </button>
          ) : (
            <>
              {isPaused ? (
                <button
                  onClick={() => runVideoControl(videoService.resume)}
                  disabled={actionLoading}
                  className="px-3 py-1.5 rounded-xl bg-emerald-500/15 border border-emerald-500/35 text-emerald-300 hover:bg-emerald-500/25 text-xs font-semibold flex items-center gap-1.5 transition-colors"
                >
                  <Play className="h-3.5 w-3.5 fill-current" />
                  Resume
                </button>
              ) : (
                <button
                  onClick={() => runVideoControl(videoService.pause)}
                  disabled={actionLoading}
                  className="px-3 py-1.5 rounded-xl bg-amber-500/15 border border-amber-500/35 text-amber-300 hover:bg-amber-500/25 text-xs font-semibold flex items-center gap-1.5 transition-colors"
                >
                  <Pause className="h-3.5 w-3.5" />
                  Pause
                </button>
              )}

              <button
                onClick={() => runVideoControl(videoService.restart)}
                disabled={actionLoading}
                className="px-3 py-1.5 rounded-xl bg-blue-500/15 border border-blue-500/35 text-blue-300 hover:bg-blue-500/25 text-xs font-semibold flex items-center gap-1.5 transition-colors"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Restart
              </button>

              <button
                onClick={() => runVideoControl(videoService.stop)}
                disabled={actionLoading}
                className="px-3 py-1.5 rounded-xl bg-rose-500/15 border border-rose-500/35 text-rose-300 hover:bg-rose-500/25 text-xs font-semibold flex items-center gap-1.5 transition-colors"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                Stop
              </button>
            </>
          )}

          <span
            className={`px-3 py-1.5 rounded-full text-xs font-semibold flex items-center gap-2 ${
              isPaused
                ? 'bg-amber-500/15 border border-amber-500/30 text-amber-300'
                : isLive
                  ? 'bg-emerald-500/15 border border-emerald-500/30 text-emerald-400'
                  : 'bg-slate-800 border border-slate-700 text-slate-300'
            }`}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                isPaused ? 'bg-amber-400' : isLive ? 'bg-emerald-400 animate-ping' : 'bg-slate-400'
              }`}
            />
            {isPaused ? 'PAUSED' : isLive ? 'RUNNING' : 'OFFLINE'}
          </span>
        </div>
      </div>

      {actionError && (
        <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 px-4 py-2.5 text-xs text-rose-300">
          {actionError}
        </div>
      )}

      {/* Primary Video Feed + Sidebar */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 ds-card overflow-hidden flex flex-col">
          {/* Video Header bar */}
          <div className="px-5 py-3 border-b border-slate-800 bg-slate-900/60 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <Camera className="h-4 w-4 text-blue-400" />
              <span className="text-xs font-semibold text-white">
                {videoStatus?.video_source || selectedSourceId}
              </span>
              {videoStatus?.active_session_id && (
                <span className="px-2 py-0.5 rounded-md bg-blue-500/10 border border-blue-500/20 text-[10px] font-mono text-blue-300">
                  {videoStatus.active_session_id}
                </span>
              )}
            </div>
            <div className="flex items-center gap-3">
              <span className="text-[11px] font-mono text-emerald-400">
                {isLive ? 'MJPEG Live Annotated Stream' : 'Pipeline Idle'}
              </span>
              <span className="text-[11px] font-mono text-slate-400">
                {pipelineFps.toFixed(1)} FPS
              </span>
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
                  <span className={`w-2 h-2 rounded-full ${isPaused ? 'bg-amber-400' : 'bg-emerald-400 animate-ping'}`} />
                  {isPaused ? 'PAUSED' : 'LIVE STREAM'} • YOLOv8n + BYTETRACK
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
                  Select a validated CCTV source above and click{' '}
                  <span className="text-emerald-400 font-semibold">"Start Video"</span> to stream annotated detections and compute session telemetry.
                </p>
                <button
                  onClick={() =>
                    runVideoControl(() =>
                      videoService.start({
                        source_id: selectedSourceId,
                        preset: selectedPreset,
                        loop: false,
                      })
                    )
                  }
                  disabled={actionLoading}
                  className="px-4 py-2 rounded-xl bg-blue-600 text-white hover:bg-blue-500 text-xs font-semibold flex items-center gap-2 transition-all shadow-lg shadow-blue-600/20"
                >
                  <Play className="h-4 w-4 fill-current" />
                  Start Selected Video
                </button>
              </div>
            )}
          </div>

          {/* Playback Progress Bar */}
          <div className="px-5 py-3 border-t border-slate-800 bg-slate-950/60 space-y-1.5">
            <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
              <span>
                Progress: {formatTimeSec(videoTimestampSec)} / {formatTimeSec(videoDurationSec)}
              </span>
              <span>
                Frame {currentFrame} / {totalFrames} ({progressPct.toFixed(1)}%)
              </span>
            </div>
            <div className="w-full h-1.5 rounded-full bg-slate-800 overflow-hidden">
              <div
                className="h-full bg-blue-500 transition-all duration-300"
                style={{ width: `${Math.min(100, Math.max(0, progressPct))}%` }}
              />
            </div>
          </div>
        </div>

        {/* Live Vision Diagnostics Sidebar */}
        <div className="space-y-4">
          <div className="ds-card p-5 space-y-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-2">
              <Cpu className="h-4 w-4 text-blue-400" />
              Runtime & Telemetry
            </h3>

            <div className="space-y-3">
              <div className="flex items-center justify-between text-xs pb-2 border-b border-slate-800/80">
                <span className="text-slate-400">Compute Device</span>
                <span className="font-mono font-bold text-blue-300 text-right">
                  {deviceName}{useHalf ? ' (FP16)' : ''}
                </span>
              </div>

              <div className="flex items-center justify-between text-xs pb-2 border-b border-slate-800/80">
                <span className="text-slate-400">Pipeline FPS / Latency</span>
                <span className="font-mono font-bold text-white">
                  {pipelineFps.toFixed(1)} FPS • {meanInfMs.toFixed(1)}ms
                </span>
              </div>

              <div className="flex items-center justify-between text-xs pb-2 border-b border-slate-800/80">
                <span className="text-slate-400">Tracked Persons (Current Frame)</span>
                <span className="font-mono font-bold text-cyan-300">{customerCount}</span>
              </div>

              <div className="flex items-center justify-between text-xs pb-2 border-b border-slate-800/80">
                <span className="text-slate-400">Seated Tables (Current)</span>
                <span className="font-mono font-bold text-emerald-400">
                  {overview?.occupied_tables ?? 0} / {overview?.total_tables ?? 0}
                </span>
              </div>

              <div className="flex items-center justify-between text-xs pb-2 border-b border-slate-800/80">
                <span className="text-slate-400">Queue Count</span>
                {qSupported ? (
                  <span className="font-mono font-bold text-amber-400">
                    {queueData?.current_queue_length ?? 0} waiting
                  </span>
                ) : (
                  <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-400 font-mono text-[11px]">
                    Unavailable
                  </span>
                )}
              </div>

              <div className="flex items-center justify-between text-xs pb-2 border-b border-slate-800/80">
                <span className="text-slate-400">Entrance Footfall</span>
                {eSupported ? (
                  <span className="font-mono font-bold text-blue-400">
                    {overview?.net_in_building ?? 0} Net
                  </span>
                ) : (
                  <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-400 font-mono text-[11px]">
                    Unavailable
                  </span>
                )}
              </div>

              <div className="flex items-center justify-between text-xs pb-2 border-b border-slate-800/80">
                <span className="text-slate-400">Drops / Reconnects</span>
                <span className="font-mono text-slate-300">
                  {droppedFrames} / {reconnectCount}
                </span>
              </div>
            </div>

            <div className="pt-1">
              <div className="rounded-xl bg-blue-500/10 border border-blue-500/20 p-3 text-xs text-blue-300">
                <p className="font-semibold flex items-center gap-1.5">
                  <Layers className="h-3.5 w-3.5" />
                  Privacy-by-Design & Session Isolation
                </p>
                <p className="text-[11px] text-blue-300/80 mt-1">
                  Tracker IDs are temporary and never stored as biometric profiles. Video tests log strictly under isolated session IDs.
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
