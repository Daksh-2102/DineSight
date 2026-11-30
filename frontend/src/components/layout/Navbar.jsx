import React from 'react';
import { useSystem } from '../../context/SystemContext';
import { Server, Video, RefreshCw, ShieldCheck } from 'lucide-react';

export function Navbar({ onRefresh }) {
  const { isConnected, isPipelineActive, lastSync, backendHealth } = useSystem();

  return (
    <header className="h-16 bg-slate-950/80 backdrop-blur border-b border-slate-800/80 px-6 flex items-center justify-between shrink-0">
      {/* Left: Section context */}
      <div className="flex items-center gap-3">
        <span className="text-xs font-medium text-slate-400 flex items-center gap-1.5">
          <ShieldCheck className="h-3.5 w-3.5 text-blue-400" />
          <span>Operational Operations Console</span>
        </span>
      </div>

      {/* Right: Live Telemetry Badges */}
      <div className="flex items-center gap-4">
        {/* Backend DB Status */}
        <div className="flex items-center gap-2 rounded-lg bg-slate-900 border border-slate-800 px-3 py-1.5 text-xs">
          <Server className={`h-3.5 w-3.5 ${isConnected ? 'text-emerald-400' : 'text-rose-400'}`} />
          <span className="text-slate-400">Backend:</span>
          <span className={`font-semibold ${isConnected ? 'text-emerald-400' : 'text-rose-400'}`}>
            {isConnected ? 'ONLINE' : 'DISCONNECTED'}
          </span>
        </div>

        {/* CV Pipeline Status */}
        <div className="flex items-center gap-2 rounded-lg bg-slate-900 border border-slate-800 px-3 py-1.5 text-xs">
          <Video className={`h-3.5 w-3.5 ${isPipelineActive ? 'text-emerald-400' : 'text-amber-400'}`} />
          <span className="text-slate-400">Vision Pipeline:</span>
          <span className={`font-semibold flex items-center gap-1.5 ${isPipelineActive ? 'text-emerald-400' : 'text-amber-400'}`}>
            <span className={`w-1.5 h-1.5 rounded-full ${isPipelineActive ? 'bg-emerald-400 animate-ping' : 'bg-amber-400'}`} />
            {isPipelineActive ? 'RUNNING' : 'OFFLINE'}
          </span>
        </div>

        {/* Sync Info */}
        {lastSync && (
          <span className="text-[11px] text-slate-500 font-mono hidden md:inline">
            Sync: {lastSync.toLocaleTimeString()}
          </span>
        )}

        {/* Manual Refresh */}
        {onRefresh && (
          <button
            onClick={onRefresh}
            title="Refresh active view"
            className="p-2 rounded-lg bg-slate-900 border border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-700 transition-colors"
          >
            <RefreshCw className="h-4 w-4" />
          </button>
        )}
      </div>
    </header>
  );
}
