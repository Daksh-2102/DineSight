import React, { useState } from 'react';
import { useSystem } from '../context/SystemContext';
import { 
  Settings as SettingsIcon, 
  Server, 
  Database, 
  Cpu, 
  ShieldCheck, 
  Sliders,
  CheckCircle2,
  ExternalLink
} from 'lucide-react';

export function Settings() {
  const { backendHealth, refreshInterval, setRefreshInterval, isConnected } = useSystem();
  const [apiUrl, setApiUrl] = useState(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000');

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">System Settings & Diagnostics</h1>
        <p className="text-xs text-slate-400 mt-1">
          Backend connection parameters, polling telemetry rates, and architectural diagnostics
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Backend Connection Diagnostics */}
        <div className="rounded-2xl bg-slate-950 border border-slate-800 p-5 space-y-4">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <Server className="h-4 w-4 text-blue-400" />
            FastAPI Backend Diagnostics
          </h3>

          <div className="space-y-3 text-xs">
            <div className="flex items-center justify-between pb-2 border-b border-slate-800/80">
              <span className="text-slate-400">Connection State</span>
              <span className={`font-semibold flex items-center gap-1.5 ${
                isConnected ? 'text-emerald-400' : 'text-rose-400'
              }`}>
                <CheckCircle2 className="h-3.5 w-3.5" />
                {isConnected ? 'Connected (200 OK)' : 'Unreachable'}
              </span>
            </div>

            <div className="flex items-center justify-between pb-2 border-b border-slate-800/80">
              <span className="text-slate-400">Database Engine</span>
              <span className="font-mono text-slate-200">SQLite (data/dinesight.db)</span>
            </div>

            <div className="flex items-center justify-between pb-2 border-b border-slate-800/80">
              <span className="text-slate-400">Backend App Name</span>
              <span className="font-mono text-slate-200">{backendHealth.app_name || 'DineSight AI Backend'}</span>
            </div>

            <div className="flex items-center justify-between pb-2 border-b border-slate-800/80">
              <span className="text-slate-400">Backend Version</span>
              <span className="font-mono text-slate-200">{backendHealth.version || '1.0.0'}</span>
            </div>

            <div className="pt-2">
              <a
                href={`${apiUrl}/docs`}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 text-xs text-blue-400 hover:text-blue-300 font-medium"
              >
                <span>Open FastAPI Swagger UI (/docs)</span>
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>
          </div>
        </div>

        {/* Polling Interval Controls */}
        <div className="rounded-2xl bg-slate-950 border border-slate-800 p-5 space-y-4">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <Sliders className="h-4 w-4 text-purple-400" />
            Live Polling Frequency
          </h3>
          <p className="text-[11px] text-slate-400">
            Adjust how frequently the frontend polls the FastAPI REST backend for live table and queue states.
          </p>

          <div className="space-y-2 pt-2">
            {[2000, 3000, 5000, 10000].map((ms) => (
              <button
                key={ms}
                onClick={() => setRefreshInterval(ms)}
                className={`w-full p-2.5 rounded-xl border text-xs font-medium text-left flex items-center justify-between transition-colors ${
                  refreshInterval === ms
                    ? 'bg-blue-600/15 border-blue-500/50 text-white'
                    : 'bg-slate-900 border-slate-800/80 text-slate-400 hover:bg-slate-850 hover:text-slate-200'
                }`}
              >
                <span>{ms / 1000} seconds interval</span>
                <span className="font-mono text-[11px] text-slate-500">{ms}ms</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Architectural Guarantee Card */}
      <div className="rounded-2xl bg-slate-950 border border-slate-800 p-5">
        <h3 className="text-sm font-semibold text-white flex items-center gap-2 mb-2">
          <ShieldCheck className="h-4 w-4 text-emerald-400" />
          DineSight AI Architectural Guarantees
        </h3>
        <p className="text-xs text-slate-400 leading-relaxed mb-4">
          Phase 5 frontend strictly adheres to Privacy-by-Design and decoupled architectural principles:
        </p>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs text-slate-300">
          <div className="rounded-xl bg-slate-900 p-3 border border-slate-800">
            <h4 className="font-bold text-white mb-1">Decoupled Architecture</h4>
            <p className="text-[11px] text-slate-400">
              The React frontend communicates exclusively through FastAPI REST contracts, never touching OpenCV directly.
            </p>
          </div>

          <div className="rounded-xl bg-slate-900 p-3 border border-slate-800">
            <h4 className="font-bold text-white mb-1">Zero Tracking Persistence</h4>
            <p className="text-[11px] text-slate-400">
              ByteTrack IDs are ephemeral in-memory only. No customer IDs, faces, or biometric data are ever persisted.
            </p>
          </div>

          <div className="rounded-xl bg-slate-900 p-3 border border-slate-800">
            <h4 className="font-bold text-white mb-1">Edge State Transitions</h4>
            <p className="text-[11px] text-slate-400">
              The backend adapter writes to SQLite only on state transitions and 30s snapshots, preventing disk write saturation.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
