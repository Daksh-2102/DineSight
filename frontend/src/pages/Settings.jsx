import React, { useState, useEffect } from 'react';
import { useSystem } from '../context/SystemContext';
import { authService } from '../services/authService';
import { supervisorService } from '../services/supervisorService';
import { 
  Server, 
  ShieldCheck, 
  Sliders,
  CheckCircle2,
  ExternalLink,
  Users,
  Lock,
  Sun,
  Moon,
  Palette,
  Database,
  Cpu,
  History
} from 'lucide-react';

export function Settings() {
  const { backendHealth, refreshInterval, setRefreshInterval, isConnected, user, isOwner, theme, setTheme } = useSystem();
  const [apiUrl] = useState(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000');
  const [accounts, setAccounts] = useState([]);
  const [models, setModels] = useState([]);
  const [retention, setRetention] = useState(null);
  const [auditLogs, setAuditLogs] = useState([]);
  const [govMsg, setGovMsg] = useState(null);
  const canManageTech = isOwner || user?.role === 'administrator';

  const loadGovernance = async () => {
    try {
      const [mRes, rRes, aRes] = await Promise.all([
        supervisorService.getModels().catch(() => ({ models: [] })),
        supervisorService.getRetention().catch(() => null),
        supervisorService.getAuditLogs(25).catch(() => ({ logs: [] })),
      ]);
      setModels(mRes?.models || []);
      setRetention(rRes);
      setAuditLogs(aRes?.logs || []);
    } catch {
      // Ignore silent load errors
    }
  };

  useEffect(() => {
    loadGovernance();
    if (!isOwner) return;
    let mounted = true;
    authService.listUsers().then((list) => {
      if (mounted) setAccounts(list || []);
    }).catch(() => {});
    return () => { mounted = false; };
  }, [isOwner]);

  const handlePurgeNow = async () => {
    setGovMsg(null);
    try {
      const res = await supervisorService.runRetentionPurge();
      setGovMsg(`Retention purge complete: ${res.purged_clips} clips, ${res.purged_events} expired events.`);
      await loadGovernance();
    } catch (err) {
      setGovMsg(`Purge failed: ${err.message}`);
    }
  };

  const handleToggleVlm = async () => {
    if (!retention) return;
    try {
      await supervisorService.updateRetention({ vlm_enabled: !retention.vlm_enabled });
      setGovMsg(`Exploratory VLM hook ${!retention.vlm_enabled ? 'enabled' : 'disabled'}.`);
      await loadGovernance();
    } catch (err) {
      setGovMsg(`Update failed: ${err.message}`);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">System Settings &amp; Diagnostics</h1>
        <p className="text-sm text-slate-400 mt-1">
          Backend connection parameters, polling telemetry rates, and architectural diagnostics
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Theme / Appearance Switcher Card */}
        <div className="ds-card p-6 space-y-4">
          <h3 className="text-base font-semibold text-white flex items-center gap-2">
            <Palette className="h-4 w-4 text-amber-400" />
            Interface Theme
          </h3>
          <p className="text-xs text-slate-400 leading-relaxed">
            Choose between crisp Daylight Light Mode and Midnight Dark SaaS Mode. Saved automatically across sessions.
          </p>

          <div className="grid grid-cols-2 gap-3 pt-1">
            <button
              type="button"
              onClick={() => setTheme('light')}
              className={`p-3.5 rounded-xl border text-left transition-all flex flex-col gap-2 ${
                theme === 'light'
                  ? 'bg-blue-600/15 border-blue-500/60 ring-1 ring-blue-500/30'
                  : 'bg-slate-900 border-slate-800/80 hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between">
                <Sun className="h-4 w-4 text-amber-500" />
                {theme === 'light' && (
                  <span className="text-[10px] font-bold uppercase text-blue-400">Active</span>
                )}
              </div>
              <div>
                <div className="text-xs font-bold text-white">Light Mode</div>
                <div className="text-[10px] text-slate-400 mt-0.5">Bright daylight UI</div>
              </div>
            </button>

            <button
              type="button"
              onClick={() => setTheme('dark')}
              className={`p-3.5 rounded-xl border text-left transition-all flex flex-col gap-2 ${
                theme === 'dark'
                  ? 'bg-blue-600/15 border-blue-500/60 ring-1 ring-blue-500/30'
                  : 'bg-slate-900 border-slate-800/80 hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between">
                <Moon className="h-4 w-4 text-blue-400" />
                {theme === 'dark' && (
                  <span className="text-[10px] font-bold uppercase text-blue-400">Active</span>
                )}
              </div>
              <div>
                <div className="text-xs font-bold text-white">Dark Mode</div>
                <div className="text-[10px] text-slate-400 mt-0.5">Sleek dark console</div>
              </div>
            </button>
          </div>
        </div>

        {/* Backend Connection Diagnostics */}
        <div className="ds-card p-5 space-y-4">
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
        <div className="ds-card p-5 space-y-4">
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

      {/* Role-Based Access Control Directory */}
      <div className="ds-card p-5 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <Users className="h-4 w-4 text-blue-400" />
            Role-Based Access Control (RBAC)
          </h3>
          {user && (
            <span className="text-xs font-mono text-slate-400">
              Signed in as: <strong className="text-white">{user.username}</strong> ({user.role})
            </span>
          )}
        </div>

        {isOwner ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
            {accounts.map((acc) => (
              <div key={acc.username} className="rounded-xl bg-slate-900 border border-slate-800 p-3 flex items-center justify-between text-xs">
                <div>
                  <div className="font-semibold text-white">{acc.full_name}</div>
                  <div className="font-mono text-slate-400 text-[11px]">@{acc.username}</div>
                </div>
                <span className="px-2 py-0.5 rounded bg-blue-500/15 border border-blue-500/30 text-blue-300 font-bold uppercase text-[10px]">
                  {acc.role}
                </span>
              </div>
            ))}
          </div>
        ) : (
          <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 text-xs text-slate-400 flex items-center gap-2">
            <Lock className="h-4 w-4 text-amber-400" />
            Account directory is restricted to Owner accounts. Manager role has operational monitoring &amp; export access.
          </div>
        )}
      </div>

      {/* Architectural Guarantee Card */}
      <div className="ds-card p-5">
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

      {/* SRS Governance: Retention Policies, Model Registry & Audit Trail */}
      {govMsg && (
        <div className="rounded-xl bg-blue-500/10 border border-blue-500/30 p-3 text-xs text-blue-200">
          {govMsg}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="ds-card p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Database className="h-4 w-4 text-blue-400" />
              Retention Policy &amp; Exploratory VLM Switch (NFR-11)
            </h3>
            {canManageTech && (
              <button
                onClick={handlePurgeNow}
                className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-[11px] font-semibold text-slate-200"
              >
                Run Purge Now
              </button>
            )}
          </div>
          {retention && (
            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="rounded-lg bg-slate-900/70 p-2.5 border border-slate-800">
                <div className="text-slate-400 text-[10px]">Routine Clips</div>
                <div className="font-mono font-bold text-white">{retention.routine_clip_days} days</div>
              </div>
              <div className="rounded-lg bg-slate-900/70 p-2.5 border border-slate-800">
                <div className="text-slate-400 text-[10px]">Verified Incident Clips</div>
                <div className="font-mono font-bold text-white">{retention.verified_incident_days} days</div>
              </div>
              <div className="rounded-lg bg-slate-900/70 p-2.5 border border-slate-800">
                <div className="text-slate-400 text-[10px]">Metadata &amp; Audit</div>
                <div className="font-mono font-bold text-white">{retention.event_audit_months} months</div>
              </div>
              <div className="rounded-lg bg-slate-900/70 p-2.5 border border-slate-800 flex items-center justify-between">
                <div>
                  <div className="text-slate-400 text-[10px]">Optional VLM Hook</div>
                  <div className="font-mono font-bold text-white">{retention.vlm_enabled ? 'ON' : 'OFF (Default)'}</div>
                </div>
                {canManageTech && (
                  <button
                    onClick={handleToggleVlm}
                    className="px-2 py-1 rounded bg-blue-600/20 text-blue-300 text-[10px] font-semibold"
                  >
                    Toggle
                  </button>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="ds-card p-5 space-y-3">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <Cpu className="h-4 w-4 text-emerald-400" />
            Model &amp; Licence Registry (NFR-12, NFR-14)
          </h3>
          <div className="space-y-2 max-h-48 overflow-y-auto text-xs">
            {models.map((m) => (
              <div key={m.model_name} className="rounded-lg bg-slate-900/70 border border-slate-800 p-2.5 flex items-center justify-between">
                <div>
                  <div className="font-mono font-semibold text-slate-200">
                    {m.model_name} <span className="text-slate-500">({m.version})</span>
                  </div>
                  <div className="text-[10px] text-slate-400">{m.capability} • {m.license_name}</div>
                </div>
                <span className="px-2 py-0.5 rounded bg-slate-800 text-[10px] font-mono text-blue-300">
                  {m.status}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Append-Only Audit Logs Viewer */}
      <div className="ds-card p-5 space-y-3">
        <h3 className="text-sm font-semibold text-white flex items-center gap-2">
          <History className="h-4 w-4 text-amber-400" />
          Append-Only System Audit Log (NFR-09)
        </h3>
        <div className="space-y-1.5 max-h-56 overflow-y-auto text-xs">
          {auditLogs.length === 0 ? (
            <p className="text-slate-500 text-xs">No audit events recorded yet.</p>
          ) : (
            auditLogs.map((a) => (
              <div key={a.id} className="flex justify-between text-slate-400 border-b border-slate-800/50 pb-1">
                <span>
                  <strong className="text-slate-200">{a.actor_username}</strong> ({a.actor_role}) &rarr;{' '}
                  <span className="font-mono text-blue-300">{a.action}</span> [{a.target_type}:{a.target_id}]
                </span>
                <span className="font-mono text-[10px]">{a.created_at.slice(0, 19)}</span>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
