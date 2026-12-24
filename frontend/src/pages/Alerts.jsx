import React, { useState, useEffect, useCallback } from 'react';
import { usePolling } from '../hooks/usePolling';
import { alertsService } from '../services/alertsService';
import { useSystem } from '../context/SystemContext';
import { ErrorBanner } from '../components/common/ErrorBanner';
import {
  AlertTriangle,
  CheckCircle2,
  Info,
  Clock,
  Sliders,
  Save,
  Lock,
} from 'lucide-react';

export function Alerts() {
  const { isOwner, activeSessionId } = useSystem();
  const fetchAlerts = useCallback(() => alertsService.getActiveAlerts(activeSessionId), [activeSessionId]);
  const { data: activeResp, error, refetch } = usePolling(fetchAlerts, 3000);

  const [formState, setFormState] = useState({
    high_occupancy_pct: 80,
    queue_congestion_count: 3,
    long_wait_sec: 60,
  });
  const [saving, setSaving] = useState(false);
  const [saveFeedback, setSaveFeedback] = useState(null);

  useEffect(() => {
    if (activeResp?.thresholds) {
      setFormState({
        high_occupancy_pct: activeResp.thresholds.high_occupancy_pct,
        queue_congestion_count: activeResp.thresholds.queue_congestion_count,
        long_wait_sec: activeResp.thresholds.long_wait_sec,
      });
    }
  }, [activeResp?.thresholds?.high_occupancy_pct, activeResp?.thresholds?.queue_congestion_count, activeResp?.thresholds?.long_wait_sec]);

  async function handleSaveThresholds(e) {
    e.preventDefault();
    setSaving(true);
    setSaveFeedback(null);
    try {
      await alertsService.updateThresholds({
        high_occupancy_pct: Number(formState.high_occupancy_pct),
        queue_congestion_count: Number(formState.queue_congestion_count),
        long_wait_sec: Number(formState.long_wait_sec),
      });
      setSaveFeedback({ ok: true, msg: 'SLA alert thresholds saved to SQLite.' });
      refetch();
    } catch (err) {
      setSaveFeedback({ ok: false, msg: err.message || 'Failed to save thresholds.' });
    } finally {
      setSaving(false);
    }
  }

  const alerts = activeResp?.alerts || [];

  const levelStyles = {
    critical: {
      card: 'bg-rose-500/10 border-rose-500/30 text-rose-300',
      badge: 'bg-rose-500/20 text-rose-400 border border-rose-500/30',
      icon: 'text-rose-400',
      IconComp: Clock,
    },
    warning: {
      card: 'bg-amber-500/10 border-amber-500/30 text-amber-300',
      badge: 'bg-amber-500/20 text-amber-400 border border-amber-500/30',
      icon: 'text-amber-400',
      IconComp: AlertTriangle,
    },
    info: {
      card: 'bg-blue-500/10 border-blue-500/30 text-blue-300',
      badge: 'bg-blue-500/20 text-blue-400 border border-blue-500/30',
      icon: 'text-blue-400',
      IconComp: Info,
    },
    success: {
      card: 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300',
      badge: 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30',
      icon: 'text-emerald-400',
      IconComp: CheckCircle2,
    },
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">Operational Alerts &amp; SLA Rules</h1>
        <p className="text-sm text-slate-400 mt-1">
          Server-evaluated SLA notifications backed by SQLite alert thresholds and live vision telemetry
        </p>
      </div>

      {error && <ErrorBanner message={error.message} />}

      {/* SLA Threshold Configuration Panel */}
      <form
        onSubmit={handleSaveThresholds}
        className="ds-card p-5 space-y-4"
      >
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <Sliders className="h-4 w-4 text-blue-400" />
            Configured Alert Thresholds
          </h3>
          {!isOwner && (
            <span className="text-[11px] text-amber-400 flex items-center gap-1">
              <Lock className="h-3.5 w-3.5" />
              Read-only (Owner role required to modify)
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
          <div>
            <label htmlFor="sla-high-occ" className="block text-slate-400 mb-1">High Occupancy Alert (%)</label>
            <input
              id="sla-high-occ"
              type="number"
              min={10}
              max={100}
              disabled={!isOwner}
              value={formState.high_occupancy_pct}
              onChange={(e) => setFormState({ ...formState, high_occupancy_pct: e.target.value })}
              className="w-full rounded-xl bg-slate-900 border border-slate-800 px-3 py-2 text-sm text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 disabled:opacity-60"
            />
          </div>
          <div>
            <label htmlFor="sla-queue-congestion" className="block text-slate-400 mb-1">Queue Congestion (Patrons)</label>
            <input
              id="sla-queue-congestion"
              type="number"
              min={1}
              max={50}
              disabled={!isOwner}
              value={formState.queue_congestion_count}
              onChange={(e) => setFormState({ ...formState, queue_congestion_count: e.target.value })}
              className="w-full rounded-xl bg-slate-900 border border-slate-800 px-3 py-2 text-sm text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 disabled:opacity-60"
            />
          </div>
          <div>
            <label className="block text-slate-400 mb-1">Prolonged Queue Wait (Sec)</label>
            <input
              type="number"
              min={5}
              max={3600}
              disabled={!isOwner}
              value={formState.long_wait_sec}
              onChange={(e) => setFormState({ ...formState, long_wait_sec: e.target.value })}
              className="w-full rounded-xl bg-slate-900 border border-slate-800 px-3 py-2 text-white disabled:opacity-60"
            />
          </div>
        </div>

        {isOwner && (
          <div className="flex items-center justify-between pt-2">
            <div className="text-xs">
              {saveFeedback && (
                <span className={saveFeedback.ok ? 'text-emerald-400' : 'text-rose-400'}>
                  {saveFeedback.msg}
                </span>
              )}
            </div>
            <button
              type="submit"
              disabled={saving}
              className="px-4 py-2 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-xs font-semibold text-white flex items-center gap-1.5 transition-colors"
            >
              <Save className="h-3.5 w-3.5" />
              {saving ? 'Saving...' : 'Save SLA Rules'}
            </button>
          </div>
        )}
      </form>

      {/* Active Alerts Feed */}
      <div className="space-y-3">
        {alerts.map((alert) => {
          const style = levelStyles[alert.level] || levelStyles.info;
          const Icon = style.IconComp;

          return (
            <div
              key={alert.id}
              className={`rounded-2xl border p-4 transition-all ${style.card}`}
            >
              <div className="flex items-start justify-between gap-4">
                <div className="flex items-start gap-3.5">
                  <div className={`p-2 rounded-xl bg-slate-900/60 shrink-0 ${style.icon}`}>
                    <Icon className="h-5 w-5" />
                  </div>
                  <div>
                    <h3 className="text-sm font-bold text-white">{alert.title}</h3>
                    <p className="text-xs mt-1 text-slate-300 leading-relaxed">{alert.message}</p>
                    <p className="text-[11px] font-mono text-slate-400 mt-1.5">
                      Measured: {alert.metric_value} • Threshold: {alert.threshold}
                    </p>
                  </div>
                </div>

                <div className="text-right shrink-0">
                  <span
                    className={`px-2.5 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider ${style.badge}`}
                  >
                    {alert.level}
                  </span>
                  <p className="text-[10px] text-slate-400 font-mono mt-1">{alert.timestamp}</p>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
