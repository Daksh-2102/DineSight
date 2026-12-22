import React, { useEffect, useState } from 'react';
import { supervisorService } from '../services/supervisorService';
import { MetricCard } from '../components/common/MetricCard';
import { ErrorBanner } from '../components/common/ErrorBanner';
import {
  AlertTriangle,
  CheckCircle2,
  ArrowUpRight,
  XCircle,
  Play,
  ShieldCheck,
  RefreshCw,
} from 'lucide-react';

export function Incidents() {
  const [incidents, setIncidents] = useState([]);
  const [stats, setStats] = useState(null);
  const [noteById, setNoteById] = useState({});
  const [clipUrl, setClipUrl] = useState(null);
  const [clipTitle, setClipTitle] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadIncidents = async () => {
    setLoading(true);
    setError(null);
    try {
      const [list, st] = await Promise.all([
        supervisorService.getIncidents(),
        supervisorService.getIncidentStats(),
      ]);
      setIncidents(list?.incidents || []);
      setStats(st);
    } catch (err) {
      setError(err.message || 'Failed to load operational incidents.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadIncidents();
    return () => {
      if (clipUrl) URL.revokeObjectURL(clipUrl);
    };
  }, []);

  const handleAction = async (inc, action, outcomeStatus = null) => {
    setError(null);
    try {
      await supervisorService.actOnIncident(inc.incident_id, {
        action,
        outcome_status: outcomeStatus,
        note: noteById[inc.incident_id] || `Manager action: ${action}`,
      });
      await loadIncidents();
    } catch (err) {
      setError(err.message || 'Incident action failed.');
    }
  };

  const handleOpenClip = async (inc) => {
    if (!inc.clip_id) return;
    try {
      if (clipUrl) URL.revokeObjectURL(clipUrl);
      const url = await supervisorService.fetchAuthenticatedClipBlobUrl(inc.clip_id);
      setClipUrl(url);
      setClipTitle(`${inc.neutral_title} (${inc.clip_id})`);
    } catch (err) {
      setError(err.message || 'Unable to stream incident clip.');
    }
  };

  return (
    <div className="space-y-6">
      <div className="ds-card p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-lg font-bold tracking-tight flex items-center gap-2">
            <AlertTriangle className="h-5 w-5 text-amber-400" />
            Incident Detection, Verification &amp; Audit History
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Neutrally worded candidate events requiring human verification; all decisions write to an append-only audit log (FR-39 to FR-47)
          </p>
        </div>
        <button
          onClick={loadIncidents}
          disabled={loading}
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {error && <ErrorBanner message={error} onRetry={loadIncidents} />}

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard title="Total Candidate Incidents" value={stats?.total_incidents ?? 0} icon={AlertTriangle} />
        <MetricCard title="Pending Review / Uncertain" value={(stats?.candidate ?? 0) + (stats?.uncertain ?? 0)} icon={AlertTriangle} />
        <MetricCard title="Human Verified" value={stats?.verified_human ?? 0} icon={ShieldCheck} />
        <MetricCard
          title="False Positive Rate"
          value={stats?.false_positive_rate_reviewed !== null && stats?.false_positive_rate_reviewed !== undefined ? `${Math.round(stats.false_positive_rate_reviewed * 100)}%` : 'N/A'}
          subtitle={`Dismissed FP: ${stats?.false_positive ?? 0}`}
          icon={XCircle}
        />
      </div>

      {clipUrl && (
        <div className="ds-card p-4 space-y-2">
          <div className="text-xs font-semibold text-blue-300">{clipTitle}</div>
          <video controls autoPlay src={clipUrl} className="w-full max-h-80 rounded-xl bg-black" />
        </div>
      )}

      {/* Incident List */}
      <div className="ds-card p-5 space-y-3">
        <h2 className="text-sm font-semibold">Candidate &amp; Reviewed Incidents</h2>
        {incidents.length === 0 ? (
          <p className="text-xs text-slate-500 py-6 text-center">No operational candidate incidents recorded yet.</p>
        ) : (
          <div className="space-y-3">
            {incidents.map((inc) => (
              <div key={inc.incident_id} className="rounded-xl bg-slate-900/70 border border-slate-800 p-4 space-y-3">
                <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-2">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <span className="px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300 font-semibold">
                        {inc.severity}
                      </span>
                      <span className="px-2 py-0.5 rounded-full bg-blue-500/15 text-blue-300 font-mono text-[10px]">
                        Status: {inc.status}
                      </span>
                      <span className="px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 font-mono text-[10px]">
                        Workflow: {inc.workflow_state}
                      </span>
                      <span className="text-[11px] text-slate-400">
                        conf={Math.round((inc.confidence || 0) * 100)}% • recurrence={inc.recurrence_count}
                      </span>
                    </div>
                    <h3 className="text-xs font-bold text-slate-100">{inc.neutral_title}</h3>
                    <p className="text-xs text-slate-300">{inc.neutral_summary}</p>
                    <p className="text-[10px] text-slate-500 font-mono">
                      Camera: {inc.camera_id} | Trigger: {inc.trigger_rule} ({inc.model_version})
                      {inc.outcome_note ? ` | Note: ${inc.outcome_note}` : ''}
                    </p>
                  </div>

                  {inc.clip_id && (
                    <button
                      onClick={() => handleOpenClip(inc)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-blue-600/20 text-blue-300 text-xs font-semibold shrink-0"
                    >
                      <Play className="h-3.5 w-3.5" />
                      Verify Clip
                    </button>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-slate-800/80">
                  <input
                    value={noteById[inc.incident_id] || ''}
                    onChange={(e) => setNoteById({ ...noteById, [inc.incident_id]: e.target.value })}
                    placeholder="Verification note..."
                    className="flex-1 min-w-[180px] bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1.5 text-xs"
                  />
                  <button
                    onClick={() => handleAction(inc, 'verify', 'Verified')}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/30 text-emerald-300 text-[11px] font-semibold"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    Verify
                  </button>
                  <button
                    onClick={() => handleAction(inc, 'acknowledge')}
                    className="px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-[11px]"
                  >
                    Acknowledge
                  </button>
                  <button
                    onClick={() => handleAction(inc, 'dismiss', 'False Positive')}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 text-rose-300 text-[11px]"
                  >
                    <XCircle className="h-3.5 w-3.5" />
                    False Positive
                  </button>
                  <button
                    onClick={() => handleAction(inc, 'escalate')}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 text-amber-300 text-[11px]"
                  >
                    <ArrowUpRight className="h-3.5 w-3.5" />
                    Escalate to Owner
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Append-Only Audit History */}
      <div className="ds-card p-5 space-y-2">
        <h2 className="text-sm font-semibold">Recent Incident Audit Trail</h2>
        <div className="space-y-1.5 text-xs">
          {(stats?.recent_audit_trail || []).map((a) => (
            <div key={a.id} className="flex justify-between text-slate-400 border-b border-slate-800/50 pb-1">
              <span>
                <span className="text-slate-200 font-semibold">{a.actor_username}</span> ({a.actor_role}) &rarr;{' '}
                <span className="font-mono text-blue-300">{a.action}</span> on {a.target_id}
                {a.note ? ` — "${a.note}"` : ''}
              </span>
              <span className="font-mono text-[10px]">{a.created_at.slice(0, 19)}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
