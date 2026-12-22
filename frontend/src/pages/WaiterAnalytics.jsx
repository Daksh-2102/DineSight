import React, { useEffect, useState } from 'react';
import { supervisorService } from '../services/supervisorService';
import { useSystem } from '../context/SystemContext';
import { MetricCard } from '../components/common/MetricCard';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { CrmInsights } from './CrmInsights';
import {
  UserCheck,
  Award,
  AlertCircle,
  Sliders,
  CheckCircle2,
  ShieldAlert,
  RefreshCw,
  Database,
} from 'lucide-react';

export function WaiterAnalytics() {
  const { isOwner } = useSystem();
  const [waiterTab, setWaiterTab] = useState('indices');
  const [waiterData, setWaiterData] = useState(null);
  const [indicesData, setIndicesData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [saveMsg, setSaveMsg] = useState(null);

  // Manual Role Correction Form State (FR-18)
  const [corrSession, setCorrSession] = useState('');
  const [corrTrackId, setCorrTrackId] = useState('');
  const [corrRole, setCorrRole] = useState('STAFF_CANDIDATE');
  const [corrSection, setCorrSection] = useState('');
  const [corrNote, setCorrNote] = useState('');

  // Owner WSQI Weight Editor State (FR-24)
  const [weights, setWeights] = useState({
    S1_approach_promptness: 0.35,
    S2_on_time_rate: 0.25,
    S3_attendance_continuity: 0.25,
    S4_revisit_regularity: 0.15,
  });
  const [weightNote, setWeightNote] = useState('');

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [w, idx] = await Promise.all([
        supervisorService.getWaiterAnalytics(),
        supervisorService.getServiceIndices(),
      ]);
      setWaiterData(w);
      setIndicesData(idx);
      const wMap = idx?.rsqi?.weights_used;
      const firstWsqi = idx?.wsqi_tracks?.[0]?.weights_used || wMap;
      if (idx?.wsqi_tracks?.[0]?.weights_used) {
        setWeights(idx.wsqi_tracks[0].weights_used);
      }
      if (!corrSession && w?.track_sessions?.[0]) {
        setCorrSession(w.track_sessions[0].session_id);
        setCorrTrackId(String(w.track_sessions[0].raw_track_id));
      }
    } catch (err) {
      setError(err.message || 'Failed to load waiter analytics and indices.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const handleCorrectRole = async (e) => {
    e.preventDefault();
    setSaveMsg(null);
    setError(null);
    try {
      const res = await supervisorService.correctTrackRole({
        session_id: corrSession || 'LEGACY_SESSION',
        camera_id: 'cam_main',
        raw_track_id: Number(corrTrackId || 1),
        new_role: corrRole,
        assigned_section: corrSection || null,
        note: corrNote || 'Dashboard manual correction',
      });
      setSaveMsg(`Audited correction saved: ${res.anonymous_label} -> ${res.role_label}`);
      await loadData();
    } catch (err) {
      setError(err.message || 'Role correction failed.');
    }
  };

  const handleSaveWeights = async (e) => {
    e.preventDefault();
    setSaveMsg(null);
    setError(null);
    try {
      const numeric = Object.fromEntries(
        Object.entries(weights).map(([k, v]) => [k, Number(v)])
      );
      const res = await supervisorService.updateIndexWeights({
        wsqi_weights: numeric,
        change_note: weightNote || 'Updated via WSQI governance dashboard',
      });
      setSaveMsg(`Saved new index configuration version ${res.version} (audited).`);
      await loadData();
    } catch (err) {
      setError(err.message || 'Weight update failed.');
    }
  };

  const rsqi = indicesData?.rsqi || {};
  const wsqiTracks = indicesData?.wsqi_tracks || [];
  const staffMetrics = waiterData?.staff_metrics || [];

  return (
    <div className="space-y-6">
      <div className="ds-card p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-lg font-bold tracking-tight flex items-center gap-2">
            <Award className="h-5 w-5 text-blue-400" />
            Point 2: Waiter Performance, WSQI &amp; RSQI
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Tracks anonymous staff movements (`S-IDs`), first-approach latency &amp; table visits, deriving WSQI &amp; overall RSQI (SRS Appendix B)
          </p>
        </div>
        <button
          onClick={loadData}
          disabled={loading}
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-200"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh Metrics
        </button>
      </div>

      {/* Point 2 Sub-Navigation Tabs */}
      <div className="flex flex-wrap items-center gap-2 border-b border-slate-800/80 pb-3">
        {[
          { id: 'indices', label: 'Waiter KPIs, WSQI & RSQI', icon: Award },
          { id: 'audit_crm', label: 'Role Audit, Weight Config & CRM', icon: Database },
        ].map((tab) => {
          const Icon = tab.icon;
          const active = waiterTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setWaiterTab(tab.id)}
              className={`inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
                active
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'bg-slate-900/70 text-slate-300 hover:bg-slate-800 border border-slate-800'
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Mandatory Non-Judgement Disclaimer (FR-25) */}
      <div className="rounded-xl bg-amber-500/10 border border-amber-500/30 p-3.5 flex items-start gap-3 text-xs text-amber-200">
        <ShieldAlert className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
        <div>
          <span className="font-semibold">How Point 2 Works (Experimental &amp; Auditable): </span>
          {rsqi.non_judgement_notice ||
            'Operational indicators summarize only camera-visible behaviour (S1=Approach Delay, S2=On-Time Rate, S3=Table Continuity, S4=Revisit Regularity; R1–R6 combine them into RSQI).'}
        </div>
      </div>

      {waiterTab === 'indices' && (
      <>

      {error && <ErrorBanner message={error} onRetry={loadData} />}
      {saveMsg && (
        <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/30 p-3 text-xs text-emerald-300 flex items-center gap-2">
          <CheckCircle2 className="h-4 w-4" />
          {saveMsg}
        </div>
      )}

      {/* KPI Row: Observed Behaviour vs Inferred Index */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        <MetricCard
          title="Observed Seatings"
          value={waiterData?.total_seatings ?? 0}
          subtitle={`Excluded UNKNOWN: ${waiterData?.excluded_unknown_seatings ?? 0}`}
          icon={UserCheck}
        />
        <MetricCard
          title="Active Staff Tracks"
          value={waiterData?.active_staff_tracks ?? 0}
          subtitle="Session-scoped anonymous S-IDs"
          icon={UserCheck}
        />
        <MetricCard
          title="Service Desk Visits"
          value={waiterData?.service_desk_metrics?.staff_desk_visits ?? 0}
          subtitle={
            waiterData?.service_desk_metrics?.mean_dispatch_to_table_sec !== null &&
            waiterData?.service_desk_metrics?.mean_dispatch_to_table_sec !== undefined
              ? `Avg Dispatch: ${waiterData.service_desk_metrics.mean_dispatch_to_table_sec}s`
              : `Mean Dwell: ${waiterData?.service_desk_metrics?.mean_desk_dwell_sec ?? 'N/A'}s`
          }
          icon={Database}
        />
        <MetricCard
          title="Delayed Service Seatings"
          value={waiterData?.delayed_service_seatings ?? 0}
          subtitle="Occupied above delay threshold"
          icon={AlertCircle}
        />
        <MetricCard
          title={`RSQI (${indicesData?.config_version || 'v1.0.0'})`}
          value={rsqi.rsqi_score !== null && rsqi.rsqi_score !== undefined ? `${rsqi.rsqi_score}` : 'Insufficient Data'}
          subtitle={rsqi.insufficient_reason || `Verified incidents: ${rsqi.verified_incidents_count ?? 0}`}
          icon={Award}
        />
      </div>

      {/* Section A: Observed Per-Track Waiter Indicators (FR-19 to FR-23) */}
      <div className="ds-card p-5 space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold">Observed Waiter Performance Indicators (Behaviour Layer)</h2>
          <span className="text-[11px] text-slate-400">
            {waiterData?.attribution_notice}
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="border-b border-slate-800 text-slate-400 uppercase text-[10px]">
              <tr>
                <th className="py-2 pr-3">Anonymous Track</th>
                <th className="py-2 pr-3">Seatings</th>
                <th className="py-2 pr-3">Visits</th>
                <th className="py-2 pr-3">Est. First Approach</th>
                <th className="py-2 pr-3">Unattended Time</th>
                <th className="py-2 pr-3">Coverage</th>
                <th className="py-2 pr-3">Quality Flag</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {staffMetrics.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-slate-500">
                    No staff approach events recorded yet. Analyze a video on the Video Search &amp; Events page first.
                  </td>
                </tr>
              ) : (
                staffMetrics.map((m) => (
                  <tr key={m.track_label}>
                    <td className="py-2.5 pr-3 font-mono font-semibold text-amber-300">{m.track_label}</td>
                    <td className="py-2.5 pr-3">{m.attributed_seatings_count}</td>
                    <td className="py-2.5 pr-3">{m.table_visits_count}</td>
                    <td className="py-2.5 pr-3">
                      {m.mean_estimated_response_sec !== null ? `${m.mean_estimated_response_sec}s (est.)` : 'Unavailable'}
                    </td>
                    <td className="py-2.5 pr-3">{m.unattended_duration_sec}s</td>
                    <td className="py-2.5 pr-3">{Math.round((m.observation_coverage || 0) * 100)}%</td>
                    <td className="py-2.5 pr-3">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                          m.quality_flag === 'ok'
                            ? 'bg-emerald-500/15 text-emerald-300'
                            : 'bg-amber-500/15 text-amber-300'
                        }`}
                      >
                        {m.status_note}
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Section B: WSQI Distribution & RSQI Sub-Indicators (Inferred Layer) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="ds-card p-5 space-y-3">
          <h2 className="text-sm font-semibold">Per-Track WSQI Breakdown (w/ Coverage &amp; 95% CI)</h2>
          {wsqiTracks.length === 0 ? (
            <p className="text-xs text-slate-500">No WSQI tracks computed yet.</p>
          ) : (
            <div className="space-y-3">
              {wsqiTracks.map((c) => (
                <div key={c.track_label} className="rounded-xl bg-slate-900/70 border border-slate-800 p-3.5 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-xs font-bold text-blue-300">{c.track_label}</span>
                    <span className="text-xs font-semibold">
                      {c.wsqi_score !== null ? `WSQI: ${c.wsqi_score}` : 'Insufficient Data'}
                      {c.uncertainty_interval_95 && (
                        <span className="text-slate-400 ml-2 text-[11px]">
                          [95% CI: {c.uncertainty_interval_95.low}–{c.uncertainty_interval_95.high}]
                        </span>
                      )}
                    </span>
                  </div>
                  {c.insufficient_reason && (
                    <div className="text-[11px] text-amber-300">Reason: {c.insufficient_reason}</div>
                  )}
                  <div className="grid grid-cols-2 gap-2 text-[11px] text-slate-300">
                    {Object.entries(c.sub_indicators || {}).map(([k, v]) => (
                      <div key={k} className="flex justify-between bg-slate-950/60 rounded-lg px-2 py-1">
                        <span className="text-slate-400 truncate pr-2">{k}</span>
                        <span className="font-mono">
                          {v.status === 'available' ? v.value : 'N/A'}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="ds-card p-5 space-y-3">
          <h2 className="text-sm font-semibold">RSQI Sub-Indicators &amp; Sensitivity Check</h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
            {Object.entries(rsqi.sub_indicators || {}).map(([k, v]) => (
              <div key={k} className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 flex justify-between items-center">
                <span className="text-slate-300 text-[11px]">{k}</span>
                <span className="font-mono font-semibold text-blue-300">
                  {v.status === 'available' ? v.value : 'unavailable'}
                </span>
              </div>
            ))}
          </div>
          {indicesData?.sensitivity_analysis && (
            <div className="text-[11px] text-slate-400 pt-2">
              ±20% Weight Perturbation Check: max delta{' '}
              <span className="text-slate-200 font-mono">
                {indicesData.sensitivity_analysis.max_score_delta ?? 'N/A'}
              </span>{' '}
              | Ranking Changed:{' '}
              <span className="text-slate-200 font-mono">
                {String(indicesData.sensitivity_analysis.ranking_changed)}
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Section C: Manual Role Correction (Owner/Manager) + Owner Weight Editor */}
      </>
      )}

      {waiterTab === 'audit_crm' && (
      <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <form onSubmit={handleCorrectRole} className="ds-card p-5 space-y-3">
          <h2 className="text-sm font-semibold">Manual Track Role Correction (Audited, FR-18)</h2>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <input
              value={corrSession}
              onChange={(e) => setCorrSession(e.target.value)}
              placeholder="Session ID (e.g. SUP_ccvt8)"
              className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2"
            />
            <input
              value={corrTrackId}
              onChange={(e) => setCorrTrackId(e.target.value)}
              placeholder="Raw Track ID (e.g. 3)"
              className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2"
            />
            <select
              value={corrRole}
              onChange={(e) => setCorrRole(e.target.value)}
              className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2"
            >
              <option value="STAFF_CANDIDATE">STAFF_CANDIDATE</option>
              <option value="CUSTOMER_CANDIDATE">CUSTOMER_CANDIDATE</option>
              <option value="UNKNOWN">UNKNOWN</option>
            </select>
            <input
              value={corrSection}
              onChange={(e) => setCorrSection(e.target.value)}
              placeholder="Section (optional, e.g. T1-T3)"
              className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2"
            />
          </div>
          <input
            value={corrNote}
            onChange={(e) => setCorrNote(e.target.value)}
            placeholder="Reason / audit note"
            className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-xs"
          />
          <button
            type="submit"
            className="px-4 py-2 rounded-xl bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white"
          >
            Save Audited Correction
          </button>
        </form>

        <form onSubmit={handleSaveWeights} className="ds-card p-5 space-y-3">
          <h2 className="text-sm font-semibold flex items-center gap-2">
            <Sliders className="h-4 w-4 text-blue-400" />
            WSQI Weights Configuration (Owner Only, FR-24)
          </h2>
          <div className="grid grid-cols-2 gap-3 text-xs">
            {Object.entries(weights).map(([k, val]) => (
              <label key={k} className="space-y-1">
                <span className="text-[11px] text-slate-400 block">{k}</span>
                <input
                  type="number"
                  step="0.05"
                  min="0"
                  max="1"
                  disabled={!isOwner}
                  value={val}
                  onChange={(e) => setWeights({ ...weights, [k]: e.target.value })}
                  className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-1.5 disabled:opacity-50"
                />
              </label>
            ))}
          </div>
          <input
            disabled={!isOwner}
            value={weightNote}
            onChange={(e) => setWeightNote(e.target.value)}
            placeholder="Version change note"
            className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-xs disabled:opacity-50"
          />
          <button
            type="submit"
            disabled={!isOwner}
            className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-xs font-semibold text-white"
          >
            {isOwner ? 'Save Versioned Weights' : 'Owner Role Required to Edit Weights'}
          </button>
        </form>
      </div>
      <CrmInsights />
      </div>
      )}
    </div>
  );
}
