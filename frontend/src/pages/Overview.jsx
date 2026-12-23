import React, { useCallback } from 'react';
import { Link } from 'react-router-dom';
import { useSystem } from '../context/SystemContext';
import { analyticsService } from '../services/analyticsService';
import { supervisorService } from '../services/supervisorService';
import { tableService } from '../services/tableService';
import { eventService } from '../services/eventService';
import { usePolling } from '../hooks/usePolling';
import { MetricCard } from '../components/common/MetricCard';
import { StatusBadge } from '../components/common/StatusBadge';
import { ErrorBanner } from '../components/common/ErrorBanner';
import {
  Users,
  UtensilsCrossed,
  Clock,
  Activity,
  TrendingUp,
  ArrowRight,
  DoorOpen,
  Sparkles,
  Award,
  AlertTriangle,
  Film,
} from 'lucide-react';
import {
  AreaChart,
  Area,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from 'recharts';

export function Overview() {
  const { activeSessionId } = useSystem();

  const fetchOv = useCallback(() => analyticsService.getOverview(activeSessionId), [activeSessionId]);
  const fetchTables = useCallback(() => tableService.getTableStates(activeSessionId), [activeSessionId]);
  const fetchOccHist = useCallback(() => analyticsService.getOccupancyHistory(30, 0, null, null, activeSessionId), [activeSessionId]);
  const fetchUtil = useCallback(() => analyticsService.getTableUtilization(activeSessionId), [activeSessionId]);
  const fetchEvents = useCallback(() => eventService.getEvents({ limit: 8, offset: 0, sessionId: activeSessionId }), [activeSessionId]);

  const { data: overview, error: ovError, refetch: refetchOv } = usePolling(fetchOv, 4000);
  const { data: tableStatesResp } = usePolling(fetchTables, 3000);
  const { data: occupancyHist } = usePolling(fetchOccHist, 10000);
  const { data: utilization } = usePolling(fetchUtil, 10000);
  const { data: recentEvents } = usePolling(fetchEvents, 5000);
  const fetchMgr = useCallback(() => supervisorService.getManagerInsights().catch(() => null), []);
  const { data: mgrInsights } = usePolling(fetchMgr, 8000);
  const brief = mgrInsights?.brief || {};
  const allRecordings = mgrInsights?.recordings || [];

  const chartData = (occupancyHist?.items || [])
    .slice()
    .reverse()
    .map((item) => ({
      time: new Date(item.recorded_at).toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      }),
      occupancy: Math.round(item.occupancy_percentage),
      queue: item.queue_length,
      occupied: item.occupied_tables,
    }));

  const barData = (utilization?.tables || []).map((t) => ({
    name: t.table_id.replace('table_', 'T'),
    utilization: t.utilization_pct ?? 0,
    transitions: t.total_state_transitions,
    state: t.latest_state,
  }));

  const tables = tableStatesResp?.tables || [];
  const totalTables = overview?.total_tables ?? tables.length;
  const occupiedTables = overview?.occupied_tables ?? 0;
  const vacantTables = overview?.vacant_tables ?? Math.max(0, totalTables - occupiedTables);
  const occPct = overview?.occupancy_percentage ?? 0.0;
  const overallUtilPct = overview?.overall_utilization_pct ?? 0.0;
  const peakOccupied = overview?.peak_occupied_tables ?? occupiedTables;
  const completedTurns = overview?.completed_occupancy_sessions ?? 0;
  const ongoingSessions = overview?.incomplete_occupancy_sessions ?? 0;
  const obsDuration = overview?.observed_duration_sec ?? 0.0;
  const qSupported = overview?.queue_supported ?? true;
  const eSupported = overview?.entrance_supported ?? true;
  const queueLen = overview?.current_queue_length;
  const avgWait = overview?.avg_completed_queue_wait_sec;
  const netFootfall = overview?.net_in_building;
  const isPipelineActive = overview?.pipeline_status === 'RUNNING';

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Operations Overview</h1>
          <p className="text-xs text-slate-400 mt-1">
            Real-time dining room telemetry, queue metrics, and operational throughput
          </p>
        </div>
        <div className="flex items-center gap-2.5 self-start md:self-auto">
          <span className="text-xs text-slate-500">Pipeline:</span>
          <span
            className={`px-3 py-1 rounded-full text-[11px] font-semibold flex items-center gap-2 ${
              isPipelineActive
                ? 'bg-emerald-500/12 border border-emerald-500/35 text-emerald-300'
                : 'bg-amber-500/12 border border-amber-500/35 text-amber-300'
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                isPipelineActive ? 'bg-emerald-400 animate-ping' : 'bg-amber-400'
              }`}
            />
            {isPipelineActive ? 'VISION ENGINE ACTIVE' : 'DATABASE REPLAY / IDLE'}
          </span>
        </div>
      </div>

      {ovError && <ErrorBanner message={ovError.message} onRetry={refetchOv} />}

      {/* KPI Cards: Current vs Aggregate */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          title="Current Occupancy"
          value={`${occPct}%`}
          subtitle={`${occupiedTables} of ${totalTables} tables seated`}
          icon={UtensilsCrossed}
          color={occPct > 75 ? 'rose' : occPct > 40 ? 'amber' : 'emerald'}
          trend={{
            label: 'Peak Simultaneous',
            value: `${peakOccupied} / ${totalTables} tables`,
            positive: vacantTables > 0,
          }}
          explain={{
            title: 'Current Table Occupancy',
            result: `${occPct}%`,
            basis: 'Latest seated table count divided by total configured dining tables for the selected session.',
            formula: 'Occupancy % = (occupied_tables / total_tables) × 100',
            parameters: [
              { name: 'occupied_tables', value: occupiedTables },
              { name: 'vacant_tables', value: vacantTables },
              { name: 'total_tables', value: totalTables },
              { name: 'peak_occupied_tables', value: peakOccupied },
              { name: 'session_id', value: activeSessionId || 'Default' },
            ],
            rules: [
              'Color bands: ≤40% green, 41–75% amber, >75% rose',
              'Updated directly from latest SQLite occupancy snapshot',
            ],
            calculation: totalTables > 0 ? `(${occupiedTables} / ${totalTables}) × 100 = ${occPct}%` : 'No tables configured.',
          }}
        />

        <MetricCard
          title="Session Utilization"
          value={`${overallUtilPct}%`}
          subtitle={`Across ${obsDuration.toFixed(0)}s observed footage`}
          icon={Activity}
          color="blue"
          trend={{
            label: 'Table Turnover',
            value: `${completedTurns} completed • ${ongoingSessions} ongoing`,
            positive: true,
          }}
          explain={{
            title: 'Session Utilization',
            result: `${overallUtilPct}%`,
            basis: 'Average share of observed session duration during which tables were occupied.',
            formula: 'Utilization % = (Σ table_occupied_sec / (total_tables × observed_duration_sec)) × 100',
            parameters: [
              { name: 'overall_utilization_pct', value: `${overallUtilPct}%` },
              { name: 'observed_duration_sec', value: `${obsDuration.toFixed(1)}s` },
              { name: 'completed_turns', value: completedTurns },
              { name: 'ongoing_sessions', value: ongoingSessions },
              { name: 'total_tables', value: totalTables },
            ],
            rules: [
              'Only counts verified observation intervals inside the selected session',
              'Completed turns close when a table transitions back to VACANT',
            ],
          }}
        />

        <MetricCard
          title="Queue Analytics"
          value={qSupported ? `${queueLen ?? 0} Waiting` : 'Unavailable'}
          subtitle={
            qSupported
              ? `Avg wait ${(avgWait ?? 0).toFixed(1)}s`
              : (overview?.queue_unavailable_reason || 'No queue lane in camera view')
          }
          icon={Users}
          color={qSupported ? ((queueLen ?? 0) > 3 ? 'rose' : 'amber') : 'slate'}
          trend={
            qSupported
              ? { label: 'Service Zone', value: 'Active Counter', positive: true }
              : undefined
          }
          explain={{
            title: 'Queue Analytics',
            result: qSupported ? `${queueLen ?? 0} waiting` : 'Unavailable',
            basis: qSupported
              ? 'Persons detected standing inside the configured waiting/queue ROI polygon.'
              : 'Camera ROI profile has no visible queue lane.',
            formula: qSupported ? 'avg_wait = mean(queue_exit_ts − queue_entry_ts)' : 'Not applicable (no queue ROI)',
            parameters: [
              { name: 'queue_supported', value: String(qSupported) },
              { name: 'current_queue_length', value: queueLen ?? 0 },
              { name: 'avg_completed_wait_sec', value: `${(avgWait ?? 0).toFixed(1)}s` },
              { name: 'session_id', value: activeSessionId || 'Default' },
            ],
            rules: [
              'Threshold: >3 waiting switches card highlight to rose',
              'Displays Unavailable rather than fake 0 when lane is out of view',
            ],
          }}
        />

        <MetricCard
          title="Entrance Footfall"
          value={eSupported ? `${netFootfall ?? 0}` : 'Unavailable'}
          subtitle={
            eSupported
              ? 'Entrance tripwire net count'
              : (overview?.entrance_unavailable_reason || 'Main entrance out of frame')
          }
          icon={DoorOpen}
          color={eSupported ? 'emerald' : 'slate'}
          trend={
            eSupported
              ? { label: 'Directional', value: 'Inflow Monitored', positive: true }
              : undefined
          }
          explain={{
            title: 'Entrance Footfall',
            result: eSupported ? `${netFootfall ?? 0}` : 'Unavailable',
            basis: eSupported
              ? 'Net count of tracked people crossing the directional entrance tripwire (IN minus OUT).'
              : 'Camera ROI profile does not cover the main entrance doorway.',
            formula: eSupported ? 'net_in_building = total_entered − total_exited' : 'Not applicable (entrance out of frame)',
            parameters: [
              { name: 'entrance_supported', value: String(eSupported) },
              { name: 'net_in_building', value: netFootfall ?? 0 },
              { name: 'session_id', value: activeSessionId || 'Default' },
            ],
            rules: [
              'Counts directional line crossings using anonymous track trajectories',
              'No faces or personal identifiers are stored',
            ],
          }}
        />
      </div>

      {/* Live Dining Room Snapshot Strip */}
      {tables.length > 0 && (
        <div className="ds-card p-4">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Dining Floor Status ({activeSessionId || 'Active Session'})
            </h2>
            <Link
              to="/monitor?tab=floorplan"
              className="text-xs font-medium text-blue-400 hover:text-blue-300 flex items-center gap-1 transition-colors"
            >
              <span>Open Floor Plan</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            {tables.map((t) => (
              <Link
                key={t.table_id}
                to="/floorplan"
                className="ds-card-subtle p-3 hover:border-slate-700 hover:bg-slate-900 transition-all flex flex-col justify-between gap-2"
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="text-xs font-bold text-white truncate">
                    {t.table_id.replace('table_', 'Table ')}
                  </span>
                  <span className="text-[11px] font-mono text-slate-400 tabular-metrics">
                    {t.occupant_count}/{t.max_capacity}
                  </span>
                </div>
                <StatusBadge state={t.current_state} size="sm" />
              </Link>
            ))}
          </div>
        </div>
      )}

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Occupancy Trend Chart */}
        <div className="lg:col-span-2 ds-card p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <TrendingUp className="h-4 w-4 text-blue-400" />
                Occupancy Dynamics (% Seated)
              </h3>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Snapshot rolling intervals from SQLite event log
              </p>
            </div>
            <span className="text-[11px] font-mono text-slate-500">Live 10s Snapshots</span>
          </div>

          <div className="h-64 w-full">
            {chartData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <defs>
                    <linearGradient id="occGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.38} />
                      <stop offset="95%" stopColor="#3b82f6" stopOpacity={0.0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="time" stroke="#64748b" fontSize={10} tickLine={false} />
                  <YAxis stroke="#64748b" fontSize={10} domain={[0, 100]} tickLine={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0b1120',
                      borderColor: '#1e293b',
                      borderRadius: '10px',
                      fontSize: '11px',
                    }}
                    labelStyle={{ color: '#94a3b8' }}
                  />
                  <Area
                    type="monotone"
                    dataKey="occupancy"
                    stroke="#3b82f6"
                    strokeWidth={2}
                    fill="url(#occGrad)"
                    name="Occupancy %"
                  />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                Awaiting snapshot collection... Run full-stack mode (python run.py --mode fullstack) to log snapshots.
              </div>
            )}
          </div>
        </div>

        {/* Table Turnover / Utilization Bar Chart */}
        <div className="ds-card p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <Activity className="h-4 w-4 text-purple-400" />
                Table State Turnover
              </h3>
              <p className="text-[11px] text-slate-400 mt-0.5">Transition frequencies per table</p>
            </div>
          </div>

          <div className="h-64 w-full">
            {barData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={barData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" stroke="#64748b" fontSize={10} tickLine={false} />
                  <YAxis stroke="#64748b" fontSize={10} allowDecimals={false} tickLine={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0b1120',
                      borderColor: '#1e293b',
                      borderRadius: '10px',
                      fontSize: '11px',
                    }}
                  />
                  <Bar
                    dataKey="utilization"
                    fill="#8b5cf6"
                    radius={[6, 6, 0, 0]}
                    name="Utilization %"
                  />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                No table transition history available.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Clear Walkthrough Cards for AI Supervisor Points 1 & 2 */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Link
          to="/events"
          className="ds-card p-5 border border-purple-500/25 hover:border-purple-400/50 transition-all group"
        >
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-purple-300">
              <Sparkles className="h-4 w-4" />
              Point 1 • Smart Video Analytics, Fights &amp; VLM
            </span>
            <ArrowRight className="h-4 w-4 text-slate-500 group-hover:text-purple-300 transition-colors" />
          </div>
          <p className="text-xs text-slate-300 mt-2 leading-relaxed">
            Analyzes 17-keypoint posture (standing, seated, crouching), flags rapid altercation spikes across dining counters &amp; floor, generates evidence MP4 clips, and explains the scene with local SmolVLM-256M.
          </p>
        </Link>

        <Link
          to="/waiters"
          className="ds-card p-5 border border-blue-500/25 hover:border-blue-400/50 transition-all group"
        >
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-blue-300">
              <Award className="h-4 w-4" />
              Point 2 • Waiter Tracking, WSQI &amp; RSQI
            </span>
            <ArrowRight className="h-4 w-4 text-slate-500 group-hover:text-blue-300 transition-colors" />
          </div>
          <p className="text-xs text-slate-300 mt-2 leading-relaxed">
            Tracks anonymous staff movements (`S-IDs`), measures first-approach delay and service revisits across calibrated tables, and derives audited WSQI &amp; overall RSQI scores.
          </p>
        </Link>
      </div>

      {/* Manager Action Brief + Customer/Waiter Inventory Across ALL Project Recordings */}
      {mgrInsights && (
        <div className="ds-card p-5 space-y-4">
          <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
            <div>
              <h2 className="text-sm font-bold text-white flex items-center gap-2">
                <Film className="h-4 w-4 text-blue-400" />
                Manager Command Summary Across All {brief.total_recordings ?? allRecordings.length} Recordings
              </h2>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Instant visibility into detected customers, active waiters (where visible), fight/unusual alerts, and service quality (RSQI)
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
              <span className="px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                Customers Detected: {brief.total_customers_detected ?? 0}
              </span>
              <span className="px-2.5 py-1 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30">
                Waiters Detected: {brief.total_waiters_detected ?? 0} (across {brief.videos_with_waiters ?? 0} videos)
              </span>
              <span className="px-2.5 py-1 rounded-full bg-rose-500/15 text-rose-300 border border-rose-500/30">
                Open Incidents: {brief.open_incidents ?? 0}
              </span>
              <span className="px-2.5 py-1 rounded-full bg-blue-500/15 text-blue-300 border border-blue-500/30">
                RSQI: {brief.rsqi_score ?? 'N/A'}
              </span>
            </div>
          </div>

          {/* Recommended Next Actions for Floor Manager */}
          {(brief.recommended_actions || []).length > 0 && (
            <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-3 space-y-1">
              <div className="text-[10px] font-bold uppercase tracking-wider text-amber-300 flex items-center gap-1.5">
                <AlertTriangle className="h-3.5 w-3.5" />
                Manager Action Highlights
              </div>
              {brief.recommended_actions.map((act, i) => (
                <p key={i} className="text-xs text-slate-300">
                  • {act}
                </p>
              ))}
            </div>
          )}

          {/* Complete Recording Table */}
          <div className="overflow-x-auto max-h-96 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-slate-950/95 border-b border-slate-800 text-slate-400 text-[10px] uppercase">
                <tr>
                  <th className="py-2 pr-3">Video Recording</th>
                  <th className="py-2 pr-3">Scene / Occupancy</th>
                  <th className="py-2 pr-3">Customers</th>
                  <th className="py-2 pr-3">Waiters</th>
                  <th className="py-2 pr-3">Zones</th>
                  <th className="py-2 pr-3">Manager Insight</th>
                  <th className="py-2 text-right">Open In</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {allRecordings.map((r) => (
                  <tr key={r.source_id} className="hover:bg-slate-900/40">
                    <td className="py-2.5 pr-3">
                      <div className="font-semibold text-slate-200 flex items-center gap-1.5">
                        {r.filename}
                        {r.is_live && (
                          <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[9px] font-mono">
                            LIVE
                          </span>
                        )}
                      </div>
                      <div className="text-[10px] font-mono text-slate-500">{r.source_id}</div>
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-[10px]">
                      <span className={`px-2 py-0.5 rounded-full ${r.scene_label === 'NON_RESTAURANT' ? 'bg-slate-800 text-slate-400' : 'bg-blue-500/15 text-blue-300'}`}>
                        {r.scene_label}
                      </span>{' '}
                      <span className="text-slate-400">{r.occupancy_label}</span>
                    </td>
                    <td className="py-2.5 pr-3 font-mono font-bold text-emerald-300">
                      {r.scene_label === 'NON_RESTAURANT' ? 'N/A' : r.customer_count}
                    </td>
                    <td className="py-2.5 pr-3 font-mono">
                      {r.scene_label === 'NON_RESTAURANT' ? (
                        <span className="text-slate-500">N/A</span>
                      ) : r.waiter_count > 0 ? (
                        <span className="px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300 font-bold">
                          {r.waiter_count} waiter(s)
                        </span>
                      ) : (
                        <span className="text-slate-500 text-[11px]">None in view</span>
                      )}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-[10px] text-slate-300">
                      {r.table_count}T{r.queue_supported ? '+Q' : ''}{r.entrance_supported ? '+E' : ''}
                    </td>
                    <td className="py-2.5 pr-3 text-[11px]">
                      <span className={r.unusual_flagged ? 'text-rose-300 font-semibold' : 'text-slate-300'}>
                        {r.insight}
                      </span>
                    </td>
                    <td className="py-2.5 text-right whitespace-nowrap space-x-1.5">
                      <Link
                        to={`/monitor?source=${encodeURIComponent(r.source_id)}`}
                        className="px-2 py-1 rounded-lg bg-blue-600/20 hover:bg-blue-600/30 text-blue-300 text-[10px] font-semibold"
                      >
                        Floor &amp; Cam
                      </Link>
                      <Link
                        to={`/events?video=${encodeURIComponent(r.supervisor_video_id)}`}
                        className="px-2 py-1 rounded-lg bg-purple-600/20 hover:bg-purple-600/30 text-purple-300 text-[10px] font-semibold"
                      >
                        Behavior &amp; VLM
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Recent Operational Events Table */}
      <div className="ds-card p-5">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="text-sm font-semibold text-white">Latest State Transitions</h3>
            <p className="text-[11px] text-slate-400 mt-0.5">
              Audited operational events from SQLite database
            </p>
          </div>
          <span className="text-xs text-slate-500 font-mono tabular-metrics">
            Total Logged: {recentEvents?.total ?? 0}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="pb-3 font-medium">Table</th>
                <th className="pb-3 font-medium">Transition</th>
                <th className="pb-3 font-medium">Occupants</th>
                <th className="pb-3 font-medium">Tableware</th>
                <th className="pb-3 font-medium text-right">Timestamp</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {(recentEvents?.items || []).length > 0 ? (
                recentEvents.items.map((ev) => (
                  <tr key={ev.id} className="hover:bg-slate-900/50 transition-colors">
                    <td className="py-3 font-semibold text-white">{ev.table_id.toUpperCase()}</td>
                    <td className="py-3">
                      <div className="inline-flex items-center gap-2">
                        <span className="text-slate-400 font-mono text-[11px]">
                          {ev.previous_state}
                        </span>
                        <span className="text-slate-600">→</span>
                        <StatusBadge state={ev.current_state} size="sm" />
                      </div>
                    </td>
                    <td className="py-3 text-slate-300 tabular-metrics">
                      {ev.occupant_count} Seated
                    </td>
                    <td className="py-3">
                      {ev.tableware_detected ? (
                        <span className="text-sky-400 font-medium">Detected</span>
                      ) : (
                        <span className="text-slate-500">None</span>
                      )}
                    </td>
                    <td className="py-3 text-right font-mono text-slate-400 tabular-metrics">
                      {new Date(ev.event_timestamp).toLocaleTimeString()}
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={5} className="py-6 text-center text-slate-500">
                    No state transition events logged yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
