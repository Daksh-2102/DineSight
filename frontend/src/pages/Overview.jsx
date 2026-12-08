import React, { useCallback } from 'react';
import { Link } from 'react-router-dom';
import { useSystem } from '../context/SystemContext';
import { analyticsService } from '../services/analyticsService';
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
              to="/floorplan"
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
