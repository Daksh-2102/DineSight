import React, { useState, useEffect } from 'react';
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
  ArrowUpRight, 
  DoorOpen 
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
  CartesianGrid 
} from 'recharts';

export function Overview() {
  const { data: overview, error: ovError, refetch: refetchOv } = usePolling(
    analyticsService.getOverview,
    4000
  );

  const { data: occupancyHist } = usePolling(
    () => analyticsService.getOccupancyHistory(20, 0),
    10000
  );

  const { data: utilization } = usePolling(
    analyticsService.getTableUtilization,
    10000
  );

  const { data: recentEvents } = usePolling(
    () => eventService.getEvents({ limit: 6, offset: 0 }),
    5000
  );

  // Format historical snapshots for Recharts
  const chartData = (occupancyHist?.items || [])
    .slice()
    .reverse()
    .map((item) => ({
      time: new Date(item.recorded_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
      occupancy: Math.round(item.occupancy_percentage),
      queue: item.queue_length,
      occupied: item.occupied_tables,
    }));

  // Format utilization for BarChart
  const barData = (utilization?.tables || []).map((t) => ({
    name: t.table_id.replace('table_', 'T'),
    transitions: t.total_state_transitions,
    state: t.latest_state,
  }));

  const totalTables = overview?.total_tables ?? 5;
  const occupiedTables = overview?.occupied_tables ?? 0;
  const vacantTables = overview?.vacant_tables ?? (totalTables - occupiedTables);
  const occPct = overview?.occupancy_percentage ?? 0.0;
  const queueLen = overview?.current_queue_length ?? 0;
  const avgWait = overview?.avg_completed_queue_wait_sec ?? 0.0;
  const netFootfall = overview?.net_in_building ?? 0;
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
        <div className="flex items-center gap-2">
          <span className="text-xs text-slate-400">Pipeline Status:</span>
          <span className={`px-2.5 py-1 rounded-full text-xs font-semibold flex items-center gap-1.5 ${
            isPipelineActive 
              ? 'bg-emerald-500/15 border border-emerald-500/30 text-emerald-400' 
              : 'bg-amber-500/15 border border-amber-500/30 text-amber-400'
          }`}>
            <span className={`w-1.5 h-1.5 rounded-full ${isPipelineActive ? 'bg-emerald-400 animate-ping' : 'bg-amber-400'}`} />
            {isPipelineActive ? 'VISION ENGINE ACTIVE' : 'DATABASE REPLAY / IDLE'}
          </span>
        </div>
      </div>

      {ovError && <ErrorBanner message={ovError.message} onRetry={refetchOv} />}

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          title="Dining Occupancy"
          value={`${occPct}%`}
          subtitle={`${occupiedTables} of ${totalTables} tables seated`}
          icon={UtensilsCrossed}
          color={occPct > 75 ? 'rose' : occPct > 40 ? 'amber' : 'emerald'}
          trend={{ label: 'Vacant Tables', value: `${vacantTables} available`, positive: vacantTables > 0 }}
        />

        <MetricCard
          title="Active Queue"
          value={`${queueLen} Waiting`}
          subtitle="Order & Counter Zone"
          icon={Users}
          color={queueLen > 3 ? 'rose' : queueLen > 0 ? 'amber' : 'blue'}
          trend={{ label: 'Service Point', value: '1 Active Counter', positive: true }}
        />

        <MetricCard
          title="Avg Queue Wait"
          value={`${avgWait.toFixed(1)}s`}
          subtitle="Completed waiting duration"
          icon={Clock}
          color="purple"
          trend={{ label: 'Throughput', value: 'Normal Pace', positive: true }}
        />

        <MetricCard
          title="Net In Building"
          value={`${netFootfall}`}
          subtitle="Entrance tripwire net count"
          icon={DoorOpen}
          color="emerald"
          trend={{ label: 'Directional', value: 'Inflow Monitored', positive: true }}
        />
      </div>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Occupancy Trend Chart */}
        <div className="lg:col-span-2 rounded-2xl bg-slate-950 border border-slate-800 p-5 shadow-sm">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <TrendingUp className="h-4 w-4 text-blue-400" />
                Occupancy Dynamics (% Seated)
              </h3>
              <p className="text-[11px] text-slate-400">Snapshot rolling intervals from SQLite event log</p>
            </div>
            <span className="text-[11px] font-mono text-slate-500">Live 30s Snapshots</span>
          </div>

          <div className="h-64 w-full">
            {chartData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <defs>
                    <linearGradient id="occGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.4} />
                      <stop offset="95%" stopColor="#3b82f6" stopOpacity={0.0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="time" stroke="#64748b" fontSize={10} tickLine={false} />
                  <YAxis stroke="#64748b" fontSize={10} domain={[0, 100]} tickLine={false} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '11px' }}
                    labelStyle={{ color: '#94a3b8' }}
                  />
                  <Area type="monotone" dataKey="occupancy" stroke="#3b82f6" strokeWidth={2} fill="url(#occGrad)" name="Occupancy %" />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                Awaiting snapshot collection... Run video inference with --db to log snapshots.
              </div>
            )}
          </div>
        </div>

        {/* Table Turnover / Utilization Bar Chart */}
        <div className="rounded-2xl bg-slate-950 border border-slate-800 p-5 shadow-sm">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <Activity className="h-4 w-4 text-purple-400" />
                Table State Turnover
              </h3>
              <p className="text-[11px] text-slate-400">Transition frequencies per table</p>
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
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '11px' }}
                  />
                  <Bar dataKey="transitions" fill="#8b5cf6" radius={[4, 4, 0, 0]} name="State Changes" />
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
      <div className="rounded-2xl bg-slate-950 border border-slate-800 p-5 shadow-sm">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="text-sm font-semibold text-white">Latest State Transitions</h3>
            <p className="text-[11px] text-slate-400">Audited operational events from SQLite database</p>
          </div>
          <span className="text-xs text-slate-500 font-mono">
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
                  <tr key={ev.id} className="hover:bg-slate-900/40">
                    <td className="py-2.5 font-medium text-white">{ev.table_id.toUpperCase()}</td>
                    <td className="py-2.5">
                      <span className="text-slate-400">{ev.previous_state}</span>
                      <span className="text-slate-600 mx-1.5">→</span>
                      <span className={`font-semibold ${
                        ev.current_state === 'OCCUPIED' ? 'text-rose-400' :
                        ev.current_state === 'WAITING_FOR_FOOD' ? 'text-amber-400' :
                        ev.current_state === 'DINING' ? 'text-sky-400' : 'text-emerald-400'
                      }`}>
                        {ev.current_state}
                      </span>
                    </td>
                    <td className="py-2.5 text-slate-300">{ev.occupant_count} Seated</td>
                    <td className="py-2.5">
                      {ev.tableware_detected ? (
                        <span className="text-amber-400">Detected [🍽️]</span>
                      ) : (
                        <span className="text-slate-500">None</span>
                      )}
                    </td>
                    <td className="py-2.5 text-right font-mono text-slate-400">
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
