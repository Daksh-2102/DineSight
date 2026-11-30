import React, { useState } from 'react';
import { analyticsService } from '../services/analyticsService';
import { queueService } from '../services/queueService';
import { usePolling } from '../hooks/usePolling';
import { MetricCard } from '../components/common/MetricCard';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { 
  BarChart3, 
  TrendingUp, 
  Clock, 
  RotateCcw, 
  Calendar,
  Layers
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
  Legend 
} from 'recharts';

export function Analytics() {
  const [snapshotLimit, setSnapshotLimit] = useState(50);

  const { data: occupancyResp, error: occError } = usePolling(
    () => analyticsService.getOccupancyHistory(snapshotLimit, 0),
    10000
  );

  const { data: utilizationResp } = usePolling(
    analyticsService.getTableUtilization,
    10000
  );

  const { data: queueStats } = usePolling(
    queueService.getQueueStatistics,
    10000
  );

  // Parse time series for Recharts
  const timeSeriesData = (occupancyResp?.items || [])
    .slice()
    .reverse()
    .map((item) => ({
      time: new Date(item.recorded_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
      occupancy: Math.round(item.occupancy_percentage),
      queue: item.queue_length,
      occupied: item.occupied_tables,
      vacant: item.vacant_tables,
    }));

  // Parse turnover data for BarChart
  const turnoverData = (utilizationResp?.tables || []).map((t) => ({
    table: t.table_id.replace('table_', 'Table '),
    transitions: t.total_state_transitions,
    capacity: t.max_capacity,
  }));

  const totalSnapshots = occupancyResp?.total ?? 0;
  const avgWait = queueStats?.avg_waiting_seconds ?? 0.0;
  const maxWait = queueStats?.max_waiting_seconds ?? 0.0;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Operational Analytics</h1>
          <p className="text-xs text-slate-400 mt-1">
            Historical trend analysis, table turnover dynamics, and queue throughput evaluations
          </p>
        </div>

        {/* Snapshot Filter */}
        <div className="flex items-center gap-2 bg-slate-950 p-1.5 rounded-xl border border-slate-800 text-xs">
          <Calendar className="h-3.5 w-3.5 text-slate-400 ml-1.5" />
          <span className="text-slate-400">Range:</span>
          {[20, 50, 100].map((limit) => (
            <button
              key={limit}
              onClick={() => setSnapshotLimit(limit)}
              className={`px-2.5 py-1 rounded-lg font-medium transition-colors ${
                snapshotLimit === limit
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              {limit} Snapshots
            </button>
          ))}
        </div>
      </div>

      {occError && <ErrorBanner message={occError.message} />}

      {/* KPI Metrics */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <MetricCard
          title="Snapshots Captured"
          value={totalSnapshots}
          subtitle="30s periodic database records"
          icon={Layers}
          color="blue"
        />

        <MetricCard
          title="Average Waiting Time"
          value={`${avgWait.toFixed(1)}s`}
          subtitle="Customer queue duration"
          icon={Clock}
          color="purple"
        />

        <MetricCard
          title="Peak Waiting Time"
          value={`${maxWait.toFixed(1)}s`}
          subtitle="Maximum observed wait"
          icon={TrendingUp}
          color="amber"
        />
      </div>

      {/* Primary Chart: Longitudinal Occupancy Trend */}
      <div className="rounded-2xl bg-slate-950 border border-slate-800 p-5 shadow-sm">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <TrendingUp className="h-4 w-4 text-blue-400" />
              Restaurant Occupancy Percentage Over Time
            </h3>
            <p className="text-[11px] text-slate-400">Visualizing operational capacity trends across recording intervals</p>
          </div>
          <span className="text-xs font-mono text-slate-500">Source: SQLite occupancy_snapshots</span>
        </div>

        <div className="h-72 w-full">
          {timeSeriesData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={timeSeriesData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <defs>
                  <linearGradient id="occAreaGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.4} />
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0.0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="time" stroke="#64748b" fontSize={10} tickLine={false} />
                <YAxis stroke="#64748b" fontSize={10} domain={[0, 100]} tickLine={false} unit="%" />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '11px' }}
                />
                <Area type="monotone" dataKey="occupancy" stroke="#3b82f6" strokeWidth={2} fill="url(#occAreaGrad)" name="Occupancy %" />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-full flex items-center justify-center text-xs text-slate-500">
              No historical occupancy data recorded yet.
            </div>
          )}
        </div>
      </div>

      {/* Secondary Chart: Table Turnover Comparison */}
      <div className="rounded-2xl bg-slate-950 border border-slate-800 p-5 shadow-sm">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <RotateCcw className="h-4 w-4 text-purple-400" />
              Table Turnover Rate (Cumulative State Transitions)
            </h3>
            <p className="text-[11px] text-slate-400">Total dining state transitions recorded per physical table</p>
          </div>
        </div>

        <div className="h-64 w-full">
          {turnoverData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={turnoverData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="table" stroke="#64748b" fontSize={10} tickLine={false} />
                <YAxis stroke="#64748b" fontSize={10} allowDecimals={false} tickLine={false} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '11px' }}
                />
                <Bar dataKey="transitions" fill="#8b5cf6" radius={[4, 4, 0, 0]} name="State Transitions" />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-full flex items-center justify-center text-xs text-slate-500">
              No table turnover records available.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
