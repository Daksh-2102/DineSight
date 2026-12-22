import React, { useState, useCallback } from 'react';
import { useSystem } from '../context/SystemContext';
import { analyticsService } from '../services/analyticsService';
import { queueService } from '../services/queueService';
import { StatusBadge } from '../components/common/StatusBadge';
import { usePolling } from '../hooks/usePolling';
import { MetricCard } from '../components/common/MetricCard';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { Alerts } from './Alerts';
import { BatchEvaluation } from './BatchEvaluation';
import { RoleAnnotation } from './RoleAnnotation';
import {
  TrendingUp,
  Clock,
  RotateCcw,
  Calendar,
  Layers,
  Download,
  Flame,
  Bell,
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

export function Analytics() {
  const { activeSessionId } = useSystem();
  const [hubTab, setHubTab] = useState('reports');
  const [snapshotLimit, setSnapshotLimit] = useState(50);
  const [exporting, setExporting] = useState(false);

  const fetchOverview = useCallback(() => analyticsService.getOverview(activeSessionId), [activeSessionId]);
  const fetchOcc = useCallback(() => analyticsService.getOccupancyHistory(snapshotLimit, 0, null, null, activeSessionId), [snapshotLimit, activeSessionId]);
  const fetchUtil = useCallback(() => analyticsService.getTableUtilization(activeSessionId), [activeSessionId]);
  const fetchPeak = useCallback(() => analyticsService.getPeakHours(activeSessionId), [activeSessionId]);
  const fetchQueue = useCallback(() => queueService.getQueueStatistics(null, null, activeSessionId), [activeSessionId]);

  const { data: overview } = usePolling(fetchOverview, 10000);
  const { data: occupancyResp, error: occError } = usePolling(fetchOcc, 10000);
  const { data: utilizationResp } = usePolling(fetchUtil, 10000);
  const { data: peakHoursResp } = usePolling(fetchPeak, 15000);
  const { data: queueStats } = usePolling(fetchQueue, 10000);

  async function handleExport(period, format) {
    setExporting(true);
    try {
      await analyticsService.downloadReport(period, format, activeSessionId);
    } catch (err) {
      console.error('Export failed:', err);
    } finally {
      setExporting(false);
    }
  }

  const timeSeriesData = (occupancyResp?.items || [])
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
      vacant: item.vacant_tables,
    }));

  const tableRows = utilizationResp?.tables || [];
  const turnoverData = tableRows.map((t) => ({
    table: t.table_id.replace('table_', 'Table '),
    utilization: t.utilization_pct ?? 0,
    transitions: t.total_state_transitions,
    avgDurationSec: t.avg_occupancy_duration_sec ?? 0,
    capacity: t.max_capacity,
  }));

  const peakHoursData = peakHoursResp?.hours || [];
  const peakHourLabel = peakHoursResp?.peak_hour_label || 'N/A';

  const totalSnapshots = occupancyResp?.total ?? 0;
  const overallUtilPct = utilizationResp?.overall_utilization_pct ?? overview?.overall_utilization_pct ?? 0.0;
  const obsDuration = utilizationResp?.observed_duration_sec ?? overview?.observed_duration_sec ?? 0.0;
  const completedTurns = overview?.completed_occupancy_sessions ?? 0;
  const incompleteTurns = overview?.incomplete_occupancy_sessions ?? 0;
  const qSupported = overview?.queue_supported ?? queueStats?.available !== false;
  const avgWait = queueStats?.avg_waiting_seconds ?? 0.0;

  return (
    <div className="space-y-6">
      {/* Header + Filters + Report Export */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Analytics, Alerts &amp; Evaluation</h1>
          <p className="text-xs text-slate-400 mt-1">
            Dining room turnover charts, live SLA alerts, multi-video benchmarks, and dataset crop labeling in one place
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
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
                {limit}
              </button>
            ))}
          </div>

          {/* Export Reports */}
          <div className="flex items-center gap-2">
            <button
              onClick={() => handleExport('daily', 'csv')}
              disabled={exporting}
              className="px-3 py-2 rounded-xl bg-slate-950 hover:bg-slate-800 border border-slate-800 text-xs font-medium text-slate-200 flex items-center gap-1.5 transition-colors"
            >
              <Download className="h-3.5 w-3.5 text-emerald-400" />
              Daily CSV
            </button>
            <button
              onClick={() => handleExport('weekly', 'csv')}
              disabled={exporting}
              className="px-3 py-2 rounded-xl bg-slate-950 hover:bg-slate-800 border border-slate-800 text-xs font-medium text-slate-200 flex items-center gap-1.5 transition-colors"
            >
              <Download className="h-3.5 w-3.5 text-blue-400" />
              Weekly CSV
            </button>
            <button
              onClick={() => handleExport('all', 'json')}
              disabled={exporting}
              className="px-3 py-2 rounded-xl bg-slate-950 hover:bg-slate-800 border border-slate-800 text-xs font-medium text-slate-200 flex items-center gap-1.5 transition-colors"
            >
              <Download className="h-3.5 w-3.5 text-purple-400" />
              JSON
            </button>
          </div>
        </div>
      </div>

      {occError && <ErrorBanner message={occError.message} />}

      {/* Unified Reporting Tabs */}
      <div className="flex flex-wrap items-center gap-2 border-b border-slate-800/80 pb-3">
        {[
          { id: 'reports', label: 'Occupancy & Turnover Reports', icon: TrendingUp },
          { id: 'alerts', label: 'Operational SLA Alerts', icon: Bell },
          { id: 'evaluation', label: 'Batch Eval & Crop Labeling', icon: Layers },
        ].map((tab) => {
          const Icon = tab.icon;
          const active = hubTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setHubTab(tab.id)}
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

      {hubTab === 'alerts' && <Alerts />}

      {hubTab === 'evaluation' && (
        <div className="space-y-8">
          <BatchEvaluation />
          <RoleAnnotation />
        </div>
      )}

      {hubTab === 'reports' && (
      <>

      {/* KPI Metrics */}
      <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
        <MetricCard
          title="Session Utilization"
          value={`${overallUtilPct}%`}
          subtitle={`${obsDuration.toFixed(1)}s observed • ${totalSnapshots} snapshots`}
          icon={Layers}
          color="blue"
        />
        <MetricCard
          title="Table Turnover"
          value={`${completedTurns} Completed`}
          subtitle={`${incompleteTurns} ongoing / unclosed at video end`}
          icon={RotateCcw}
          color="emerald"
        />
        <MetricCard
          title="Peak Dining Hour"
          value={peakHourLabel}
          subtitle="Highest average occupancy (UTC)"
          icon={Flame}
          color="amber"
        />
        <MetricCard
          title="Average Queue Wait"
          value={qSupported ? `${avgWait.toFixed(1)}s` : 'Unavailable'}
          subtitle={qSupported ? 'Completed queue sessions' : 'Queue lane not visible in view'}
          icon={Clock}
          color={qSupported ? 'purple' : 'slate'}
        />
      </div>

      {/* Longitudinal Occupancy Trend */}
      <div className="ds-card p-5">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <TrendingUp className="h-4 w-4 text-blue-400" />
              Restaurant Occupancy Percentage Over Time
            </h3>
            <p className="text-[11px] text-slate-400">
              Visualizing operational capacity trends across recording intervals
            </p>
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
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '8px',
                    fontSize: '11px',
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="occupancy"
                  stroke="#3b82f6"
                  strokeWidth={2}
                  fill="url(#occAreaGrad)"
                  name="Occupancy %"
                />
              </AreaChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-full flex items-center justify-center text-xs text-slate-500">
              No historical occupancy data recorded yet.
            </div>
          )}
        </div>
      </div>

      {/* Peak Hours & Table Turnover Side by Side */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="ds-card p-5">
          <div className="mb-4">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Flame className="h-4 w-4 text-amber-400" />
              Peak Hours Utilization (By Hour UTC)
            </h3>
            <p className="text-[11px] text-slate-400">
              Hourly average occupancy % computed from persisted snapshots
            </p>
          </div>
          <div className="h-64 w-full">
            {peakHoursData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={peakHoursData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="hour_label" stroke="#64748b" fontSize={10} tickLine={false} />
                  <YAxis stroke="#64748b" fontSize={10} domain={[0, 100]} tickLine={false} unit="%" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '8px',
                      fontSize: '11px',
                    }}
                  />
                  <Bar
                    dataKey="avg_occupancy_pct"
                    fill="#f59e0b"
                    radius={[4, 4, 0, 0]}
                    name="Avg Occupancy %"
                  />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                No hourly occupancy data available yet.
              </div>
            )}
          </div>
        </div>

        <div className="ds-card p-5">
          <div className="mb-4">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <RotateCcw className="h-4 w-4 text-purple-400" />
              Per-Table Utilization (%) & Transitions
            </h3>
            <p className="text-[11px] text-slate-400">
              Time occupied (%) over observed duration and total confirmed state changes
            </p>
          </div>
          <div className="h-64 w-full">
            {turnoverData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={turnoverData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="table" stroke="#64748b" fontSize={10} tickLine={false} />
                  <YAxis stroke="#64748b" fontSize={10} allowDecimals={false} tickLine={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '8px',
                      fontSize: '11px',
                    }}
                  />
                  <Bar dataKey="utilization" fill="#38bdf8" radius={[4, 4, 0, 0]} name="Utilization %" />
                  <Bar dataKey="transitions" fill="#8b5cf6" radius={[4, 4, 0, 0]} name="Transitions" />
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

      {/* Per-Table Utilization Breakdown Table */}
      <div className="ds-card p-5">
        <div className="mb-4">
          <h3 className="text-sm font-semibold text-white">Per-Table Occupancy & Turnover Breakdown</h3>
          <p className="text-[11px] text-slate-400 mt-0.5">
            Completed average occupancy duration excludes ongoing tables with no observed vacant exit to prevent distorted averages.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="pb-3 font-medium">Table</th>
                <th className="pb-3 font-medium">Utilization %</th>
                <th className="pb-3 font-medium">Total Occupied</th>
                <th className="pb-3 font-medium">Completed Turnover</th>
                <th className="pb-3 font-medium">Avg Completed Stay</th>
                <th className="pb-3 font-medium">Ongoing Sessions</th>
                <th className="pb-3 font-medium text-right">Final State</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {tableRows.length > 0 ? (
                tableRows.map((t) => (
                  <tr key={t.table_id} className="hover:bg-slate-900/40">
                    <td className="py-3 font-semibold text-white">{t.table_name}</td>
                    <td className="py-3 font-mono font-bold text-blue-400">{(t.utilization_pct ?? 0).toFixed(1)}%</td>
                    <td className="py-3 font-mono text-slate-300">{t.total_occupied_duration_sec.toFixed(1)}s</td>
                    <td className="py-3 font-mono text-emerald-400">{t.completed_occupancy_sessions}</td>
                    <td className="py-3 font-mono text-slate-300">
                      {t.avg_completed_duration_available ? `${t.avg_occupancy_duration_sec.toFixed(1)}s` : 'N/A (Ongoing)'}
                    </td>
                    <td className="py-3 font-mono text-amber-300">{t.incomplete_occupancy_sessions ?? 0}</td>
                    <td className="py-3 text-right">
                      <StatusBadge state={t.latest_state} size="sm" />
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-slate-500">
                    No table utilization metrics recorded for this session yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
      </>
      )}
    </div>
  );
}
