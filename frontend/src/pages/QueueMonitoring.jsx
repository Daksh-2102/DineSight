import React, { useCallback } from 'react';
import { useSystem } from '../context/SystemContext';
import { queueService } from '../services/queueService';
import { usePolling } from '../hooks/usePolling';
import { MetricCard } from '../components/common/MetricCard';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { Users, Clock, History, UserCheck, AlertCircle } from 'lucide-react';

export function QueueMonitoring() {
  const { activeSessionId } = useSystem();

  const fetchCurrent = useCallback(() => queueService.getCurrentQueue(activeSessionId), [activeSessionId]);
  const fetchStats = useCallback(() => queueService.getQueueStatistics(null, null, activeSessionId), [activeSessionId]);
  const fetchHist = useCallback(() => queueService.getQueueHistory(20, 0, activeSessionId), [activeSessionId]);

  const { data: queueLive, error: liveError } = usePolling(fetchCurrent, 2000);
  const { data: queueStats } = usePolling(fetchStats, 5000);
  const { data: queueHistory } = usePolling(fetchHist, 10000);

  const isQueueAvailable = queueLive?.available !== false && queueStats?.available !== false;
  const unavailableReason =
    queueLive?.message ||
    queueStats?.message ||
    'No dedicated waiting queue lane is visible in this camera perspective.';

  const currentLength = queueLive?.current_queue_length ?? 0;
  const counterCount = queueLive?.counter_count ?? 0;
  const longestWaitSec = queueLive?.longest_current_wait_sec ?? 0.0;
  const activeWaiters = queueLive?.active_waiters || [];

  const avgWait = queueStats?.avg_waiting_seconds ?? 0.0;
  const minWait = queueStats?.min_waiting_seconds ?? 0.0;
  const maxWait = queueStats?.max_waiting_seconds ?? 0.0;
  const totalSessions = queueStats?.total_completed_sessions ?? 0;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">Queue Monitoring</h1>
        <p className="text-xs text-slate-400 mt-1">
          Real-time service counter dwell times, queue line density, and completed waiting session history
        </p>
      </div>

      {liveError && <ErrorBanner message={liveError.message} />}

      {!isQueueAvailable && (
        <div className="rounded-2xl bg-amber-500/10 border border-amber-500/30 p-4 flex items-start gap-3 text-xs text-amber-200">
          <AlertCircle className="h-5 w-5 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold text-amber-300">
              Queue Analytics Unavailable for Active Camera Perspective ({activeSessionId || 'Current Session'})
            </p>
            <p className="mt-1 text-amber-200/80">
              {unavailableReason} Queue wait metrics are reported as Unavailable rather than zero to avoid misleading operational assumptions.
            </p>
          </div>
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          title="Current Queue Length"
          value={isQueueAvailable ? `${currentLength} Patrons` : 'Unavailable'}
          subtitle={isQueueAvailable ? 'Waiting in queue ROI polygon' : 'No calibrated queue lane'}
          icon={Users}
          color={isQueueAvailable ? (currentLength > 3 ? 'rose' : currentLength > 0 ? 'amber' : 'blue') : 'slate'}
        />

        <MetricCard
          title="At Service Counter"
          value={isQueueAvailable ? `${counterCount} Patrons` : 'Unavailable'}
          subtitle={isQueueAvailable ? 'Ordering / Service Point' : 'Service counter occluded'}
          icon={UserCheck}
          color={isQueueAvailable ? 'purple' : 'slate'}
        />

        <MetricCard
          title="Longest Active Wait"
          value={isQueueAvailable ? `${longestWaitSec.toFixed(1)}s` : 'Unavailable'}
          subtitle={isQueueAvailable ? 'Current in-memory timer' : 'Not measured'}
          icon={Clock}
          color={isQueueAvailable ? (longestWaitSec > 60 ? 'rose' : 'amber') : 'slate'}
        />

        <MetricCard
          title="Historical Avg Wait"
          value={isQueueAvailable ? `${avgWait.toFixed(1)}s` : 'Unavailable'}
          subtitle={isQueueAvailable ? `Across ${totalSessions} completed sessions` : 'Not measured'}
          icon={History}
          color={isQueueAvailable ? 'emerald' : 'slate'}
        />
      </div>

      {/* Active Waiters & Statistics Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Active Waiters Panel */}
        <div className="ds-card p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <Clock className="h-4 w-4 text-amber-400" />
                Active Queue Waiters ({activeWaiters.length})
              </h3>
              <p className="text-[11px] text-slate-400">Patrons currently standing in queue zone</p>
            </div>
            <span className="text-xs font-mono text-slate-500">Live In-Memory</span>
          </div>

          {activeWaiters.length > 0 ? (
            <div className="space-y-2">
              {activeWaiters.map((w, idx) => (
                <div
                  key={idx}
                  className="rounded-xl bg-slate-900 border border-slate-800 p-3.5 flex items-center justify-between text-xs"
                >
                  <div className="flex items-center gap-3">
                    <div className="h-8 w-8 rounded-lg bg-amber-500/10 border border-amber-500/20 flex items-center justify-center text-amber-400 font-bold font-mono">
                      #{idx + 1}
                    </div>
                    <div>
                      <p className="font-semibold text-white">Patron in Line</p>
                      <p className="text-[11px] text-slate-400">Zone: {w.zone || 'queue'}</p>
                    </div>
                  </div>

                  <div className="text-right">
                    <span className="font-mono font-bold text-amber-400 text-sm">
                      {w.elapsed_sec ? w.elapsed_sec.toFixed(1) : '0.0'}s
                    </span>
                    <p className="text-[10px] text-slate-500">Elapsed Wait</p>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="rounded-xl bg-slate-900/50 border border-slate-800/80 p-8 text-center text-xs text-slate-500">
              No patrons currently waiting in the queue.
            </div>
          )}
        </div>

        {/* Statistical Aggregates */}
        <div className="ds-card p-5 space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <History className="h-4 w-4 text-blue-400" />
              Completed Session Distribution
            </h3>
            <p className="text-[11px] text-slate-400">Calculated from SQLite queue_sessions</p>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div className="rounded-xl bg-slate-900 p-3 border border-slate-800 text-center">
              <span className="text-[11px] text-slate-400">Minimum</span>
              <p className="mt-1 text-lg font-bold font-mono text-emerald-400">{minWait.toFixed(1)}s</p>
            </div>
            <div className="rounded-xl bg-slate-900 p-3 border border-slate-800 text-center">
              <span className="text-[11px] text-slate-400">Average</span>
              <p className="mt-1 text-lg font-bold font-mono text-blue-400">{avgWait.toFixed(1)}s</p>
            </div>
            <div className="rounded-xl bg-slate-900 p-3 border border-slate-800 text-center">
              <span className="text-[11px] text-slate-400">Maximum</span>
              <p className="mt-1 text-lg font-bold font-mono text-rose-400">{maxWait.toFixed(1)}s</p>
            </div>
          </div>

          <div className="rounded-xl bg-slate-900 border border-slate-800 p-4 text-xs text-slate-400 space-y-2">
            <div className="flex justify-between">
              <span>Total Completed Sessions:</span>
              <span className="font-mono font-bold text-white">{totalSessions}</span>
            </div>
            <div className="flex justify-between">
              <span>Queue Dwell Threshold:</span>
              <span className="font-mono text-slate-300">1.5s confirmation</span>
            </div>
            <div className="flex justify-between">
              <span>Tracking Grace Period:</span>
              <span className="font-mono text-slate-300">1.0s occlusion buffer</span>
            </div>
          </div>
        </div>
      </div>

      {/* Completed Queue Sessions Table */}
      <div className="ds-card p-5">
        <h3 className="text-sm font-semibold text-white mb-3">Completed Queue Sessions History</h3>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="pb-3 font-medium">Session ID</th>
                <th className="pb-3 font-medium">Entered Queue</th>
                <th className="pb-3 font-medium">Exited Queue</th>
                <th className="pb-3 font-medium text-right">Waiting Duration</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {(queueHistory?.items || []).length > 0 ? (
                queueHistory.items.map((s) => (
                  <tr key={s.id} className="hover:bg-slate-900/40">
                    <td className="py-2.5 font-mono text-slate-400">#{s.id}</td>
                    <td className="py-2.5 text-slate-300">{new Date(s.entered_at).toLocaleTimeString()}</td>
                    <td className="py-2.5 text-slate-300">{new Date(s.exited_at).toLocaleTimeString()}</td>
                    <td className="py-2.5 text-right font-mono font-bold text-amber-400">
                      {s.waiting_duration_seconds.toFixed(1)}s
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={4} className="py-6 text-center text-slate-500">
                    No completed queue sessions recorded in database yet.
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
