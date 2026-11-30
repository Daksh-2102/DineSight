import React from 'react';
import { usePolling } from '../hooks/usePolling';
import { analyticsService } from '../services/analyticsService';
import { queueService } from '../services/queueService';
import { tableService } from '../services/tableService';
import { 
  Bell, 
  AlertTriangle, 
  CheckCircle2, 
  Info, 
  Clock, 
  Users, 
  UtensilsCrossed 
} from 'lucide-react';

export function Alerts() {
  const { data: overview } = usePolling(analyticsService.getOverview, 3000);
  const { data: queueLive } = usePolling(queueService.getCurrentQueue, 3000);
  const { data: tableStates } = usePolling(tableService.getTableStates, 3000);

  // Generate operational alerts from actual live metrics
  const alerts = [];

  const occPct = overview?.occupancy_percentage ?? 0;
  const queueLen = queueLive?.current_queue_length ?? 0;
  const longestWait = queueLive?.longest_current_wait_sec ?? 0;
  const isPipelineActive = overview?.pipeline_status === 'RUNNING';

  // Alert 1: Pipeline status
  if (!isPipelineActive) {
    alerts.push({
      id: 'pipeline-idle',
      level: 'info',
      title: 'Vision Pipeline Offline',
      message: 'Computer vision video inference is currently stopped. Displaying latest saved SQLite state.',
      timestamp: 'Active Now',
      icon: Info,
    });
  }

  // Alert 2: High Occupancy
  if (occPct >= 80) {
    alerts.push({
      id: 'high-occupancy',
      level: 'warning',
      title: 'High Dining Occupancy (>80%)',
      message: `Dining room is currently at ${occPct}% capacity. Only ${overview?.vacant_tables ?? 0} tables remain vacant.`,
      timestamp: 'Immediate Attention',
      icon: UtensilsCrossed,
    });
  }

  // Alert 3: Long Queue
  if (queueLen >= 3) {
    alerts.push({
      id: 'queue-congestion',
      level: 'warning',
      title: 'Service Counter Queue Congestion',
      message: `${queueLen} patrons waiting in line. Consider opening a secondary service point.`,
      timestamp: 'Immediate Attention',
      icon: Users,
    });
  }

  // Alert 4: Long Wait Time
  if (longestWait >= 60) {
    alerts.push({
      id: 'long-wait',
      level: 'critical',
      title: 'Prolonged Customer Wait Detected',
      message: `A patron has been waiting in the queue zone for ${longestWait.toFixed(1)} seconds.`,
      timestamp: 'Critical SLA',
      icon: Clock,
    });
  }

  // Baseline OK alert if dining room is calm
  if (alerts.length === 0) {
    alerts.push({
      id: 'all-clear',
      level: 'success',
      title: 'All Operational Parameters Normal',
      message: 'Dining room occupancy and service counter wait times are within designated SLA thresholds.',
      timestamp: 'Nominal State',
      icon: CheckCircle2,
    });
  }

  const levelStyles = {
    critical: {
      card: 'bg-rose-500/10 border-rose-500/30 text-rose-300',
      badge: 'bg-rose-500/20 text-rose-400 border border-rose-500/30',
      icon: 'text-rose-400',
    },
    warning: {
      card: 'bg-amber-500/10 border-amber-500/30 text-amber-300',
      badge: 'bg-amber-500/20 text-amber-400 border border-amber-500/30',
      icon: 'text-amber-400',
    },
    info: {
      card: 'bg-blue-500/10 border-blue-500/30 text-blue-300',
      badge: 'bg-blue-500/20 text-blue-400 border border-blue-500/30',
      icon: 'text-blue-400',
    },
    success: {
      card: 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300',
      badge: 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30',
      icon: 'text-emerald-400',
    },
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">Operational Alerts</h1>
        <p className="text-xs text-slate-400 mt-1">
          Automated rule-based notifications derived from live computer-vision and database metrics
        </p>
      </div>

      {/* Alerts Feed */}
      <div className="space-y-3">
        {alerts.map((alert) => {
          const style = levelStyles[alert.level] || levelStyles.info;
          const Icon = alert.icon;

          return (
            <div
              key={alert.id}
              className={`rounded-2xl border p-4.5 transition-all ${style.card}`}
            >
              <div className="flex items-start justify-between">
                <div className="flex items-start gap-3.5">
                  <div className={`p-2 rounded-xl bg-slate-900/60 shrink-0 ${style.icon}`}>
                    <Icon className="h-5 w-5" />
                  </div>
                  <div>
                    <h3 className="text-sm font-bold text-white">{alert.title}</h3>
                    <p className="text-xs mt-1 text-slate-300 leading-relaxed">{alert.message}</p>
                  </div>
                </div>

                <div className="text-right shrink-0">
                  <span className={`px-2.5 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider ${style.badge}`}>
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
