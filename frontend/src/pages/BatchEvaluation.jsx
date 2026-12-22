import React, { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { intelligenceService } from '../services/intelligenceService';
import { MetricCard } from '../components/common/MetricCard';
import { ErrorBanner } from '../components/common/ErrorBanner';
import {
  Layers,
  Play,
  Download,
  CheckCircle2,
  XCircle,
  AlertTriangle,
  Cpu,
  RefreshCw,
  ArrowUpRight,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend,
} from 'recharts';

export function BatchEvaluation() {
  const [batchData, setBatchData] = useState(null);
  const [statusData, setStatusData] = useState(null);
  const [bypassGate, setBypassGate] = useState(true);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const fetchBatch = useCallback(async () => {
    try {
      const [res, st] = await Promise.all([
        intelligenceService.getBatchResults(),
        intelligenceService.getBatchStatus(),
      ]);
      setBatchData(res);
      setStatusData(st);
      setError(null);
    } catch (err) {
      setError(err.message || 'Failed to load batch evaluation results.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchBatch();
  }, [fetchBatch]);

  useEffect(() => {
    if (!statusData?.running) return undefined;
    const timer = setInterval(fetchBatch, 3000);
    return () => clearInterval(timer);
  }, [statusData?.running, fetchBatch]);

  const handleStartBatch = async () => {
    setError(null);
    try {
      await intelligenceService.startBatch(bypassGate, 60);
      await fetchBatch();
    } catch (err) {
      setError(err.message || 'Failed to start batch evaluation.');
    }
  };

  const handleExport = async (format) => {
    try {
      await intelligenceService.downloadBatchExport(format);
    } catch (err) {
      setError(err.message || `Export (${format}) failed.`);
    }
  };

  const videos = batchData?.videos || [];
  const sceneMetrics = batchData?.scene_metrics || {};
  const occMetrics = batchData?.occupancy_metrics || {};

  const roleChartData = videos
    .filter((v) => v.status === 'COMPLETED')
    .map((v) => ({
      name: v.video_id.replace('ref_cctv_', 'ref_'),
      Customers: v.tracking_and_roles?.customer_count || 0,
      Waiters: v.tracking_and_roles?.waiter_count || 0,
      Unknown: v.tracking_and_roles?.unknown_count || 0,
    }));

  return (
    <div className="space-y-6">
      {/* Header & Controls */}
      <div className="ds-card p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="h-9 w-9 rounded-xl bg-indigo-600/15 ring-1 ring-indigo-500/30 flex items-center justify-center text-indigo-400">
            <Layers className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight">Multi-Video Batch Evaluation</h1>
            <p className="text-xs text-slate-400">
              Sequential Phase 1 evaluation across dataset manifest videos with per-video verdicts &amp; exportable metrics
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer select-none px-2.5 py-2 rounded-xl bg-slate-900/70 border border-slate-800">
            <input
              type="checkbox"
              checked={bypassGate}
              onChange={(e) => setBypassGate(e.target.checked)}
              className="rounded border-slate-600 text-blue-500 focus:ring-blue-500"
            />
            Bypass Step 1 Gate (Overhead CCTV)
          </label>

          <button
            onClick={handleStartBatch}
            disabled={statusData?.running || loading}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white text-xs font-semibold shadow-lg shadow-blue-600/20"
          >
            {statusData?.running ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
            {statusData?.running ? 'Batch Running (Sequential)...' : 'Run Batch Evaluation'}
          </button>

          <button
            onClick={() => handleExport('csv')}
            disabled={!batchData?.available}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs font-medium text-slate-200"
          >
            <Download className="h-3.5 w-3.5" />
            CSV
          </button>

          <button
            onClick={() => handleExport('json')}
            disabled={!batchData?.available}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs font-medium text-slate-200"
          >
            <Download className="h-3.5 w-3.5" />
            JSON
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={fetchBatch} />}

      {/* Validation Disclaimer Banner */}
      {batchData?.available && (
        <div className="ds-card-subtle px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-2 text-amber-300">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>
              <strong>Evaluation Mode:</strong>{' '}
              <span className="font-mono">{sceneMetrics.validation_status || 'PROVISIONAL_UNVERIFIED_BASELINE_ONLY'}</span>
              {' '}(Provisional manifest comparisons only until non-restaurant clips &amp; CVAT role labels are verified.)
            </span>
          </div>
          <span className="font-mono text-[11px] text-slate-400">
            Runtime: {batchData.total_batch_time_sec}s | Hardware: {batchData.hardware?.device_used || 'CPU'}
          </span>
        </div>
      )}

      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          title="Completed Videos"
          value={batchData?.available ? `${batchData.completed_videos} / ${batchData.total_manifest_entries}` : '—'}
          subtitle={`Missing slots: ${batchData?.missing_videos ?? 0} | Errors: ${batchData?.failed_videos ?? 0}`}
          icon={CheckCircle2}
          accent="emerald"
        />
        <MetricCard
          title="Scene Macro F1"
          value={sceneMetrics.macro_f1 != null ? `${(sceneMetrics.macro_f1 * 100).toFixed(1)}%` : '—'}
          subtitle={`Provisional Acc: ${sceneMetrics.accuracy != null ? `${(sceneMetrics.accuracy * 100).toFixed(1)}%` : '—'}`}
          icon={Layers}
          accent="blue"
        />
        <MetricCard
          title="Occupancy Macro F1"
          value={occMetrics.macro_f1 != null ? `${(occMetrics.macro_f1 * 100).toFixed(1)}%` : '—'}
          subtitle={`Evaluated: ${occMetrics.sample_count ?? 0} restaurant clips`}
          icon={AlertTriangle}
          accent="amber"
        />
        <MetricCard
          title="Execution Hardware"
          value={batchData?.hardware?.device_used || 'CPU'}
          subtitle={`imgsz=${batchData?.imgsz ?? 640} | Sequential worker`}
          icon={Cpu}
          accent="slate"
        />
      </div>

      {/* Role Counts Chart + Scene Confusion Matrix */}
      {batchData?.available && (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
          <div className="xl:col-span-7 ds-card p-5 space-y-3">
            <h2 className="text-sm font-semibold">Detected Role Distribution Across Evaluated Videos</h2>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={roleChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#94a3b8' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#94a3b8' }} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }}
                  />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="Customers" fill="#10b981" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Waiters" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Unknown" fill="#64748b" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="xl:col-span-5 ds-card p-5 space-y-4">
            <h2 className="text-sm font-semibold">Step 1 Scene Confusion Matrix (Provisional)</h2>
            {sceneMetrics.confusion_matrix ? (
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-center border border-slate-800 rounded-xl">
                  <thead className="bg-slate-900/90 text-slate-400">
                    <tr>
                      <th className="p-2 text-left">True \ Pred</th>
                      {(sceneMetrics.labels_order || []).map((lbl) => (
                        <th key={lbl} className="p-2 font-mono text-[10px]">{lbl}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {sceneMetrics.confusion_matrix.map((row, idx) => (
                      <tr key={sceneMetrics.labels_order[idx]}>
                        <td className="p-2 text-left font-mono text-[10px] text-slate-300">
                          {sceneMetrics.labels_order[idx]}
                        </td>
                        {row.map((val, cIdx) => (
                          <td
                            key={cIdx}
                            className={`p-2 font-mono font-semibold ${
                              idx === cIdx && val > 0 ? 'text-emerald-400 bg-emerald-500/10' : 'text-slate-300'
                            }`}
                          >
                            {val}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-xs text-slate-400">No scene metrics recorded yet.</p>
            )}
          </div>
        </div>
      )}

      {/* Full Per-Video Batch Table */}
      <div className="ds-card p-5 space-y-3">
        <h2 className="text-sm font-semibold">All Manifest Videos ({videos.length})</h2>
        <div className="overflow-x-auto border border-slate-800 rounded-xl">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-900/90 text-slate-400">
              <tr>
                <th className="px-3 py-2.5">Video ID</th>
                <th className="px-3 py-2.5">Split</th>
                <th className="px-3 py-2.5">Status</th>
                <th className="px-3 py-2.5">GT Scene</th>
                <th className="px-3 py-2.5">Pred Scene</th>
                <th className="px-3 py-2.5">GT Occ</th>
                <th className="px-3 py-2.5">Pred Occ</th>
                <th className="px-3 py-2.5">Roles (C/W/M/U)</th>
                <th className="px-3 py-2.5">FPS / Time</th>
                <th className="px-3 py-2.5">Inspect</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {videos.map((v) => {
                const sc = v.scene_classification || {};
                const oc = v.occupancy_classification || {};
                const tr = v.tracking_and_roles || {};
                const okScene = v.scene_match_provisional;
                return (
                  <tr key={v.video_id} className="hover:bg-slate-900/40">
                    <td className="px-3 py-2.5 font-mono font-medium">{v.video_id}</td>
                    <td className="px-3 py-2.5 font-mono text-slate-400">{v.split}</td>
                    <td className="px-3 py-2.5">
                      {v.status === 'COMPLETED' ? (
                        <span className="inline-flex items-center gap-1 text-emerald-400 font-medium">
                          <CheckCircle2 className="h-3.5 w-3.5" /> COMPLETED
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-amber-400 font-medium" title={v.error || ''}>
                          <XCircle className="h-3.5 w-3.5" /> {v.status}
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px] text-slate-400">{v.ground_truth_scene || '—'}</td>
                    <td className="px-3 py-2.5 font-mono text-[11px]">
                      <span className={okScene === true ? 'text-emerald-400' : okScene === false ? 'text-amber-400' : ''}>
                        {sc.label || '—'}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px] text-slate-400">{v.ground_truth_occupancy || '—'}</td>
                    <td className="px-3 py-2.5 font-mono text-[11px]">{oc.label || '—'}</td>
                    <td className="px-3 py-2.5 font-mono text-[11px]">
                      {v.status === 'COMPLETED'
                        ? `${tr.customer_count ?? 0}/${tr.waiter_count ?? 0}/${tr.manager_count ?? 0}/${tr.unknown_count ?? 0}`
                        : '—'}
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px] text-slate-400">
                      {v.status === 'COMPLETED'
                        ? `${tr.processing_fps ?? 0} fps / ${v.total_processing_time_sec}s`
                        : v.error ? 'Missing / Failed' : '—'}
                    </td>
                    <td className="px-3 py-2.5">
                      {v.status === 'COMPLETED' ? (
                        <Link
                          to={`/intelligence?video=${encodeURIComponent(v.video_id)}`}
                          className="inline-flex items-center gap-1 text-blue-400 hover:text-blue-300 font-medium"
                        >
                          View <ArrowUpRight className="h-3 w-3" />
                        </Link>
                      ) : (
                        <span className="text-[11px] text-slate-500">Awaiting MP4</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
