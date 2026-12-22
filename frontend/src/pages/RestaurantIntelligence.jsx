import React, { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { intelligenceService } from '../services/intelligenceService';
import { MetricCard } from '../components/common/MetricCard';
import { ErrorBanner } from '../components/common/ErrorBanner';
import {
  BrainCircuit,
  Play,
  Download,
  Users,
  UserCheck,
  Shield,
  HelpCircle,
  Cpu,
  Video,
  CheckCircle2,
  AlertTriangle,
  RefreshCw,
} from 'lucide-react';

function LabelPill({ value }) {
  if (!value) return <span className="text-xs text-slate-500">—</span>;
  const styles = {
    RESTAURANT: 'bg-emerald-500/15 text-emerald-300 ring-emerald-500/30',
    NON_EMPTY: 'bg-emerald-500/15 text-emerald-300 ring-emerald-500/30',
    EMPTY: 'bg-sky-500/15 text-sky-300 ring-sky-500/30',
    NON_RESTAURANT: 'bg-amber-500/15 text-amber-300 ring-amber-500/30',
    UNCERTAIN: 'bg-slate-500/20 text-slate-300 ring-slate-500/30',
    NOT_APPLICABLE: 'bg-slate-800/70 text-slate-400 ring-slate-700',
    CUSTOMER: 'bg-emerald-500/15 text-emerald-300 ring-emerald-500/30',
    WAITER: 'bg-amber-500/15 text-amber-300 ring-amber-500/30',
    MANAGER: 'bg-cyan-500/15 text-cyan-300 ring-cyan-500/30',
    UNKNOWN: 'bg-slate-600/20 text-slate-300 ring-slate-500/30',
  };
  return (
    <span
      className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-[11px] font-semibold ring-1 ${
        styles[value] || 'bg-slate-700/40 text-slate-300 ring-slate-600'
      }`}
    >
      {value}
    </span>
  );
}

export function RestaurantIntelligence() {
  const [searchParams] = useSearchParams();
  const initialVideo = searchParams.get('video') || 'ccvt8';

  const [videos, setVideos] = useState([]);
  const [selectedId, setSelectedId] = useState(initialVideo);
  const [bypassGate, setBypassGate] = useState(true);
  const [result, setResult] = useState(null);
  const [running, setRunning] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [streamNonce, setStreamNonce] = useState(() => Date.now());

  const loadCatalogAndResult = async (vidToLoad) => {
    setLoading(true);
    setError(null);
    try {
      const cat = await intelligenceService.getVideos();
      const list = cat?.videos || [];
      setVideos(list);
      const validIds = new Set(list.filter((v) => v.exists).map((v) => v.video_id));
      const targetId = validIds.has(vidToLoad)
        ? vidToLoad
        : (list.find((v) => v.exists)?.video_id || vidToLoad);
      setSelectedId(targetId);

      try {
        const res = await intelligenceService.getResultByVideo(targetId);
        setResult(res);
      } catch {
        setResult(null);
      }
    } catch (err) {
      setError(err.message || 'Failed to load intelligence catalog.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadCatalogAndResult(initialVideo);
  }, [initialVideo]);

  const handleVideoChange = async (vid) => {
    setSelectedId(vid);
    setError(null);
    setStreamNonce(Date.now());
    try {
      const res = await intelligenceService.getResultByVideo(vid);
      setResult(res);
    } catch {
      setResult(null);
    }
  };

  const handleClassify = async () => {
    if (!selectedId) return;
    setRunning(true);
    setError(null);
    try {
      const res = await intelligenceService.classifyVideo(selectedId, bypassGate, 60);
      setResult(res);
      setStreamNonce(Date.now());
    } catch (err) {
      setError(err.message || 'Classification failed.');
    } finally {
      setRunning(false);
    }
  };

  const details = result?.details || {};
  const trackSummaries = details?.tracking_and_roles?.track_summaries || [];
  const availableVideos = videos.filter((v) => v.exists);
  const selectedMeta = videos.find((v) => v.video_id === selectedId);

  return (
    <div className="space-y-6">
      {/* Header & Controls */}
      <div className="ds-card p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <div className="h-9 w-9 rounded-xl bg-blue-600/15 ring-1 ring-blue-500/30 flex items-center justify-center text-blue-400">
              <BrainCircuit className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight">Restaurant Intelligence &amp; Scene Understanding</h1>
              <p className="text-xs text-slate-400">
                Hierarchical Phase 1 pipeline: Scene Classifier &rarr; Occupancy Check &rarr; ByteTrack Role Identification
              </p>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <select
            value={selectedId}
            onChange={(e) => handleVideoChange(e.target.value)}
            disabled={running || loading}
            className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-xs font-medium text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500/50"
          >
            {availableVideos.map((v) => (
              <option key={v.video_id} value={v.video_id}>
                {v.video_id} ({v.filename} — {v.split})
              </option>
            ))}
          </select>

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
            onClick={handleClassify}
            disabled={running || !selectedId}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white text-xs font-semibold shadow-lg shadow-blue-600/20 transition-all"
          >
            {running ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
            {running ? 'Running Inference...' : 'Run Phase 1 Analysis'}
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={() => handleVideoChange(selectedId)} />}

      {/* Provisional Label / Ground-Truth Banner */}
      {selectedMeta && (
        <div className="ds-card-subtle px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
          <div className="flex items-center gap-2 text-slate-300">
            {result?.labels_verified ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
            ) : (
              <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0" />
            )}
            <span>
              <strong>Ground Truth Status:</strong>{' '}
              {selectedMeta.labels_verified ? 'Verified' : 'Provisional Baseline (Unverified)'} | Expected Scene:{' '}
              <span className="font-mono">{selectedMeta.ground_truth_scene || 'N/A'}</span> | Expected Occupancy:{' '}
              <span className="font-mono">{selectedMeta.ground_truth_occupancy || 'N/A'}</span>
            </span>
          </div>
          {selectedMeta.resolution && (
            <span className="font-mono text-[11px] text-slate-400">
              {selectedMeta.resolution[0]}x{selectedMeta.resolution[1]} @ {selectedMeta.fps} FPS ({selectedMeta.duration_seconds}s)
            </span>
          )}
        </div>
      )}

      {/* KPI Summary Row */}
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-4">
        <div className="ds-card p-4 space-y-2">
          <span className="text-[11px] font-medium text-slate-400 uppercase tracking-wider">Scene Verdict</span>
          <div><LabelPill value={result?.scene_label} /></div>
          <p className="text-[11px] text-slate-400 font-mono">
            Conf: {result ? `${(result.scene_confidence * 100).toFixed(1)}%` : '—'}
          </p>
        </div>

        <div className="ds-card p-4 space-y-2">
          <span className="text-[11px] font-medium text-slate-400 uppercase tracking-wider">Occupancy</span>
          <div><LabelPill value={result?.occupancy_label} /></div>
          <p className="text-[11px] text-slate-400 font-mono">
            Conf: {result ? `${(result.occupancy_confidence * 100).toFixed(1)}%` : '—'}
          </p>
        </div>

        <MetricCard
          title="Customers"
          value={result ? result.customer_count : '—'}
          subtitle="Unique customer IDs"
          icon={Users}
          accent="emerald"
        />
        <MetricCard
          title="Waiters"
          value={result ? result.waiter_count : '—'}
          subtitle="Excluded from occupancy"
          icon={UserCheck}
          accent="amber"
        />
        <MetricCard
          title="Managers"
          value={result ? result.manager_count : '—'}
          subtitle="Supervisor role"
          icon={Shield}
          accent="blue"
        />
        <MetricCard
          title="Unknown Role"
          value={result ? result.unknown_count : '—'}
          subtitle="Abstained tracks"
          icon={HelpCircle}
          accent="slate"
        />
      </div>

      {/* Main Content: Annotated Stream + Telemetry / Track Table */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="xl:col-span-7 ds-card p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Video className="h-4 w-4 text-blue-400" />
              <h2 className="text-sm font-semibold">Annotated CCTV Preview (Bounding Boxes, Track IDs &amp; Roles)</h2>
            </div>
            {result?.has_annotated_video && (
              <a
                href={intelligenceService.getAnnotatedDownloadUrl(selectedId)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 transition-colors"
              >
                <Download className="h-3.5 w-3.5" />
                Download MP4
              </a>
            )}
          </div>

          <div className="aspect-video w-full rounded-xl bg-slate-950 border border-slate-800 overflow-hidden flex items-center justify-center">
            {result?.has_annotated_video ? (
              <img
                src={intelligenceService.getAnnotatedStreamUrl(selectedId, streamNonce)}
                alt={`Annotated output for ${selectedId}`}
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="text-center p-6 space-y-2">
                <p className="text-xs text-slate-400">
                  No annotated clip generated yet for <span className="font-mono text-slate-200">{selectedId}</span>.
                </p>
                <p className="text-[11px] text-slate-500">Click &ldquo;Run Phase 1 Analysis&rdquo; above to process this video.</p>
              </div>
            )}
          </div>
        </div>

        {/* Model Info, Performance & Track Breakdown */}
        <div className="xl:col-span-5 space-y-6">
          <div className="ds-card p-5 space-y-3">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-indigo-400" />
              <h2 className="text-sm font-semibold">Pipeline Telemetry &amp; Model Stack</h2>
            </div>
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="ds-card-subtle p-3">
                <div className="text-slate-400 text-[11px]">Processing FPS</div>
                <div className="font-mono font-bold text-sm mt-0.5 tabular-metrics">
                  {result ? `${result.processing_fps} FPS` : '—'}
                </div>
              </div>
              <div className="ds-card-subtle p-3">
                <div className="text-slate-400 text-[11px]">Compute Device</div>
                <div className="font-mono font-bold text-sm mt-0.5">{result?.device_name || 'CPU'}</div>
              </div>
              <div className="ds-card-subtle p-3">
                <div className="text-slate-400 text-[11px]">Tableware Mean</div>
                <div className="font-mono font-bold text-sm mt-0.5 tabular-metrics">
                  {result ? result.tableware_mean_count : '—'}
                </div>
              </div>
              <div className="ds-card-subtle p-3">
                <div className="text-slate-400 text-[11px]">Total Runtime</div>
                <div className="font-mono font-bold text-sm mt-0.5 tabular-metrics">
                  {result ? `${result.total_processing_time_sec}s` : '—'}
                </div>
              </div>
            </div>
            <div className="text-[11px] text-slate-400 space-y-1 pt-1 font-mono">
              <div>Scene Model: {result?.model_info?.scene_backbone || 'efficientnet_b0'} ({result?.model_info?.scene_mode || 'imagenet_semantic_baseline'})</div>
              <div>Detector + Tracker: {result?.model_info?.yolo_weights || 'data/models/yolov8n.pt + ByteTrack'}</div>
              <div>Role Engine: {result?.model_info?.occupancy_role_mode || 'step4_role_classifier'}</div>
            </div>
          </div>

          <div className="ds-card p-5 space-y-3">
            <h2 className="text-sm font-semibold">Tracked Individuals &amp; Role Verdicts ({trackSummaries.length})</h2>
            {trackSummaries.length === 0 ? (
              <p className="text-xs text-slate-400">
                No tracked persons evaluated in the active Step 3/4 clip (either empty dining room or skipped by Step 1 gate).
              </p>
            ) : (
              <div className="max-h-64 overflow-y-auto border border-slate-800 rounded-xl">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-900/90 text-slate-400 sticky top-0">
                    <tr>
                      <th className="px-3 py-2 font-medium">Track</th>
                      <th className="px-3 py-2 font-medium">Role</th>
                      <th className="px-3 py-2 font-medium">Role Conf</th>
                      <th className="px-3 py-2 font-medium">Det Conf</th>
                      <th className="px-3 py-2 font-medium">Consistency</th>
                      <th className="px-3 py-2 font-medium">Frames</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {trackSummaries.map((trk) => (
                      <tr key={trk.track_id} className="hover:bg-slate-900/40">
                        <td className="px-3 py-2 font-mono">#{trk.track_id}</td>
                        <td className="px-3 py-2"><LabelPill value={trk.final_role} /></td>
                        <td className="px-3 py-2 font-mono">{(trk.confidence * 100).toFixed(0)}%</td>
                        <td className="px-3 py-2 font-mono text-slate-400">
                          {trk.det_confidence ? `${(trk.det_confidence * 100).toFixed(0)}%` : '—'}
                        </td>
                        <td className="px-3 py-2 font-mono text-slate-400">
                          {trk.role_consistency != null ? `${(trk.role_consistency * 100).toFixed(0)}%` : '—'}
                        </td>
                        <td className="px-3 py-2 font-mono text-slate-400">{trk.observations}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
