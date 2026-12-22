import React, { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { supervisorService } from '../services/supervisorService';
import { intelligenceService } from '../services/intelligenceService';
import { MetricCard } from '../components/common/MetricCard';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { VideoSearch } from './VideoSearch';
import { Incidents } from './Incidents';
import { RestaurantIntelligence } from './RestaurantIntelligence';
import {
  Clock,
  Film,
  Play,
  Sparkles,
  Cpu,
  RefreshCw,
  ShieldCheck,
  ChevronDown,
  ChevronUp,
  Search,
  AlertTriangle,
} from 'lucide-react';

const CATEGORY_OPTIONS = [
  'CUSTOMER_ENTERED',
  'CUSTOMER_SEATED',
  'STAFF_APPROACHED_TABLE',
  'CUSTOMER_LEFT',
  'SERVICE_DELIVERY_ACTIVITY',
  'CUSTOMER_WAITING_ASSISTANCE',
  'UNUSUAL_INTERACTION',
  'BEHAVIOR_SUMMARY',
];

function CategoryBadge({ type }) {
  const styles = {
    CUSTOMER_ENTERED: 'bg-sky-500/15 text-sky-300 ring-sky-500/30',
    CUSTOMER_SEATED: 'bg-emerald-500/15 text-emerald-300 ring-emerald-500/30',
    STAFF_APPROACHED_TABLE: 'bg-amber-500/15 text-amber-300 ring-amber-500/30',
    CUSTOMER_LEFT: 'bg-indigo-500/15 text-indigo-300 ring-indigo-500/30',
    CUSTOMER_WAITING_ASSISTANCE: 'bg-orange-500/15 text-orange-300 ring-orange-500/30',
    SERVICE_DELIVERY_ACTIVITY: 'bg-teal-500/15 text-teal-300 ring-teal-500/30',
    UNUSUAL_INTERACTION: 'bg-rose-500/15 text-rose-300 ring-rose-500/30',
  };
  return (
    <span
      className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold ring-1 ${
        styles[type] || 'bg-slate-700/40 text-slate-300 ring-slate-600'
      }`}
    >
      {type}
    </span>
  );
}

export function EventIntelligence() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [hubTab, setHubTab] = useState(searchParams.get('tab') || 'behavior');
  const [events, setEvents] = useState([]);
  const [videos, setVideos] = useState([]);
  const [selectedVideo, setSelectedVideo] = useState(searchParams.get('video') || 'inc_georgia_wing_fight');
  const [categoryFilter, setCategoryFilter] = useState('');
  const [expandedEvidence, setExpandedEvidence] = useState({});
  const [selectedEvent, setSelectedEvent] = useState(null);
  const [clipUrl, setClipUrl] = useState(null);
  const [clipMeta, setClipMeta] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzingBeh, setAnalyzingBeh] = useState(false);
  const [useLocalVlm, setUseLocalVlm] = useState(true);
  const [behResult, setBehResult] = useState(null);
  const [loading, setLoading] = useState(true);
  const [statusMsg, setStatusMsg] = useState(null);
  const [error, setError] = useState(null);

  const loadEvents = async (cat = categoryFilter) => {
    setLoading(true);
    setError(null);
    try {
      const [evRes, supCatRes, intCatRes] = await Promise.all([
        supervisorService.getEvents({ event_type: cat || undefined, limit: 80 }),
        supervisorService.getSupervisorVideos().catch(() => ({ videos: [] })),
        intelligenceService.getVideos().catch(() => ({ videos: [] })),
      ]);
      setEvents(evRes?.events || []);
      const supList = supCatRes?.videos || [];
      const fallbackList = (intCatRes?.videos || []).filter((v) => v.exists);
      const avail = supList.length ? supList : fallbackList;
      setVideos(avail);
      const qVid = searchParams.get('video');
      if (qVid && avail.find((v) => v.video_id === qVid)) {
        setSelectedVideo(qVid);
      } else if (avail.length && !avail.find((v) => v.video_id === selectedVideo)) {
        setSelectedVideo(avail[0].video_id);
      }
    } catch (err) {
      setError(err.message || 'Failed to load Event Intelligence timeline.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadEvents('');
    return () => {
      if (clipUrl) URL.revokeObjectURL(clipUrl);
    };
  }, []);

  const handleAnalyzeVideo = async () => {
    setAnalyzing(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await supervisorService.analyzeVideo(
        selectedVideo,
        `cam_${selectedVideo}`,
        120
      );
      setStatusMsg(
        `Processed ${res.processed_frames} frames on ${selectedVideo}: emitted ${res.events_emitted} structured events and ${res.clips_saved} deduplicated clips in ${res.elapsed_sec}s.`
      );
      await loadEvents(categoryFilter);
    } catch (err) {
      setError(err.message || 'Event extraction failed.');
    } finally {
      setAnalyzing(false);
    }
  };

  const handleAnalyzeBehaviorVlm = async () => {
    setAnalyzingBeh(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await supervisorService.analyzeBehaviorAndVlm(
        selectedVideo,
        `cam_${selectedVideo}`,
        useLocalVlm,
        18
      );
      setBehResult(res);
      setStatusMsg(
        `Body-language & VLM analysis complete for ${selectedVideo} (${res.behavior_insights?.sampled_frames || 0} frames, VLM=${res.vlm_insight?.status}).`
      );
      await loadEvents(categoryFilter);
    } catch (err) {
      setError(err.message || 'Behavior & VLM analysis failed.');
    } finally {
      setAnalyzingBeh(false);
    }
  };

  const handlePlayEventClip = async (ev) => {
    setSelectedEvent(ev);
    if (!ev.clip_id) {
      if (clipUrl) URL.revokeObjectURL(clipUrl);
      setClipUrl(null);
      setClipMeta(null);
      return;
    }
    setError(null);
    try {
      if (clipUrl) URL.revokeObjectURL(clipUrl);
      const [url, meta] = await Promise.all([
        supervisorService.fetchAuthenticatedClipBlobUrl(ev.clip_id),
        supervisorService.getClipMetadata(ev.clip_id).catch(() => null),
      ]);
      setClipUrl(url);
      setClipMeta(meta);
    } catch (err) {
      setError(err.message || 'Unable to load authenticated clip.');
    }
  };

  const handleTriggerVlm = async (ev) => {
    setError(null);
    try {
      const res = await supervisorService.triggerEventVlm(ev.event_id);
      setStatusMsg(
        `VLM task status for ${ev.event_id}: ${res.vlm_status} (exploratory, never modifies rule evidence).`
      );
      await loadEvents(categoryFilter);
    } catch (err) {
      setError(err.message || 'VLM trigger failed.');
    }
  };

  const toggleEvidence = (id) => {
    setExpandedEvidence((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const uniqueClips = new Set(events.map((e) => e.clip_id).filter(Boolean)).size;
  const vlmDescribed = events.filter((e) => Boolean(e.vlm_description)).length;

  return (
    <div className="space-y-6">
      {/* Unified Point 1 Header & Runner */}
      <div className="ds-card p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <h1 className="text-lg font-bold tracking-tight flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-purple-400" />
            Point 1: Behavior, Fight Detection &amp; VLM Insights
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            One unified hub for 17-keypoint posture analysis, fighting/unusual event spikes, natural-language search, incident confirmation &amp; local SmolVLM descriptions
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={selectedVideo}
            onChange={(e) => setSelectedVideo(e.target.value)}
            className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-xs"
          >
            {videos.map((v) => (
              <option key={v.video_id} value={v.video_id}>
                {v.video_id} ({v.filename}){v.category === 'incident_upload' ? ' [Incident Upload]' : ''}
              </option>
            ))}
          </select>
          <label className="flex items-center gap-1.5 text-[11px] text-slate-300 px-2.5 py-2 rounded-xl bg-slate-900/70 border border-slate-800 cursor-pointer">
            <input
              type="checkbox"
              checked={useLocalVlm}
              onChange={(e) => setUseLocalVlm(e.target.checked)}
              className="rounded border-slate-600 text-purple-500"
            />
            Local SmolVLM Scene Description
          </label>
          <button
            onClick={handleAnalyzeBehaviorVlm}
            disabled={analyzingBeh || analyzing}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-purple-600 hover:bg-purple-500 disabled:opacity-50 text-xs font-semibold text-white"
          >
            {analyzingBeh ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
            {analyzingBeh ? 'Analyzing Pose & VLM...' : 'Analyze Behavior & VLM'}
          </button>
          <button
            onClick={handleAnalyzeVideo}
            disabled={analyzing || analyzingBeh}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-xs font-semibold text-white"
          >
            {analyzing ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Cpu className="h-3.5 w-3.5" />}
            {analyzing ? 'Extracting Events...' : 'Run Event Engine'}
          </button>
          <button
            onClick={() => loadEvents(categoryFilter)}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-medium"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={() => loadEvents(categoryFilter)} />}
      {statusMsg && (
        <div className="rounded-xl bg-blue-500/10 border border-blue-500/30 p-3 text-xs text-blue-200">
          {statusMsg}
        </div>
      )}

      {/* Point 1 Sub-Navigation Tabs */}
      <div className="flex flex-wrap items-center gap-2 border-b border-slate-800/80 pb-3">
        {[
          { id: 'behavior', label: 'Behavior, Fights & VLM Timeline', icon: Sparkles },
          { id: 'search', label: 'Natural-Language Video Search', icon: Search },
          { id: 'incidents_scene', label: 'Verify Incidents & Scene Classifier', icon: AlertTriangle },
        ].map((tab) => {
          const Icon = tab.icon;
          const active = hubTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => {
                setHubTab(tab.id);
                setSearchParams(tab.id === 'behavior' ? {} : { tab: tab.id });
              }}
              className={`inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
                active
                  ? 'bg-purple-600 text-white shadow-sm'
                  : 'bg-slate-900/70 text-slate-300 hover:bg-slate-800 border border-slate-800'
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {hubTab === 'search' && <VideoSearch />}

      {hubTab === 'incidents_scene' && (
        <div className="space-y-8">
          <Incidents />
          <RestaurantIntelligence />
        </div>
      )}

      {hubTab === 'behavior' && (
      <>

      {/* Behavior, Body Language & VLM Operational Insights Panel */}
      {behResult && (
        <div className="ds-card p-5 space-y-4 border border-purple-500/30">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
            <h2 className="text-sm font-bold flex items-center gap-2 text-purple-300">
              <Sparkles className="h-4 w-4" />
              Body Language, Behaviour &amp; VLM Operational Insights ({behResult.video_id})
            </h2>
            <span
              className={`px-2.5 py-0.5 rounded-full text-[10px] font-bold uppercase ${
                behResult.behavior_insights?.unusual_activity_flagged
                  ? 'bg-rose-500/20 text-rose-300 ring-1 ring-rose-500/40'
                  : 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30'
              }`}
            >
              {behResult.behavior_insights?.unusual_activity_flagged
                ? `Unusual / Altercation Flagged (${behResult.behavior_insights?.altercation_candidates_count} spikes)`
                : 'Normal Dining & Service Activity'}
            </span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
            <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-3.5 space-y-2">
              <div className="text-[10px] font-bold uppercase text-blue-400">
                17-Keypoint Pose &amp; Body Language Summary (YOLOv8n-Pose)
              </div>
              <p className="text-slate-200">{behResult.behavior_insights?.operational_insight}</p>
              <div className="grid grid-cols-3 gap-2 pt-1 text-center font-mono">
                {Object.entries(behResult.behavior_insights?.posture_distribution || {}).map(([k, v]) => (
                  <div key={k} className="rounded-lg bg-slate-950 p-2 border border-slate-800/80">
                    <div className="text-[10px] text-slate-400">{k}</div>
                    <div className="text-sm font-bold text-white">{v}</div>
                  </div>
                ))}
              </div>
              <div className="flex flex-wrap gap-1.5 pt-1">
                {(behResult.behavior_insights?.top_body_language_cues || []).map((c) => (
                  <span key={c.cue} className="px-2 py-0.5 rounded bg-slate-800 text-[10px] font-mono text-amber-300">
                    {c.cue}: {c.count}
                  </span>
                ))}
              </div>
            </div>

            <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-3.5 space-y-2">
              <div className="text-[10px] font-bold uppercase text-purple-300">
                VLM Scene &amp; Behaviour Description ({behResult.vlm_insight?.model_name || 'Local VLM'})
              </div>
              {behResult.vlm_insight?.description ? (
                <p className="text-slate-200 leading-relaxed">{behResult.vlm_insight.description}</p>
              ) : (
                <p className="text-slate-400 italic">
                  Status: {behResult.vlm_insight?.status}
                  {behResult.vlm_insight?.error ? ` — ${behResult.vlm_insight.error}` : ''}
                </p>
              )}
              <div className="text-[10px] font-mono text-slate-500">
                Latency: {behResult.vlm_insight?.latency_ms}ms | Conf: {behResult.vlm_insight?.confidence ?? 'N/A'} | Incidents Created: {behResult.incidents_created}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard title="Structured Events" value={events.length} subtitle="Chronological operational log" icon={Clock} />
        <MetricCard title="Linked Video Clips" value={uniqueClips} subtitle="Deduplicated w/ SHA-256" icon={Film} />
        <MetricCard title="Rule Engine Version" value="temporal_rules_v1.2" subtitle="Deterministic evidence" icon={ShieldCheck} />
        <MetricCard title="VLM Descriptions" value={vlmDescribed} subtitle="Optional async (off by default)" icon={Sparkles} />
      </div>

      {/* Category Filter Bar */}
      <div className="ds-card p-3.5 flex flex-wrap items-center gap-2 text-xs">
        <span className="text-slate-400 font-semibold mr-1">Filter Category:</span>
        <button
          onClick={() => {
            setCategoryFilter('');
            loadEvents('');
          }}
          className={`px-3 py-1 rounded-full text-[11px] font-semibold ${
            categoryFilter === '' ? 'bg-blue-600 text-white' : 'bg-slate-800 text-slate-300'
          }`}
        >
          All
        </button>
        {CATEGORY_OPTIONS.map((cat) => (
          <button
            key={cat}
            onClick={() => {
              setCategoryFilter(cat);
              loadEvents(cat);
            }}
            className={`px-3 py-1 rounded-full text-[11px] font-mono ${
              categoryFilter === cat ? 'bg-blue-600 text-white' : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
            }`}
          >
            {cat}
          </button>
        ))}
      </div>

      {/* Split View: Clip Inspector + Deterministic vs Model-Generated Details */}
      {selectedEvent && (
        <div className="ds-card p-5 grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs font-semibold">
              <span className="flex items-center gap-2">
                <Film className="h-4 w-4 text-blue-400" />
                Event Clip Evidence ({selectedEvent.clip_id || 'No clip saved'})
              </span>
              <span className="font-mono text-[10px] text-slate-400">{selectedEvent.camera_id}</span>
            </div>
            {clipUrl ? (
              <video
                key={clipUrl}
                controls
                autoPlay
                muted
                playsInline
                preload="auto"
                src={clipUrl}
                className="w-full max-h-72 rounded-xl bg-black"
              />
            ) : (
              <div className="h-48 rounded-xl bg-slate-900 border border-slate-800 flex items-center justify-center text-xs text-slate-500">
                No clip linked or clip was purged under retention policy.
              </div>
            )}
            {clipMeta && (
              <div className="text-[10px] font-mono text-slate-400 break-all">
                SHA-256: {clipMeta.sha256_checksum} | Duration: {clipMeta.duration_sec}s | Retention: {clipMeta.retention_class}
              </div>
            )}
          </div>

          <div className="space-y-3 text-xs">
            <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-3.5 space-y-1.5">
              <div className="text-[10px] font-bold uppercase tracking-wider text-emerald-400">
                Deterministic Rule Record (Primary Truth Layer)
              </div>
              <div className="font-semibold text-slate-100">{selectedEvent.system_caption}</div>
              <div className="text-[11px] text-slate-400 font-mono">
                Method: {selectedEvent.method} | Model: {selectedEvent.model_version} | Conf: {Math.round((selectedEvent.confidence || 0) * 100)}%
              </div>
              <pre className="mt-2 p-2.5 rounded-lg bg-slate-950 text-[10px] font-mono text-slate-300 overflow-x-auto">
                {JSON.stringify(selectedEvent.evidence || {}, null, 2)}
              </pre>
            </div>

            <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-3.5 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-bold uppercase tracking-wider text-purple-300 flex items-center gap-1.5">
                  <Sparkles className="h-3.5 w-3.5" />
                  Optional Model-Generated VLM Description (Never Overwrites Rules)
                </span>
                <button
                  onClick={() => handleTriggerVlm(selectedEvent)}
                  className="px-2.5 py-1 rounded-lg bg-purple-600/20 hover:bg-purple-600/30 text-purple-300 text-[10px] font-semibold"
                >
                  Run Async VLM
                </button>
              </div>
              <div className="text-xs text-slate-300">
                {selectedEvent.vlm_description ? (
                  <p>{selectedEvent.vlm_description}</p>
                ) : (
                  <p className="text-slate-500 italic">
                    Status: {selectedEvent.vlm_status || 'disabled'} — deterministic rule record remains authoritative.
                  </p>
                )}
              </div>
              {selectedEvent.vlm_model_name && (
                <div className="text-[10px] font-mono text-slate-400">
                  VLM Model: {selectedEvent.vlm_model_name} ({selectedEvent.vlm_model_version}) | Conf:{' '}
                  {selectedEvent.vlm_confidence ?? 'N/A'}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Chronological Event Timeline */}
      <div className="ds-card p-5 space-y-3">
        <h2 className="text-sm font-semibold">Operational Event Timeline ({events.length})</h2>
        {events.length === 0 ? (
          <p className="text-xs text-slate-500 py-8 text-center">
            No temporal events recorded yet. Select a video above and click &ldquo;Run Event Engine&rdquo;.
          </p>
        ) : (
          <div className="space-y-2.5">
            {events.map((ev) => {
              const isExp = Boolean(expandedEvidence[ev.event_id]);
              return (
                <div
                  key={ev.event_id}
                  className="rounded-xl bg-slate-900/70 border border-slate-800 p-3.5 space-y-2"
                >
                  <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-2">
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <CategoryBadge type={ev.event_type} />
                        <span className="text-xs font-mono text-slate-300">{ev.camera_id}</span>
                        {ev.table_id && (
                          <span className="px-2 py-0.5 rounded bg-slate-800 text-[10px] font-mono text-blue-300">
                            Table {ev.table_id}
                          </span>
                        )}
                        {(ev.track_ids || []).map((tid) => (
                          <span key={tid} className="px-2 py-0.5 rounded bg-slate-800/80 text-[10px] font-mono text-amber-300">
                            Track {tid}
                          </span>
                        ))}
                        <span className="text-[11px] text-slate-400">
                          conf {Math.round((ev.confidence || 0) * 100)}% • {ev.method} ({ev.model_version})
                        </span>
                      </div>
                      <p className="text-xs text-slate-200">{ev.system_caption}</p>
                      <div className="text-[10px] font-mono text-slate-500">
                        Start: {ev.start_ts} {ev.end_ts && ev.end_ts !== ev.start_ts ? `| End: ${ev.end_ts}` : ''} | Duration: {ev.duration_sec}s
                      </div>
                      {ev.vlm_description && (
                        <div className="text-[11px] text-purple-300 bg-purple-500/10 border border-purple-500/20 rounded-lg px-2.5 py-1 mt-1">
                          VLM Hypothesis: {ev.vlm_description}
                        </div>
                      )}
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        onClick={() => toggleEvidence(ev.event_id)}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-[11px]"
                      >
                        Evidence
                        {isExp ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                      </button>
                      <button
                        onClick={() => handlePlayEventClip(ev)}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-blue-600/20 hover:bg-blue-600/30 text-blue-300 text-[11px] font-semibold"
                      >
                        <Play className="h-3 w-3" />
                        {ev.clip_id ? 'Inspect & Play Clip' : 'Inspect'}
                      </button>
                    </div>
                  </div>

                  {isExp && (
                    <pre className="p-2.5 rounded-lg bg-slate-950 text-[10px] font-mono text-slate-300 overflow-x-auto border border-slate-800/80">
                      {JSON.stringify(ev.evidence || {}, null, 2)}
                    </pre>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
      </>
      )}
    </div>
  );
}
