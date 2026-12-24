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
  ChevronLeft,
  ChevronRight,
  Search,
  AlertTriangle,
  MapPin,
  Users,
} from 'lucide-react';

const CATEGORY_META = {
  VOICE_BOX_COMMAND: {
    label: 'Voice Request',
    style: 'bg-indigo-500/15 text-indigo-300 ring-indigo-500/30',
  },
  UNUSUAL_INTERACTION: {
    label: 'Fight / Unusual',
    style: 'bg-rose-500/15 text-rose-300 ring-rose-500/30',
  },
  CUSTOMER_WAITING_ASSISTANCE: {
    label: 'Needs Help / Waiting',
    style: 'bg-orange-500/15 text-orange-300 ring-orange-500/30',
  },
  CUSTOMER_SEATED: {
    label: 'Customer Seated',
    style: 'bg-emerald-500/15 text-emerald-300 ring-emerald-500/30',
  },
  STAFF_APPROACHED_TABLE: {
    label: 'Waiter Arrived',
    style: 'bg-amber-500/15 text-amber-300 ring-amber-500/30',
  },
  SERVICE_DELIVERY_ACTIVITY: {
    label: 'Service Delivered',
    style: 'bg-teal-500/15 text-teal-300 ring-teal-500/30',
  },
  CUSTOMER_LEFT: {
    label: 'Customer Left',
    style: 'bg-sky-500/15 text-sky-300 ring-sky-500/30',
  },
  SERVICE_DESK_VISIT: {
    label: 'Counter Visit',
    style: 'bg-cyan-500/15 text-cyan-300 ring-cyan-500/30',
  },
  STAFF_AT_SERVICE_DESK: {
    label: 'Waiter at Desk',
    style: 'bg-blue-500/15 text-blue-300 ring-blue-500/30',
  },
  CUSTOMER_ENTERED: {
    label: 'Guest Entered',
    style: 'bg-sky-500/15 text-sky-300 ring-sky-500/30',
  },
  BEHAVIOR_SUMMARY: {
    label: 'Behavior Summary',
    style: 'bg-purple-500/15 text-purple-300 ring-purple-500/30',
  },
};

const CATEGORY_OPTIONS = [
  'UNUSUAL_INTERACTION',
  'VOICE_BOX_COMMAND',
  'CUSTOMER_WAITING_ASSISTANCE',
  'CUSTOMER_SEATED',
  'STAFF_APPROACHED_TABLE',
  'SERVICE_DELIVERY_ACTIVITY',
  'CUSTOMER_LEFT',
  'SERVICE_DESK_VISIT',
  'BEHAVIOR_SUMMARY',
];

function CategoryBadge({ type }) {
  const meta = CATEGORY_META[type] || {
    label: String(type || 'Event').replaceAll('_', ' ').toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase()),
    style: 'bg-slate-700/40 text-slate-300 ring-slate-600',
  };
  return (
    <span className={`px-2.5 py-1 rounded-full text-xs font-semibold ring-1 ${meta.style}`}>
      {meta.label}
    </span>
  );
}

function formatFriendlyCamera(camId) {
  if (!camId || camId === 'cam_main') return 'Main Camera';
  const cleaned = String(camId)
    .replace(/^cam_inc_/, '')
    .replace(/^cam_/, '')
    .replaceAll('_', ' ');
  return cleaned.replace(/\b\w/g, (c) => c.toUpperCase());
}

function formatFriendlyVideoName(video) {
  if (!video) return '';
  const base = String(video.video_id || video.filename || '')
    .replace(/^inc_/, '')
    .replaceAll('_', ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
  return video.category === 'incident_upload' ? `${base} (Fight / Incident)` : base;
}

function formatFriendlyTime(iso) {
  if (!iso) return 'Unknown time';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString([], {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
}

function formatReadableCaption(ev) {
  const raw = String(ev.system_caption || '').trim();
  if (!raw) return 'Operational event recorded on camera.';

  if (ev.event_type === 'VOICE_BOX_COMMAND') {
    const match = raw.match(/:\s*(.+)$/);
    const spoken = match ? match[1].trim() : raw;
    const tableLabel = ev.table_id ? `Table ${ev.table_id}` : 'A table';
    if (/\border|bring|burger|pizza|pasta|food|fries|drink|cola|coffee|tea\b/i.test(spoken)) {
      return `${tableLabel} ordered / asked: “${spoken}”`;
    }
    if (/\bbill|check|pay|receipt\b/i.test(spoken)) {
      return `${tableLabel} asked for the bill: “${spoken}”`;
    }
    if (/\bwater|napkin|refill|cutlery\b/i.test(spoken)) {
      return `${tableLabel} requested a refill: “${spoken}”`;
    }
    return `${tableLabel} voice request: “${spoken}”`;
  }

  return raw
    .replaceAll('STAFF_CANDIDATE', 'Staff')
    .replaceAll('CUSTOMER_CANDIDATE', 'Guest')
    .replace(/\bS-(\d+)\b/g, 'Waiter #$1')
    .replace(/\bC-(\d+)\b/g, 'Guest #$1')
    .replace(/\bU-(\d+)\b/g, 'Person #$1');
}

function formatReadableTracks(trackIds) {
  if (!Array.isArray(trackIds) || trackIds.length === 0) return [];
  return trackIds
    .filter((t) => !String(t).startsWith('VBOX-'))
    .map((tid) => {
      const s = String(tid);
      if (s.startsWith('S-')) return `Waiter #${s.slice(2)}`;
      if (s.startsWith('C-')) return `Guest #${s.slice(2)}`;
      if (s.startsWith('U-')) return `Person #${s.slice(2)}`;
      return `Track ${s}`;
    });
}

function buildPageNumbers(current, totalPages) {
  if (totalPages <= 7) {
    return Array.from({ length: totalPages }, (_, i) => i + 1);
  }
  const pages = new Set([1, totalPages, current - 1, current, current + 1]);
  const sorted = [...pages].filter((p) => p >= 1 && p <= totalPages).sort((a, b) => a - b);
  const out = [];
  for (let i = 0; i < sorted.length; i += 1) {
    if (i > 0 && sorted[i] - sorted[i - 1] > 1) out.push('...');
    out.push(sorted[i]);
  }
  return out;
}

export function EventIntelligence() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [hubTab, setHubTab] = useState(searchParams.get('tab') || 'behavior');
  const [events, setEvents] = useState([]);
  const [totalEvents, setTotalEvents] = useState(0);
  const [totalClipsCount, setTotalClipsCount] = useState(0);
  const [totalVlmCount, setTotalVlmCount] = useState(0);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(10);
  const [searchText, setSearchText] = useState('');
  const [appliedSearch, setAppliedSearch] = useState('');

  const [videos, setVideos] = useState([]);
  const [selectedVideo, setSelectedVideo] = useState(searchParams.get('video') || 'inc_georgia_wing_fight');
  const [categoryFilter, setCategoryFilter] = useState('');
  const [expandedEvidence, setExpandedEvidence] = useState({});
  const [selectedEvent, setSelectedEvent] = useState(null);
  const [clipUrl, setClipUrl] = useState(null);
  const [clipMeta, setClipMeta] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzingBeh, setAnalyzingBeh] = useState(false);
  const [batchVlmRunning, setBatchVlmRunning] = useState(false);
  const [useLocalVlm, setUseLocalVlm] = useState(true);
  const [behResult, setBehResult] = useState(null);
  const [loading, setLoading] = useState(true);
  const [statusMsg, setStatusMsg] = useState(null);
  const [error, setError] = useState(null);

  const loadVideos = async () => {
    try {
      const [supCatRes, intCatRes] = await Promise.all([
        supervisorService.getSupervisorVideos().catch(() => ({ videos: [] })),
        intelligenceService.getVideos().catch(() => ({ videos: [] })),
      ]);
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
    } catch {
      // Keep default video list silently
    }
  };

  const loadEvents = async (opts = {}) => {
    const cat = opts.category !== undefined ? opts.category : categoryFilter;
    const targetPage = opts.page !== undefined ? opts.page : page;
    const targetSize = opts.pageSize !== undefined ? opts.pageSize : pageSize;
    const query = opts.search !== undefined ? opts.search : appliedSearch;

    setLoading(true);
    setError(null);
    try {
      const evRes = await supervisorService.getEvents({
        event_type: cat || undefined,
        search: query || undefined,
        limit: targetSize,
        offset: (targetPage - 1) * targetSize,
      });
      const list = evRes?.events || [];
      setEvents(list);
      setTotalEvents(evRes?.total ?? list.length);
      setTotalClipsCount(evRes?.unique_clips ?? list.filter((e) => Boolean(e.clip_id)).length);
      setTotalVlmCount(evRes?.vlm_described ?? list.filter((e) => Boolean(e.vlm_description)).length);
    } catch (err) {
      setError(err.message || 'Failed to load events.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadVideos();
    return () => {
      if (clipUrl) URL.revokeObjectURL(clipUrl);
    };
  }, []);

  useEffect(() => {
    loadEvents({ page, pageSize, category: categoryFilter, search: appliedSearch });
  }, [page, pageSize, categoryFilter, appliedSearch]);

  const handleCategoryClick = (cat) => {
    setCategoryFilter(cat);
    setPage(1);
  };

  const handleSearchSubmit = (e) => {
    e.preventDefault();
    setAppliedSearch(searchText.trim());
    setPage(1);
  };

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
        `Scanned ${res.processed_frames} frames and added ${res.events_emitted} events (${res.clips_saved} clips saved) in ${res.elapsed_sec}s.`
      );
      setPage(1);
      await loadEvents({ page: 1 });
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
        `Behavior analysis finished (${res.behavior_insights?.sampled_frames || 0} frames checked, AI note status: ${res.vlm_insight?.status}).`
      );
      setPage(1);
      await loadEvents({ page: 1 });
    } catch (err) {
      setError(err.message || 'Behavior & AI analysis failed.');
    } finally {
      setAnalyzingBeh(false);
    }
  };

  const handleBatchVlm = async () => {
    setBatchVlmRunning(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await supervisorService.batchDescribeVlm(3);
      setStatusMsg(
        res.processed > 0
          ? `Added plain-English AI descriptions to ${res.processed} priority clip(s).`
          : 'All priority clips already have AI descriptions.'
      );
      await loadEvents();
    } catch (err) {
      setError(err.message || 'Batch AI description failed.');
    } finally {
      setBatchVlmRunning(false);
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
      setError(err.message || 'Unable to load video clip.');
    }
  };

  const handleTriggerVlm = async (ev) => {
    setError(null);
    try {
      const res = await supervisorService.triggerEventVlm(ev.event_id);
      setStatusMsg(`AI description queued (${res.vlm_status}). Original camera evidence is untouched.`);
      await loadEvents();
    } catch (err) {
      setError(err.message || 'AI description failed.');
    }
  };

  const toggleEvidence = (id) => {
    setExpandedEvidence((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const totalPages = Math.max(1, Math.ceil(totalEvents / pageSize));
  const startIdx = totalEvents === 0 ? 0 : (page - 1) * pageSize + 1;
  const endIdx = Math.min(totalEvents, page * pageSize);

  return (
    <div className="space-y-6">
      {/* Clean Two-Row Page Header */}
      <div className="ds-card p-6 space-y-4">
        <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-3">
          <div>
            <h1 className="text-2xl font-bold tracking-tight flex items-center gap-2.5">
              <Sparkles className="h-6 w-6 text-purple-400 shrink-0" />
              Behavior, Fights &amp; AI Insights
            </h1>
            <p className="text-sm text-slate-400 mt-1 max-w-2xl">
              Review unusual events, guest body language, waiter arrivals, and voice requests — with video clips and plain-English AI summaries.
            </p>
          </div>
          <button
            onClick={() => loadEvents()}
            disabled={loading}
            className="self-start inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-sm font-medium text-slate-200 transition-colors"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>

        {/* Neat Action Bar */}
        <div className="pt-4 border-t border-slate-800/80 flex flex-col xl:flex-row xl:items-center gap-3">
          <div className="flex flex-wrap items-center gap-3 flex-1">
            <select
              value={selectedVideo}
              onChange={(e) => setSelectedVideo(e.target.value)}
              className="bg-slate-900 border border-slate-700 rounded-xl px-3.5 py-2.5 text-sm font-medium min-w-[240px]"
            >
              {videos.map((v) => (
                <option key={v.video_id} value={v.video_id}>
                  {formatFriendlyVideoName(v)}
                </option>
              ))}
            </select>
            <label className="inline-flex items-center gap-2 text-sm text-slate-300 px-3 py-2 rounded-xl bg-slate-900/70 border border-slate-800 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={useLocalVlm}
                onChange={(e) => setUseLocalVlm(e.target.checked)}
                className="rounded border-slate-600 text-purple-500 h-4 w-4"
              />
              Include AI Scene Notes
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              onClick={handleAnalyzeBehaviorVlm}
              disabled={analyzingBeh || analyzing}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-purple-600 hover:bg-purple-500 disabled:opacity-50 text-sm font-semibold text-white shadow-sm"
            >
              {analyzingBeh ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              {analyzingBeh ? 'Analyzing...' : 'Analyze Behavior'}
            </button>
            <button
              onClick={handleAnalyzeVideo}
              disabled={analyzing || analyzingBeh}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-sm font-semibold text-white shadow-sm"
            >
              {analyzing ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Cpu className="h-4 w-4" />}
              {analyzing ? 'Extracting...' : 'Extract Events'}
            </button>
            <button
              onClick={handleBatchVlm}
              disabled={batchVlmRunning || analyzingBeh || analyzing}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-sm font-semibold text-white shadow-sm"
              title="Generates AI summaries for up to 3 important clips (safe for laptop CPU)"
            >
              <Sparkles className={`h-4 w-4 ${batchVlmRunning ? 'animate-spin' : ''}`} />
              {batchVlmRunning ? 'Describing...' : 'Describe Top 3 Clips'}
            </button>
          </div>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={() => loadEvents()} />}
      {statusMsg && (
        <div className="rounded-xl bg-blue-500/10 border border-blue-500/30 px-4 py-3 text-sm text-blue-200">
          {statusMsg}
        </div>
      )}

      {/* Sub-Navigation Tabs */}
      <div role="tablist" aria-label="Behavior and event views" className="flex flex-wrap items-center gap-2 border-b border-slate-800/80 pb-3">
        {[
          { id: 'behavior', label: 'Event Timeline & AI Notes', icon: Sparkles },
          { id: 'search', label: 'Search Videos by Words', icon: Search },
          { id: 'incidents_scene', label: 'Review Incidents & Scene Check', icon: AlertTriangle },
        ].map((tab) => {
          const Icon = tab.icon;
          const active = hubTab === tab.id;
          return (
            <button
              key={tab.id}
              role="tab"
              aria-selected={active}
              onClick={() => {
                setHubTab(tab.id);
                setSearchParams(tab.id === 'behavior' ? {} : { tab: tab.id });
              }}
              className={`inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-sm font-semibold transition-all focus:outline-none focus-visible:ring-2 focus-visible:ring-purple-500 ${
                active
                  ? 'bg-purple-600 text-white shadow-sm'
                  : 'bg-slate-900/70 text-slate-300 hover:bg-slate-800 border border-slate-800'
              }`}
            >
              <Icon className="h-4 w-4" />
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
        {/* Latest Behavior & AI Summary Card */}
        {behResult && (
          <div className="ds-card p-5 space-y-4 border border-purple-500/30">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
              <h2 className="text-base font-bold flex items-center gap-2 text-purple-300">
                <Sparkles className="h-5 w-5" />
                Latest Analysis Summary
              </h2>
              <span
                className={`px-3 py-1 rounded-full text-xs font-bold uppercase ${
                  behResult.behavior_insights?.unusual_activity_flagged
                    ? 'bg-rose-500/20 text-rose-300 ring-1 ring-rose-500/40'
                    : 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30'
                }`}
              >
                {behResult.behavior_insights?.unusual_activity_flagged
                  ? `Alert: Unusual Activity (${behResult.behavior_insights?.altercation_candidates_count} spikes)`
                  : 'Normal Activity'}
              </span>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-sm">
              <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-4 space-y-3">
                <div className="text-xs font-bold uppercase text-blue-400">
                  Body Language &amp; Posture
                </div>
                <p className="text-slate-200 leading-relaxed">{behResult.behavior_insights?.operational_insight}</p>
                <div className="grid grid-cols-3 gap-2 pt-1 text-center font-mono">
                  {Object.entries(behResult.behavior_insights?.posture_distribution || {}).map(([k, v]) => (
                    <div key={k} className="rounded-lg bg-slate-950 p-2.5 border border-slate-800/80">
                      <div className="text-xs text-slate-400">{k.replaceAll('_', ' ')}</div>
                      <div className="text-lg font-bold text-white">{v}</div>
                    </div>
                  ))}
                </div>
                <div className="flex flex-wrap gap-1.5 pt-1">
                  {behResult.behavior_insights?.needs_assistance_flagged && (
                    <span className="px-2.5 py-1 rounded-full bg-amber-500/20 border border-amber-500/40 text-xs font-semibold text-amber-300">
                      Guest raised hand ({behResult.behavior_insights?.attention_raised_hand_events}x)
                    </span>
                  )}
                  {(behResult.behavior_insights?.top_body_language_cues || []).map((c) => (
                    <span key={c.cue} className="px-2.5 py-1 rounded-full bg-slate-800 text-xs text-amber-300">
                      {c.cue.replaceAll('_', ' ')}: {c.count}
                    </span>
                  ))}
                </div>
              </div>

              <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-4 space-y-2">
                <div className="text-xs font-bold uppercase text-purple-300">
                  AI Scene Description
                </div>
                {behResult.vlm_insight?.description ? (
                  <p className="text-slate-200 leading-relaxed">{behResult.vlm_insight.description}</p>
                ) : (
                  <p className="text-slate-400 italic">
                    Status: {behResult.vlm_insight?.status}
                    {behResult.vlm_insight?.error ? ` — ${behResult.vlm_insight.error}` : ''}
                  </p>
                )}
              </div>
            </div>
          </div>
        )}

        {/* KPI Row */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <MetricCard
            title="Total Events"
            value={totalEvents}
            subtitle={categoryFilter || appliedSearch ? 'Matching current filter' : 'Across all analyzed videos'}
            icon={Clock}
            explain={{
              title: 'Total Temporal Events',
              result: totalEvents,
              basis: 'SQLite COUNT(*) of recorded events matching your current camera permissions, category filter, and search query.',
              formula: 'count(temporal_events WHERE filters match)',
              parameters: [
                { name: 'total_matching', value: totalEvents },
                { name: 'category_filter', value: categoryFilter || 'All' },
                { name: 'search_query', value: appliedSearch || 'None' },
                { name: 'page_size', value: pageSize },
                { name: 'current_page', value: `${page} / ${totalPages}` },
              ],
              rules: [
                'Paginated server-side via LIMIT / OFFSET',
                'Combines rule-based camera events, pose checks, and voice box commands',
              ],
            }}
          />
          <MetricCard
            title="With Video Clips"
            value={totalClipsCount}
            subtitle="Ready to play & verify"
            icon={Film}
            color="emerald"
            explain={{
              title: 'Events With Video Clips',
              result: totalClipsCount,
              basis: 'Subset of matching events that have a deduplicated, SHA-256 checksummed MP4 clip saved on disk.',
              formula: 'count(temporal_events WHERE clip_id IS NOT NULL)',
              parameters: [
                { name: 'events_with_clips', value: totalClipsCount },
                { name: 'total_matching', value: totalEvents },
                { name: 'clip_coverage', value: totalEvents > 0 ? `${Math.round((totalClipsCount / totalEvents) * 100)}%` : '0%' },
              ],
              rules: [
                'Clips are deduplicated per scope/event window to save laptop disk space',
                'Playback is authenticated & logged in the audit trail',
              ],
              calculation: totalEvents > 0 ? `${totalClipsCount} / ${totalEvents} = ${Math.round((totalClipsCount / totalEvents) * 100)}% linked` : '0 events',
            }}
          />
          <MetricCard
            title="AI Scene Notes"
            value={totalVlmCount}
            subtitle="Plain-English SmolVLM notes"
            icon={Sparkles}
            color="purple"
            explain={{
              title: 'AI Scene Notes (SmolVLM-256M)',
              result: totalVlmCount,
              basis: 'Matching events that have a generated natural-language scene & body-language description from local SmolVLM-256M-Instruct.',
              formula: 'count(temporal_events WHERE vlm_description IS NOT EMPTY)',
              parameters: [
                { name: 'described_events', value: totalVlmCount },
                { name: 'total_matching', value: totalEvents },
                { name: 'model_id', value: 'SmolVLM-256M-Instruct' },
                { name: 'device', value: 'CPU (local cached)' },
              ],
              rules: [
                'Runs lazily on demand or via "Describe Top 3 Clips" (keeps laptop responsive)',
                'Never overwrites deterministic rule evidence or timestamps',
              ],
            }}
          />
          <MetricCard
            title="Detection Engine"
            value="Rules v1.2"
            subtitle="Fast CPU pose + rule checks"
            icon={ShieldCheck}
            color="amber"
            explain={{
              title: 'Lightweight Edge Detection Stack',
              result: 'CPU-Safe',
              basis: 'Active on-device models processing video feeds without cloud APIs or face recognition.',
              formula: 'YOLOv8n + ByteTrack + YOLOv8n-Pose + Temporal Rules + SmolVLM-256M',
              parameters: [
                { name: 'object_detector', value: 'yolov8n.pt (6.5 MB)' },
                { name: 'pose_model', value: 'yolov8n-pose.pt (6.8 MB)' },
                { name: 'tracker', value: 'ByteTrack (session-scoped)' },
                { name: 'vlm_model', value: 'SmolVLM-256M-Instruct' },
                { name: 'biometrics_stored', value: '0 (none)' },
              ],
              rules: [
                'No GPU required — tuned for laptop CPU',
                'Raises alerts from kinematics, ROI overlap, and wait duration rules',
              ],
            }}
          />
        </div>

        {/* Search + Friendly Category Filter Bar */}
        <div className="ds-card p-5 space-y-3.5">
          <form onSubmit={handleSearchSubmit} className="flex flex-col sm:flex-row gap-2.5">
            <div className="relative flex-1">
              <Search className="h-4 w-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
              <input
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
                placeholder='Search events (e.g. "T2", "bill", "burger", "altercation")...'
                className="w-full bg-slate-900 border border-slate-700 rounded-xl pl-10 pr-4 py-2.5 text-sm"
              />
            </div>
            <button
              type="submit"
              className="px-5 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-sm font-semibold text-white"
            >
              Search
            </button>
            {(appliedSearch || categoryFilter) && (
              <button
                type="button"
                onClick={() => {
                  setSearchText('');
                  setAppliedSearch('');
                  setCategoryFilter('');
                  setPage(1);
                }}
                className="px-4 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-sm font-medium text-slate-200"
              >
                Clear
              </button>
            )}
          </form>

          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wide mr-1">
              Show:
            </span>
            <button
              onClick={() => handleCategoryClick('')}
              className={`px-3 py-1.5 rounded-full text-xs font-semibold transition-colors ${
                categoryFilter === ''
                  ? 'bg-blue-600 text-white'
                  : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
              }`}
            >
              All Events
            </button>
            {CATEGORY_OPTIONS.map((cat) => {
              const label = CATEGORY_META[cat]?.label || cat;
              return (
                <button
                  key={cat}
                  onClick={() => handleCategoryClick(cat)}
                  className={`px-3 py-1.5 rounded-full text-xs font-medium transition-colors ${
                    categoryFilter === cat
                      ? 'bg-blue-600 text-white'
                      : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Video Clip & Details Drawer */}
        {selectedEvent && (
          <div className="ds-card p-6 grid grid-cols-1 lg:grid-cols-2 gap-6 border border-blue-500/30">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-2 text-sm font-bold">
                  <Film className="h-4 w-4 text-blue-400" />
                  Video Evidence
                </span>
                <span className="text-xs text-slate-400">{formatFriendlyCamera(selectedEvent.camera_id)}</span>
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
                  className="w-full max-h-80 rounded-xl bg-black"
                />
              ) : (
                <div className="h-52 rounded-xl bg-slate-900 border border-slate-800 flex items-center justify-center text-sm text-slate-400">
                  No video clip saved for this event.
                </div>
              )}
              {clipMeta && (
                <div className="text-xs text-slate-400">
                  Duration: <span className="font-semibold text-slate-200">{clipMeta.duration_sec}s</span> • Saved safely ({clipMeta.retention_class})
                </div>
              )}
            </div>

            <div className="space-y-4">
              <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-4 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <CategoryBadge type={selectedEvent.event_type} />
                  <span className="text-xs text-slate-400">
                    {formatFriendlyTime(selectedEvent.start_ts)}
                  </span>
                </div>
                <p className="text-base font-semibold text-slate-100 leading-snug pt-1">
                  {formatReadableCaption(selectedEvent)}
                </p>
                <div className="text-xs text-slate-400">
                  {selectedEvent.table_id ? `Table ${selectedEvent.table_id} • ` : ''}
                  {formatFriendlyCamera(selectedEvent.camera_id)} • Confidence {Math.round((selectedEvent.confidence || 0) * 100)}%
                </div>
              </div>

              <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-4 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold uppercase tracking-wider text-purple-300 flex items-center gap-1.5">
                    <Sparkles className="h-4 w-4" />
                    AI Scene Description
                  </span>
                  <button
                    onClick={() => handleTriggerVlm(selectedEvent)}
                    className="px-3 py-1.5 rounded-lg bg-purple-600/20 hover:bg-purple-600/30 text-purple-300 text-xs font-semibold"
                  >
                    Generate AI Note
                  </button>
                </div>
                <div className="text-sm text-slate-200 leading-relaxed">
                  {selectedEvent.vlm_description ? (
                    <p>{selectedEvent.vlm_description}</p>
                  ) : (
                    <p className="text-slate-400 italic">
                      No AI note yet ({selectedEvent.vlm_status || 'not run'}). Click &ldquo;Generate AI Note&rdquo; to describe this clip.
                    </p>
                  )}
                </div>
              </div>

              <div className="text-right">
                <button
                  onClick={() => setSelectedEvent(null)}
                  className="text-xs font-semibold text-slate-400 hover:text-slate-200"
                >
                  Close preview ×
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Paginated, Human-Readable Operational Event Timeline */}
        <div className="ds-card p-6 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-3 border-b border-slate-800/80">
            <div>
              <h2 className="text-lg font-bold">Operational Event Timeline</h2>
              <p className="text-sm text-slate-400 mt-0.5">
                {totalEvents === 0
                  ? 'No matching events'
                  : `Showing ${startIdx}–${endIdx} of ${totalEvents} events`}
              </p>
            </div>
            <div className="flex items-center gap-2.5 text-sm">
              <span className="text-slate-400">Per page:</span>
              <select
                value={pageSize}
                onChange={(e) => {
                  setPageSize(Number(e.target.value));
                  setPage(1);
                }}
                className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-1.5 text-sm font-medium"
              >
                <option value={10}>10</option>
                <option value={20}>20</option>
                <option value={50}>50</option>
              </select>
            </div>
          </div>

          {loading ? (
            <div className="py-12 text-center text-sm text-slate-400 flex items-center justify-center gap-2">
              <RefreshCw className="h-4 w-4 animate-spin" />
              Loading events...
            </div>
          ) : events.length === 0 ? (
            <p className="text-sm text-slate-500 py-10 text-center">
              No events match your current filter. Try clearing the search or analyzing a video above.
            </p>
          ) : (
            <div className="space-y-3">
              {events.map((ev) => {
                const isExp = Boolean(expandedEvidence[ev.event_id]);
                const people = formatReadableTracks(ev.track_ids);
                return (
                  <div
                    key={ev.event_id}
                    className="rounded-2xl bg-slate-900/60 border border-slate-800 hover:border-slate-700 p-4 sm:p-5 transition-colors space-y-3"
                  >
                    <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
                      <div className="space-y-2 min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-2.5">
                          <CategoryBadge type={ev.event_type} />
                          <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-300">
                            <MapPin className="h-3.5 w-3.5 text-slate-400" />
                            {ev.table_id ? `Table ${ev.table_id} · ` : ''}
                            {formatFriendlyCamera(ev.camera_id)}
                          </span>
                          {people.length > 0 && (
                            <span className="inline-flex items-center gap-1 text-xs text-amber-300 font-medium">
                              <Users className="h-3.5 w-3.5" />
                              {people.join(', ')}
                            </span>
                          )}
                          <span className="text-xs text-slate-400">
                            • {formatFriendlyTime(ev.start_ts)}
                            {ev.duration_sec > 0 ? ` • ${Math.round(ev.duration_sec)}s` : ''}
                          </span>
                        </div>

                        <p className="text-[15px] font-medium text-slate-100 leading-snug">
                          {formatReadableCaption(ev)}
                        </p>

                        {ev.vlm_description && (
                          <div className="text-sm text-purple-300 bg-purple-500/10 border border-purple-500/20 rounded-xl px-3.5 py-2 leading-relaxed">
                            <span className="font-semibold">AI Note: </span>
                            {ev.vlm_description}
                          </div>
                        )}
                      </div>

                      <div className="flex items-center gap-2.5 shrink-0">
                        <button
                          onClick={() => toggleEvidence(ev.event_id)}
                          className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-200"
                        >
                          Details
                          {isExp ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                        </button>
                        <button
                          onClick={() => handlePlayEventClip(ev)}
                          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white shadow-sm"
                        >
                          <Play className="h-3.5 w-3.5" />
                          {ev.clip_id ? 'Watch Clip' : 'Inspect'}
                        </button>
                      </div>
                    </div>

                    {isExp && (
                      <div className="pt-3 border-t border-slate-800/80 space-y-2 text-xs text-slate-400">
                        <div className="flex flex-wrap gap-4 font-mono">
                          <span>Confidence: {Math.round((ev.confidence || 0) * 100)}%</span>
                          <span>Method: {ev.method}</span>
                          <span>Version: {ev.model_version}</span>
                          <span>Event ID: {ev.event_id}</span>
                        </div>
                        <pre className="p-3 rounded-xl bg-slate-950 text-xs font-mono text-slate-300 overflow-x-auto border border-slate-800/80">
                          {JSON.stringify(ev.evidence || {}, null, 2)}
                        </pre>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}

          {/* Clean Pagination Controls */}
          {totalEvents > 0 && (
            <div className="pt-4 border-t border-slate-800/80 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
              <div className="text-sm text-slate-400">
                Page <span className="font-semibold text-slate-200">{page}</span> of{' '}
                <span className="font-semibold text-slate-200">{totalPages}</span>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  disabled={page <= 1}
                  className="inline-flex items-center gap-1 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-sm font-medium text-slate-200"
                >
                  <ChevronLeft className="h-4 w-4" />
                  Prev
                </button>
                {buildPageNumbers(page, totalPages).map((num, idx) =>
                  num === '...' ? (
                    <span key={`gap-${idx}`} className="px-2 text-slate-500 text-sm">
                      …
                    </span>
                  ) : (
                    <button
                      key={num}
                      onClick={() => setPage(num)}
                      className={`min-w-[38px] px-3 py-2 rounded-xl text-sm font-semibold transition-colors ${
                        page === num
                          ? 'bg-blue-600 text-white'
                          : 'bg-slate-800 hover:bg-slate-700 text-slate-300'
                      }`}
                    >
                      {num}
                    </button>
                  )
                )}
                <button
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  disabled={page >= totalPages}
                  className="inline-flex items-center gap-1 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-sm font-medium text-slate-200"
                >
                  Next
                  <ChevronRight className="h-4 w-4" />
                </button>
              </div>
            </div>
          )}
        </div>
      </>
      )}
    </div>
  );
}
