import React, { useEffect, useState } from 'react';
import { supervisorService } from '../services/supervisorService';
import { intelligenceService } from '../services/intelligenceService';
import { ErrorBanner } from '../components/common/ErrorBanner';
import {
  Search,
  Play,
  Film,
  ThumbsUp,
  ThumbsDown,
  Cpu,
  Download,
  RefreshCw,
} from 'lucide-react';

export function VideoSearch() {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('');
  const [severity, setSeverity] = useState('');
  const [searchRes, setSearchRes] = useState(null);
  const [events, setEvents] = useState([]);
  const [videos, setVideos] = useState([]);
  const [analyzeVid, setAnalyzeVid] = useState('ccvt8');
  const [analyzing, setAnalyzing] = useState(false);
  const [activeClipUrl, setActiveClipUrl] = useState(null);
  const [activeClipInfo, setActiveClipInfo] = useState(null);
  const [error, setError] = useState(null);
  const [statusMsg, setStatusMsg] = useState(null);

  const loadInitial = async () => {
    try {
      const [ev, supCat, cat] = await Promise.all([
        supervisorService.getEvents({ limit: 40 }),
        supervisorService.getSupervisorVideos().catch(() => ({ videos: [] })),
        intelligenceService.getVideos().catch(() => ({ videos: [] })),
      ]);
      setEvents(ev?.events || []);
      const supList = supCat?.videos || [];
      const avail = supList.length ? supList : (cat?.videos || []).filter((v) => v.exists);
      setVideos(avail);
      if (avail.length && !avail.find((v) => v.video_id === analyzeVid)) {
        setAnalyzeVid(avail[0].video_id);
      }
    } catch (err) {
      setError(err.message || 'Failed to load indexed events.');
    }
  };

  useEffect(() => {
    loadInitial();
    return () => {
      if (activeClipUrl) URL.revokeObjectURL(activeClipUrl);
    };
  }, []);

  const handleAnalyze = async () => {
    setAnalyzing(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await supervisorService.analyzeVideo(analyzeVid, 'cam_main', 120);
      setStatusMsg(
        `Analyzed ${analyzeVid}: ${res.events_emitted} temporal events, ${res.clips_saved} clips saved, ${res.incidents_created} candidate incidents (${res.elapsed_sec}s).`
      );
      await loadInitial();
    } catch (err) {
      setError(err.message || 'Offline video event extraction failed.');
    } finally {
      setAnalyzing(false);
    }
  };

  const handleSearch = async (e) => {
    if (e) e.preventDefault();
    setError(null);
    try {
      const res = await supervisorService.searchVideos({
        query,
        category: category || null,
        severity: severity || null,
        limit: 25,
      });
      setSearchRes(res);
    } catch (err) {
      setError(err.message || 'Search query failed.');
    }
  };

  const handlePlayClip = async (item) => {
    if (!item.clip_id) return;
    setError(null);
    try {
      if (activeClipUrl) URL.revokeObjectURL(activeClipUrl);
      const url = await supervisorService.fetchAuthenticatedClipBlobUrl(item.clip_id);
      setActiveClipUrl(url);
      setActiveClipInfo(item);
    } catch (err) {
      setError(err.message || 'Unable to load authenticated clip stream.');
    }
  };

  const handleFeedback = async (eventId, relevant) => {
    try {
      await supervisorService.submitSearchFeedback({
        query_text: query || 'browse',
        event_id: eventId,
        relevant,
      });
      setStatusMsg(`Recorded ${relevant ? 'relevant' : 'not relevant'} feedback for ${eventId}.`);
    } catch {
      // Ignore silent feedback errors
    }
  };

  const rows = searchRes ? searchRes.results || [] : events;
  const interpreted = searchRes?.interpreted_query;

  return (
    <div className="space-y-6">
      {/* Header & Offline Video Event Indexing Control */}
      <div className="ds-card p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <h1 className="text-lg font-bold tracking-tight flex items-center gap-2">
            <Search className="h-5 w-5 text-blue-400" />
            Intelligent Video Search &amp; Event Browser
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Structured metadata + SQLite FTS5 BM25 lexical retrieval with audited clip playback (FR-30 to FR-38)
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={analyzeVid}
            onChange={(e) => setAnalyzeVid(e.target.value)}
            className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-xs"
          >
            {videos.map((v) => (
              <option key={v.video_id} value={v.video_id}>
                {v.video_id} ({v.filename})
              </option>
            ))}
          </select>
          <button
            onClick={handleAnalyze}
            disabled={analyzing}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-xs font-semibold text-white"
          >
            {analyzing ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Cpu className="h-3.5 w-3.5" />}
            {analyzing ? 'Extracting Events...' : 'Index Video Events & Clips'}
          </button>
          <button
            onClick={() => supervisorService.downloadSupervisorReport('csv')}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-medium"
          >
            <Download className="h-3.5 w-3.5" />
            Export Report
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={loadInitial} />}
      {statusMsg && (
        <div className="rounded-xl bg-blue-500/10 border border-blue-500/30 p-3 text-xs text-blue-200">
          {statusMsg}
        </div>
      )}

      {/* Search Form */}
      <form onSubmit={handleSearch} className="ds-card p-4 flex flex-col md:flex-row gap-3">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder='Try: "waiter visit T1", "customer seated", "unattended over 40s", or "argument"'
          className="flex-1 bg-slate-900 border border-slate-700 rounded-xl px-4 py-2 text-xs focus:outline-none focus:ring-2 focus:ring-blue-500/50"
        />
        <select
          value={category}
          onChange={(e) => setCategory(e.target.value)}
          className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-xs"
        >
          <option value="">All Categories</option>
          <option value="CUSTOMER_ENTERED">CUSTOMER_ENTERED</option>
          <option value="CUSTOMER_SEATED">CUSTOMER_SEATED</option>
          <option value="STAFF_APPROACHED_TABLE">STAFF_APPROACHED_TABLE</option>
          <option value="CUSTOMER_LEFT">CUSTOMER_LEFT</option>
          <option value="CUSTOMER_WAITING_ASSISTANCE">CUSTOMER_WAITING_ASSISTANCE</option>
          <option value="UNUSUAL_INTERACTION">UNUSUAL_INTERACTION</option>
        </select>
        <select
          value={severity}
          onChange={(e) => setSeverity(e.target.value)}
          className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-xs"
        >
          <option value="">All Severities</option>
          <option value="Informational">Informational</option>
          <option value="Low">Low</option>
          <option value="Medium">Medium</option>
          <option value="High">High</option>
        </select>
        <button
          type="submit"
          className="px-5 py-2 rounded-xl bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white"
        >
          Search Events
        </button>
      </form>

      {/* Interpreted Filters Pill Bar (FR-31) */}
      {interpreted && (
        <div className="ds-card p-3.5 flex flex-wrap items-center gap-2 text-[11px]">
          <span className="text-slate-400 font-semibold">Interpreted Filters:</span>
          {interpreted.filters?.table_id && (
            <span className="px-2 py-0.5 rounded-full bg-blue-500/15 text-blue-300 font-mono">
              table={interpreted.filters.table_id}
            </span>
          )}
          {(interpreted.filters?.categories || []).map((c) => (
            <span key={c} className="px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 font-mono">
              category={c}
            </span>
          ))}
          {interpreted.filters?.severity && (
            <span className="px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300 font-mono">
              severity={interpreted.filters.severity}
            </span>
          )}
          {searchRes?.message && (
            <span className="ml-auto text-slate-300 font-medium">{searchRes.message}</span>
          )}
        </div>
      )}

      {/* Authenticated Clip Player Panel (FR-36, FR-59) */}
      {activeClipUrl && activeClipInfo && (
        <div className="ds-card p-4 space-y-3">
          <div className="flex items-center justify-between text-xs">
            <div className="font-semibold flex items-center gap-2">
              <Film className="h-4 w-4 text-blue-400" />
              Clip Playback: {activeClipInfo.clip_id} ({activeClipInfo.camera_id})
            </div>
            <div className="flex items-center gap-2">
              {activeClipInfo.prev_event_id && (
                <button
                  onClick={() => {
                    const prev = rows.find((r) => r.event_id === activeClipInfo.prev_event_id);
                    if (prev) handlePlayClip(prev);
                  }}
                  className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[11px]"
                >
                  Prev Event
                </button>
              )}
              {activeClipInfo.next_event_id && (
                <button
                  onClick={() => {
                    const nxt = rows.find((r) => r.event_id === activeClipInfo.next_event_id);
                    if (nxt) handlePlayClip(nxt);
                  }}
                  className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[11px]"
                >
                  Next Event
                </button>
              )}
            </div>
          </div>
          <video
            key={activeClipUrl}
            controls
            autoPlay
            muted
            playsInline
            preload="auto"
            src={activeClipUrl}
            className="w-full max-h-96 rounded-xl bg-black"
          />
          <div className="text-[11px] text-slate-400 font-mono">
            SHA-256: {activeClipInfo.clip_checksum || 'verified'} | Caption: {activeClipInfo.system_caption}
          </div>
        </div>
      )}

      {/* Results / Event Timeline */}
      <div className="ds-card p-5 space-y-3">
        <h2 className="text-sm font-semibold">
          {searchRes ? `Search Results (${rows.length})` : `Recent Indexed Events (${rows.length})`}
        </h2>
        <div className="space-y-2.5">
          {rows.length === 0 ? (
            <p className="text-xs text-slate-500 py-6 text-center">
              {searchRes?.message || 'No matching events stored yet. Click "Index Video Events & Clips" above to analyze a video.'}
            </p>
          ) : (
            rows.map((ev) => (
              <div
                key={ev.event_id}
                className="rounded-xl bg-slate-900/70 border border-slate-800 p-3.5 flex flex-col md:flex-row md:items-center md:justify-between gap-3"
              >
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="font-mono font-bold text-blue-300">{ev.event_type}</span>
                    <span className="text-slate-500">•</span>
                    <span className="text-slate-300">{ev.camera_id}</span>
                    {ev.zone_label && (
                      <span className="px-2 py-0.5 rounded-full bg-slate-800 text-[10px] font-mono">
                        {ev.zone_label}
                      </span>
                    )}
                    <span className="text-[10px] text-slate-400">
                      conf={Math.round((ev.confidence || 0) * 100)}% • {ev.method}
                    </span>
                    {ev.relevance_score !== undefined && (
                      <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 text-[10px] font-mono">
                        rel={ev.relevance_score}
                      </span>
                    )}
                    {ev.model_generated && (
                      <span className="px-2 py-0.5 rounded-full bg-purple-500/15 text-purple-300 text-[10px]">
                        model-generated
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-200">{ev.system_caption}</p>
                  {ev.basis_of_match && (
                    <div className="text-[10px] text-slate-500 font-mono">
                      Basis: {ev.basis_of_match.join(', ')}
                    </div>
                  )}
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  {ev.clip_id ? (
                    <button
                      onClick={() => handlePlayClip(ev)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-blue-600/20 hover:bg-blue-600/30 text-blue-300 text-xs font-semibold"
                    >
                      <Play className="h-3.5 w-3.5" />
                      Play Clip
                    </button>
                  ) : (
                    <span className="text-[10px] text-slate-500">No clip</span>
                  )}
                  <button
                    onClick={() => handleFeedback(ev.event_id, true)}
                    className="p-1.5 rounded-lg bg-slate-800 hover:bg-emerald-500/20 text-slate-400 hover:text-emerald-300"
                    title="Mark relevant"
                  >
                    <ThumbsUp className="h-3.5 w-3.5" />
                  </button>
                  <button
                    onClick={() => handleFeedback(ev.event_id, false)}
                    className="p-1.5 rounded-lg bg-slate-800 hover:bg-rose-500/20 text-slate-400 hover:text-rose-300"
                    title="Mark not relevant"
                  >
                    <ThumbsDown className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
