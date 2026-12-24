import React, { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Bell, AlertTriangle, Mic, CheckCircle2, X } from 'lucide-react';
import { supervisorService } from '../../services/supervisorService';
import { useSystem } from '../../context/SystemContext';

export function NotificationBell() {
  const { user } = useSystem();
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const [items, setItems] = useState([]);
  const [toast, setToast] = useState(null);
  const seenIdsRef = useRef(new Set());
  const initializedRef = useRef(false);
  const panelRef = useRef(null);

  const canMonitor = user && user.role !== 'administrator';

  useEffect(() => {
    if (!canMonitor) return undefined;
    let alive = true;

    const poll = async () => {
      try {
        const [incRes, voiceRes] = await Promise.all([
          supervisorService.getIncidents({ status: 'Candidate' }).catch(() => ({ incidents: [] })),
          supervisorService.getVoiceRequests('pending').catch(() => ({ requests: [] })),
        ]);
        if (!alive) return;

        const incItems = (incRes?.incidents || []).slice(0, 6).map((inc) => ({
          id: `inc_${inc.incident_id}`,
          kind: 'incident',
          severity: inc.severity || 'Medium',
          title: inc.neutral_title || inc.category || 'Operational Incident',
          subtitle: `${inc.zone_label || inc.camera_id || 'Floor'} • ${inc.status}`,
          ts: inc.created_at,
          target: '/events?tab=incidents_scene',
        }));

        const voiceItems = (voiceRes?.requests || []).slice(0, 6).map((req) => ({
          id: `vb_${req.request_id}`,
          kind: 'voice',
          severity: req.priority === 'urgent' ? 'High' : 'Medium',
          title: `${req.table_id}: ${req.intent.replaceAll('_', ' ')}`,
          subtitle: req.raw_transcript || req.summary,
          ts: req.created_at,
          target: '/monitor?tab=voice_box',
        }));

        const merged = [...voiceItems, ...incItems]
          .sort((a, b) => new Date(b.ts || 0) - new Date(a.ts || 0))
          .slice(0, 10);

        if (initializedRef.current) {
          const freshUrgent = merged.find(
            (m) => !seenIdsRef.current.has(m.id) && (m.severity === 'High' || m.kind === 'voice')
          );
          if (freshUrgent) {
            setToast(freshUrgent);
            setTimeout(() => {
              setToast((curr) => (curr && curr.id === freshUrgent.id ? null : curr));
            }, 6000);
          }
        }
        initializedRef.current = true;
        merged.forEach((m) => seenIdsRef.current.add(m.id));
        setItems(merged);
      } catch {
        // Silent background polling fallback
      }
    };

    poll();
    const timer = setInterval(poll, 7000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [canMonitor]);

  useEffect(() => {
    const handleClickOutside = (e) => {
      if (panelRef.current && !panelRef.current.contains(e.target)) {
        setOpen(false);
      }
    };
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') setOpen(false);
    };
    if (open) {
      document.addEventListener('mousedown', handleClickOutside);
      document.addEventListener('keydown', handleKeyDown);
    }
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [open]);

  if (!canMonitor) return null;

  const highCount = items.filter((i) => i.severity === 'High').length;

  return (
    <div className="relative" ref={panelRef}>
      <button
        onClick={() => setOpen((prev) => !prev)}
        className="relative p-2 rounded-xl bg-slate-900/90 border border-slate-800 text-slate-300 hover:text-white hover:border-slate-700 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
        title="Live Operational Alerts & Voice Requests"
        aria-label="Notifications"
        aria-expanded={open}
        aria-haspopup="menu"
      >
        <Bell className="h-4 w-4" />
        {items.length > 0 && (
          <span
            className={`absolute -top-1 -right-1 min-w-[16px] h-4 px-1 rounded-full text-[9px] font-bold flex items-center justify-center ${
              highCount > 0 ? 'bg-rose-500 text-white animate-pulse' : 'bg-blue-500 text-white'
            }`}
          >
            {items.length > 9 ? '9+' : items.length}
          </span>
        )}
      </button>

      {open && (
        <div className="absolute right-0 mt-2 w-80 rounded-2xl bg-[#0c1324] border border-slate-700/80 shadow-2xl z-50 overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
            <div>
              <h3 className="text-xs font-bold text-white">Live Alerts &amp; Table Calls</h3>
              <p className="text-[10px] text-slate-400">Auto-refreshes every 7s</p>
            </div>
            <button
              onClick={() => setOpen(false)}
              className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
              aria-label="Close notifications"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="max-h-80 overflow-y-auto divide-y divide-slate-800/70">
            {items.length === 0 ? (
              <div className="p-6 text-center text-xs text-slate-400 flex flex-col items-center gap-2">
                <CheckCircle2 className="h-6 w-6 text-emerald-400" />
                No open alerts or pending table requests.
              </div>
            ) : (
              items.map((item) => (
                <button
                  key={item.id}
                  onClick={() => {
                    setOpen(false);
                    navigate(item.target);
                  }}
                  className="w-full text-left px-4 py-3 hover:bg-slate-800/60 transition-colors flex items-start gap-2.5"
                >
                  <div
                    className={`mt-0.5 p-1.5 rounded-lg shrink-0 ${
                      item.kind === 'voice'
                        ? 'bg-indigo-500/15 text-indigo-300'
                        : item.severity === 'High'
                        ? 'bg-rose-500/15 text-rose-300'
                        : 'bg-amber-500/15 text-amber-300'
                    }`}
                  >
                    {item.kind === 'voice' ? (
                      <Mic className="h-3.5 w-3.5" />
                    ) : (
                      <AlertTriangle className="h-3.5 w-3.5" />
                    )}
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="text-[11px] font-semibold text-slate-100 truncate">
                      {item.title}
                    </div>
                    <div className="text-[10px] text-slate-400 line-clamp-2 mt-0.5">
                      {item.subtitle}
                    </div>
                  </div>
                </button>
              ))
            )}
          </div>
        </div>
      )}

      {toast && (
        <div className="fixed bottom-5 right-5 z-[60] w-80 rounded-2xl bg-[#0e172a] border border-rose-500/40 shadow-2xl p-4 flex items-start gap-3">
          <div className="p-2 rounded-xl bg-rose-500/15 text-rose-400 shrink-0">
            {toast.kind === 'voice' ? (
              <Mic className="h-4 w-4" />
            ) : (
              <AlertTriangle className="h-4 w-4" />
            )}
          </div>
          <div className="flex-1 min-w-0">
            <div className="text-xs font-bold text-white">New Live Alert</div>
            <div className="text-[11px] text-slate-300 mt-0.5 truncate">{toast.title}</div>
            <button
              onClick={() => {
                const dest = toast.target;
                setToast(null);
                navigate(dest);
              }}
              className="mt-2 text-[11px] font-semibold text-blue-400 hover:underline"
            >
              Open &amp; Respond →
            </button>
          </div>
          <button
            onClick={() => setToast(null)}
            className="text-slate-500 hover:text-white"
            aria-label="Dismiss toast"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}
    </div>
  );
}
