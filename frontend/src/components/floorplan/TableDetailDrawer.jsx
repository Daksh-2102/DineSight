import React, { useState, useEffect } from 'react';
import { useSystem } from '../../context/SystemContext';
import { tableService } from '../../services/tableService';
import { StatusBadge } from '../common/StatusBadge';
import { X, Users, Utensils, Clock, History, AlertCircle } from 'lucide-react';

export function TableDetailDrawer({ tableId, liveState, onClose }) {
  const { activeSessionId } = useSystem();
  const [history, setHistory] = useState([]);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [tableMeta, setTableMeta] = useState(null);

  useEffect(() => {
    if (!tableId) return;

    let mounted = true;
    async function loadData() {
      setLoadingHistory(true);
      try {
        const meta = await tableService.getTableById(tableId);
        if (mounted) setTableMeta(meta);

        const hist = await tableService.getTableHistory(tableId, 20, 0, activeSessionId);
        if (mounted) setHistory(hist.items || []);
      } catch (err) {
        console.error('Failed to load table details:', err);
      } finally {
        if (mounted) setLoadingHistory(false);
      }
    }

    loadData();
    return () => { mounted = false; };
  }, [tableId, activeSessionId]);

  if (!tableId) return null;

  const currentState = liveState?.current_state || 'VACANT';
  const occupants = liveState?.occupant_count ?? 0;
  const tableware = liveState?.tableware_detected ?? false;

  return (
    <div className="fixed inset-y-0 right-0 w-full max-w-md bg-slate-950 border-l border-slate-800 shadow-2xl z-50 flex flex-col">
      {/* Header */}
      <div className="p-5 border-b border-slate-800 flex items-center justify-between">
        <div>
          <h2 className="text-lg font-bold text-white flex items-center gap-2">
            {tableMeta?.table_name || tableId}
          </h2>
          <p className="text-xs text-slate-400 font-mono">ID: {tableId}</p>
        </div>
        <button
          onClick={onClose}
          className="p-2 rounded-lg bg-slate-900 text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      {/* Main Content */}
      <div className="flex-1 overflow-y-auto p-5 space-y-6">
        {/* Status Hero Card */}
        <div className="rounded-xl bg-slate-900 border border-slate-800 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Current Status</span>
            <StatusBadge state={currentState} size="lg" />
          </div>

          <div className="grid grid-cols-2 gap-3 pt-2">
            <div className="rounded-lg bg-slate-950 p-3 border border-slate-800/60">
              <span className="text-[11px] text-slate-400 flex items-center gap-1.5">
                <Users className="h-3.5 w-3.5 text-blue-400" />
                Occupants
              </span>
              <p className="mt-1 text-lg font-bold text-white">
                {occupants} <span className="text-xs text-slate-500 font-normal">/ {tableMeta?.max_capacity || 4} seats</span>
              </p>
            </div>

            <div className="rounded-lg bg-slate-950 p-3 border border-slate-800/60">
              <span className="text-[11px] text-slate-400 flex items-center gap-1.5">
                <Utensils className="h-3.5 w-3.5 text-amber-400" />
                Tableware
              </span>
              <p className="mt-1 text-lg font-bold text-white">
                {tableware ? 'Detected' : 'None'}
              </p>
            </div>
          </div>
        </div>

        {/* State Transition History */}
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-2 mb-3">
            <History className="h-4 w-4 text-blue-400" />
            Transition Audit Log ({history.length})
          </h3>

          {loadingHistory ? (
            <div className="py-8 text-center text-xs text-slate-500">Loading audit log...</div>
          ) : history.length === 0 ? (
            <div className="rounded-xl bg-slate-900/50 border border-slate-800 p-6 text-center text-xs text-slate-500">
              No recorded state transitions for this table yet.
            </div>
          ) : (
            <div className="space-y-2">
              {history.map((ev) => (
                <div
                  key={ev.id}
                  className="rounded-lg bg-slate-900/80 border border-slate-800/80 p-3 text-xs flex items-center justify-between"
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-slate-400">{ev.previous_state}</span>
                      <span className="text-slate-600">→</span>
                      <span className={`font-semibold ${
                        ev.current_state === 'OCCUPIED' ? 'text-rose-400' :
                        ev.current_state === 'WAITING_FOR_FOOD' ? 'text-amber-400' :
                        ev.current_state === 'DINING' ? 'text-sky-400' : 'text-emerald-400'
                      }`}>
                        {ev.current_state}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-500 mt-0.5">
                      {ev.occupant_count} patrons {ev.tableware_detected ? '• tableware present' : ''}
                    </p>
                  </div>
                  <span className="text-[10px] font-mono text-slate-500">
                    {new Date(ev.event_timestamp).toLocaleTimeString()}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
