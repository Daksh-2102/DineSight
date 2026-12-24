import React, { useState, useCallback } from 'react';
import { useSystem } from '../context/SystemContext';
import { tableService } from '../services/tableService';
import { usePolling } from '../hooks/usePolling';
import { StatusBadge } from '../components/common/StatusBadge';
import { TableDetailDrawer } from '../components/floorplan/TableDetailDrawer';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { UtensilsCrossed, Users, History, Info, Clock } from 'lucide-react';

export function TableManagement() {
  const [selectedTableId, setSelectedTableId] = useState(null);
  const { activeSessionId, roiLayout } = useSystem();

  const fetchTables = useCallback(() => tableService.getTableStates(activeSessionId), [activeSessionId]);
  const { data: tableStatesResp, error, refetch } = usePolling(fetchTables, 3000);

  const tables = tableStatesResp?.tables || [];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Table Management</h1>
          <p className="text-sm text-slate-400 mt-1">
            Physical restaurant table inventory, capacities, live dining states, and transition logs
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs text-slate-400 bg-slate-950 px-3 py-1.5 rounded-xl border border-slate-800">
          <Info className="h-3.5 w-3.5 text-blue-400" />
          <span>ROI Config: {roiLayout?.roi_config_path || 'Synced Layout'}</span>
        </div>
      </div>

      {error && <ErrorBanner message={error.message} onRetry={refetch} />}

      {/* Tables Grid */}
      {tables.length === 0 ? (
        <div className="ds-card p-8 text-center text-sm text-slate-400">
          No tables found for the active camera session. Select a camera source or start live vision above.
        </div>
      ) : (
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
        {tables.map((t) => (
          <div
            key={t.table_id}
            className="ds-card p-5 hover:border-slate-700 transition-all flex flex-col justify-between"
          >
            <div>
              <div className="flex items-start justify-between">
                <div>
                  <h3 className="text-base font-bold text-white">{t.table_name}</h3>
                  <p className="text-[11px] font-mono text-slate-500 mt-0.5">ID: {t.table_id}</p>
                </div>
                <StatusBadge state={t.current_state} />
              </div>

              <div className="grid grid-cols-2 gap-3 mt-4 pt-4 border-t border-slate-800/80">
                <div className="rounded-xl bg-slate-900 p-2.5 border border-slate-800/60">
                  <span className="text-[11px] text-slate-400 flex items-center gap-1">
                    <Users className="h-3 w-3 text-blue-400" /> Seating
                  </span>
                  <p className="mt-1 text-sm font-bold text-white">
                    {t.occupant_count} / {t.max_capacity} Seats
                  </p>
                </div>

                <div className="rounded-xl bg-slate-900 p-2.5 border border-slate-800/60">
                  <span className="text-[11px] text-slate-400 flex items-center gap-1">
                    <UtensilsCrossed className="h-3 w-3 text-amber-400" /> Tableware
                  </span>
                  <p className="mt-1 text-sm font-bold text-white">
                    {t.tableware_detected ? 'Detected' : 'None'}
                  </p>
                </div>
              </div>

              {t.last_updated && (
                <p className="mt-3 text-xs text-slate-500 font-mono flex items-center gap-1">
                  <Clock className="h-3.5 w-3.5" />
                  Last Updated: {new Date(t.last_updated).toLocaleTimeString()}
                </p>
              )}
            </div>

            <button
              onClick={() => setSelectedTableId(t.table_id)}
              className="mt-4 w-full py-2 px-3 rounded-xl bg-slate-900 border border-slate-800 text-xs font-semibold text-blue-400 hover:bg-slate-850 hover:text-blue-300 hover:border-slate-700 transition-all flex items-center justify-center gap-1.5"
            >
              <History className="h-3.5 w-3.5" />
              View Transition History
            </button>
          </div>
        ))}
      </div>
      )}

      {/* Slide-over Inspection Drawer */}
      {selectedTableId && (
        <TableDetailDrawer
          tableId={selectedTableId}
          liveState={tables.find((t) => t.table_id === selectedTableId)}
          onClose={() => setSelectedTableId(null)}
        />
      )}
    </div>
  );
}
