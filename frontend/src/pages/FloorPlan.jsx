import React, { useState, useCallback } from 'react';
import { useSystem } from '../context/SystemContext';
import { tableService } from '../services/tableService';
import { usePolling } from '../hooks/usePolling';
import { SvgFloorPlan } from '../components/floorplan/SvgFloorPlan';
import { TableDetailDrawer } from '../components/floorplan/TableDetailDrawer';
import { StatusBadge } from '../components/common/StatusBadge';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { Users, Info, RefreshCw } from 'lucide-react';

export function FloorPlan() {
  const [selectedTableId, setSelectedTableId] = useState(null);
  const { activeSessionId, roiLayout } = useSystem();

  const fetchTables = useCallback(() => tableService.getTableStates(activeSessionId), [activeSessionId]);
  const { data: tableStatesResp, error, refetch } = usePolling(fetchTables, 3000);

  // Convert array of TableLiveState to a map: { table_1: TableLiveState, ... }
  const tableMap = {};
  (tableStatesResp?.tables || []).forEach((t) => {
    tableMap[t.table_id] = t;
  });

  const isLive = tableStatesResp?.is_live ?? false;
  const occupiedCount = tableStatesResp?.occupied_tables ?? 0;
  const totalCount = tableStatesResp?.total_tables ?? 5;
  const vacantCount = tableStatesResp?.vacant_tables ?? (totalCount - occupiedCount);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Live Floor Plan</h1>
          <p className="text-sm text-slate-400 mt-1">
            Spatial dining room layout calibrated from CCTV perspective polygons ({roiLayout?.roi_config_path || 'config/rois_1796713816471.json'})
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 bg-slate-950 px-3 py-1.5 rounded-xl border border-slate-800 text-xs">
            <span className="text-slate-400">Occupancy:</span>
            <span className="font-bold text-white">{occupiedCount} / {totalCount} Tables</span>
            <span className="text-slate-600">•</span>
            <span className="text-emerald-400 font-medium">{vacantCount} Vacant</span>
          </div>

          <button
            onClick={refetch}
            className="p-2 rounded-lg bg-slate-950 border border-slate-800 text-slate-400 hover:text-white"
            title="Refresh floor plan"
          >
            <RefreshCw className="h-4 w-4" />
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error.message} onRetry={refetch} />}

      {/* Main Floor Plan SVG Canvas */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        <div className="lg:col-span-3">
          <SvgFloorPlan
            tableStates={tableMap}
            selectedTableId={selectedTableId}
            onSelectTable={(id) => setSelectedTableId(id)}
          />
        </div>

        {/* Quick Inspection Card Sidebar */}
        <div className="space-y-4">
          <div className="ds-card p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3 flex items-center gap-1.5">
              <Info className="h-4 w-4 text-blue-400" />
              Table Directory
            </h3>
            <p className="text-[11px] text-slate-500 mb-3">
              Click any table in the floor plan or list to inspect its history:
            </p>

            <div className="space-y-2">
              {(tableStatesResp?.tables || []).map((t) => {
                const isSelected = selectedTableId === t.table_id;
                return (
                  <button
                    key={t.table_id}
                    onClick={() => setSelectedTableId(t.table_id)}
                    className={`w-full text-left p-2.5 rounded-xl border text-xs transition-all flex items-center justify-between ${
                      isSelected
                        ? 'bg-blue-600/15 border-blue-500/50 text-white'
                        : 'bg-slate-900 border-slate-800/80 text-slate-300 hover:bg-slate-850 hover:border-slate-700'
                    }`}
                  >
                    <div>
                      <p className="font-semibold text-sm">{t.table_name}</p>
                      <p className="text-xs text-slate-500 font-mono mt-0.5">
                        Capacity: {t.max_capacity} | Occupants: {t.occupant_count}
                      </p>
                    </div>
                    <StatusBadge state={t.current_state} size="sm" />
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Slide-over Inspection Drawer */}
      {selectedTableId && (
        <TableDetailDrawer
          tableId={selectedTableId}
          liveState={tableMap[selectedTableId]}
          onClose={() => setSelectedTableId(null)}
        />
      )}
    </div>
  );
}
