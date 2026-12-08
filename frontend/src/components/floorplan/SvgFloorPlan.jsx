import React, { useState } from 'react';
import { useSystem } from '../../context/SystemContext';

// Default calibrated normalized ROIs matching config/rois_1796713816471.json (fallback while loading)
const FALLBACK_ROI_LAYOUT = {
  tables: [
    {
      id: 'T1',
      name: 'T1 (Left Back 2-Seater)',
      polygon: [[0.11, 0.20], [0.21, 0.20], [0.21, 0.34], [0.11, 0.34]],
      max_capacity: 2,
    },
    {
      id: 'T2',
      name: 'T2 (Left Middle 2-Seater)',
      polygon: [[0.09, 0.37], [0.23, 0.37], [0.23, 0.69], [0.09, 0.69]],
      max_capacity: 2,
    },
    {
      id: 'T3',
      name: 'T3 (Left Foreground Corner)',
      polygon: [[0.10, 0.75], [0.27, 0.75], [0.27, 0.99], [0.10, 0.99]],
      max_capacity: 2,
    },
    {
      id: 'T4',
      name: 'T4 (Right Back 4-Seater)',
      polygon: [[0.35, 0.13], [0.54, 0.13], [0.54, 0.39], [0.35, 0.39]],
      max_capacity: 4,
    },
    {
      id: 'T5',
      name: 'T5 (Right Center 4-Seater)',
      polygon: [[0.46, 0.40], [0.57, 0.40], [0.57, 0.26], [0.73, 0.26], [0.83, 0.50], [0.81, 0.77], [0.68, 0.86], [0.53, 0.86], [0.46, 0.68]],
      max_capacity: 4,
    },
    {
      id: 'T6',
      name: 'T6 (Right Foreground Corner)',
      polygon: [[0.70, 0.87], [0.82, 0.72], [0.99, 0.72], [0.99, 0.99], [0.70, 0.99]],
      max_capacity: 2,
    },
  ],
  queue_supported: false,
  entrance_supported: false,
  queue_polygon: null,
  counter_polygon: null,
  entrance_polygon: null,
};

function formatDurationShort(sec) {
  const s = Math.max(0, Math.round(Number(sec || 0)));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}m ${rem}s`;
}

export function SvgFloorPlan({ tableStates = {}, selectedTableId, onSelectTable, roiLayout: propRoiLayout = null }) {
  const [hoveredTable, setHoveredTable] = useState(null);
  const { roiLayout: ctxRoiLayout, theme } = useSystem();
  const isLight = theme === 'light';
  const layout = propRoiLayout || ctxRoiLayout || FALLBACK_ROI_LAYOUT;

  const tables = layout?.tables || [];
  const queuePoly = layout?.queue_supported ? layout?.queue_polygon : null;
  const counterPoly = layout?.counter_polygon || null;
  const entrancePoly = layout?.entrance_supported ? layout?.entrance_polygon : null;

  function pointsToString(polygon) {
    if (!polygon || !polygon.length) return '';
    return polygon.map(([x, y]) => `${x * 1000},${y * 1000}`).join(' ');
  }

  function getCentroid(polygon) {
    if (!polygon || !polygon.length) return { x: 500, y: 500 };
    const x = polygon.reduce((sum, p) => sum + p[0], 0) / polygon.length;
    const y = polygon.reduce((sum, p) => sum + p[1], 0) / polygon.length;
    return { x: x * 1000, y: y * 1000 };
  }

  function getTableStyle(state, isSelected, isHovered) {
    const norm = (state || 'VACANT').toUpperCase();
    let base = {
      fill: isLight ? 'rgba(16, 185, 129, 0.16)' : 'rgba(16, 185, 129, 0.14)',
      stroke: isLight ? '#059669' : 'rgba(16, 185, 129, 0.70)',
      textFill: isLight ? '#047857' : '#34d399',
      badgeLabel: 'VACANT',
    };

    if (norm === 'OCCUPIED') {
      base = {
        fill: isLight ? 'rgba(244, 63, 94, 0.16)' : 'rgba(244, 63, 94, 0.18)',
        stroke: isLight ? '#e11d48' : 'rgba(244, 63, 94, 0.78)',
        textFill: isLight ? '#be123c' : '#fb7185',
        badgeLabel: 'OCCUPIED',
      };
    } else if (norm === 'WAITING_FOR_FOOD') {
      base = {
        fill: isLight ? 'rgba(245, 158, 11, 0.18)' : 'rgba(245, 158, 11, 0.18)',
        stroke: isLight ? '#d97706' : 'rgba(245, 158, 11, 0.78)',
        textFill: isLight ? '#b45309' : '#fbbf24',
        badgeLabel: 'EST. WAITING',
      };
    } else if (norm === 'DINING') {
      base = {
        fill: isLight ? 'rgba(56, 189, 248, 0.18)' : 'rgba(56, 189, 248, 0.18)',
        stroke: isLight ? '#0284c7' : 'rgba(56, 189, 248, 0.78)',
        textFill: isLight ? '#0369a1' : '#38bdf8',
        badgeLabel: 'EST. DINING',
      };
    } else if (norm === 'UNKNOWN') {
      base = {
        fill: isLight ? 'rgba(148, 163, 184, 0.22)' : 'rgba(100, 116, 139, 0.18)',
        stroke: isLight ? '#64748b' : 'rgba(148, 163, 184, 0.72)',
        textFill: isLight ? '#475569' : '#94a3b8',
        badgeLabel: 'UNKNOWN',
      };
    }

    base.strokeWidth = isSelected ? 4 : isHovered ? 3 : 2;
    if (isSelected) base.stroke = isLight ? '#2563eb' : '#60a5fa';
    return base;
  }

  return (
    <div className="relative w-full aspect-[16/10] max-h-[640px] ds-card p-4 overflow-hidden select-none">
      {/* Camera Calibration Header Pill */}
      <div className="absolute top-6 left-6 right-6 z-10 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        <span className="px-2.5 py-1 rounded-lg bg-[#0b1120]/85 border border-slate-800 text-[11px] font-mono text-slate-300 backdrop-blur-md">
          Synced ROIs: {tables.length} Tables ({layout?.video_source || 'Calibrated Perspective'})
        </span>
        {(!layout?.queue_supported || !layout?.entrance_supported) && (
          <span className="px-2.5 py-1 rounded-lg bg-amber-500/10 border border-amber-500/25 text-[11px] text-amber-300 backdrop-blur-md">
            Queue & Main Entrance Not Visible in Camera View
          </span>
        )}
      </div>

      <svg
        viewBox="0 0 1000 1000"
        className={`w-full h-full rounded-xl ${isLight ? 'bg-slate-50 border border-slate-200' : 'bg-[#070b14]'}`}
        preserveAspectRatio="xMidYMid meet"
      >
        <defs>
          <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
            <path
              d="M 40 0 L 0 0 0 40"
              fill="none"
              stroke={isLight ? 'rgba(148, 163, 184, 0.25)' : 'rgba(51, 65, 85, 0.22)'}
              strokeWidth="1"
            />
          </pattern>
        </defs>
        <rect width="1000" height="1000" fill="url(#grid)" />

        {/* Optional Counter / Queue / Entrance Zones (only drawn when calibrated for this camera) */}
        {counterPoly && (
          <g>
            <polygon
              points={pointsToString(counterPoly)}
              fill="rgba(168, 85, 247, 0.08)"
              stroke="rgba(168, 85, 247, 0.45)"
              strokeWidth="2"
              strokeDasharray="8 5"
            />
            <text
              x={getCentroid(counterPoly).x}
              y={getCentroid(counterPoly).y}
              textAnchor="middle"
              fill="#c084fc"
              className="text-[18px] font-semibold pointer-events-none"
            >
              Service Counter
            </text>
          </g>
        )}

        {queuePoly && (
          <g>
            <polygon
              points={pointsToString(queuePoly)}
              fill="rgba(59, 130, 246, 0.08)"
              stroke="rgba(59, 130, 246, 0.45)"
              strokeWidth="2"
              strokeDasharray="8 5"
            />
            <text
              x={getCentroid(queuePoly).x}
              y={getCentroid(queuePoly).y}
              textAnchor="middle"
              fill="#60a5fa"
              className="text-[18px] font-semibold pointer-events-none"
            >
              Queue Zone
            </text>
          </g>
        )}

        {entrancePoly && (
          <g>
            <polygon
              points={pointsToString(entrancePoly)}
              fill="rgba(234, 179, 8, 0.08)"
              stroke="rgba(234, 179, 8, 0.45)"
              strokeWidth="2"
              strokeDasharray="8 5"
            />
            <text
              x={getCentroid(entrancePoly).x}
              y={getCentroid(entrancePoly).y}
              textAnchor="middle"
              fill="#facc15"
              className="text-[18px] font-semibold pointer-events-none"
            >
              Entrance Zone
            </text>
          </g>
        )}

        {/* Configured Calibrated Dining Tables */}
        {tables.map((table) => {
          const liveData = tableStates[table.id] || {};
          const currentState = liveData.current_state || 'VACANT';
          const occupantCount = liveData.occupant_count ?? 0;
          const tablewareDetected = liveData.tableware_detected ?? false;
          const occDurationSec = liveData.occupancy_duration_sec ?? 0;
          const capacity = table.max_capacity ?? table.capacity ?? 2;
          const isSelected = selectedTableId === table.id;
          const isHovered = hoveredTable === table.id;
          const style = getTableStyle(currentState, isSelected, isHovered);
          const center = getCentroid(table.polygon);

          return (
            <g
              key={table.id}
              className="cursor-pointer transition-all duration-150"
              onClick={() => onSelectTable && onSelectTable(table.id)}
              onMouseEnter={() => setHoveredTable(table.id)}
              onMouseLeave={() => setHoveredTable(null)}
            >
              <polygon
                points={pointsToString(table.polygon)}
                fill={style.fill}
                stroke={style.stroke}
                strokeWidth={style.strokeWidth}
                strokeLinejoin="round"
              />

              {/* Table ID */}
              <text
                x={center.x}
                y={center.y - 22}
                textAnchor="middle"
                fill={isLight ? '#0f172a' : '#ffffff'}
                className="text-[22px] font-bold pointer-events-none"
              >
                {table.id.toUpperCase().replace('_', ' ')}
              </text>

              {/* State Label */}
              <text
                x={center.x}
                y={center.y + 8}
                textAnchor="middle"
                fill={style.textFill}
                className="text-[16px] font-bold font-mono pointer-events-none"
              >
                {style.badgeLabel}
              </text>

              {/* Occupant Count & Cue Indicator */}
              <text
                x={center.x}
                y={center.y + 34}
                textAnchor="middle"
                fill={isLight ? '#334155' : '#cbd5e1'}
                className="text-[14px] font-mono pointer-events-none"
              >
                {occupantCount}/{capacity} Seated{tablewareDetected ? ' • Cues' : ''}
              </text>

              {/* Live Occupancy Duration if Occupied */}
              {currentState !== 'VACANT' && occDurationSec > 0 && (
                <text
                  x={center.x}
                  y={center.y + 56}
                  textAnchor="middle"
                  fill={isLight ? '#475569' : '#94a3b8'}
                  className="text-[13px] font-mono pointer-events-none"
                >
                  {formatDurationShort(occDurationSec)}
                </text>
              )}
            </g>
          );
        })}
      </svg>

      {/* Crisp Color Legend Overlay */}
      <div className="mt-3 flex flex-wrap items-center gap-3 px-1 text-[11px]">
        <span className="flex items-center gap-1.5 text-emerald-400 font-medium">
          <span className="w-2.5 h-2.5 rounded-sm bg-emerald-500/30 border border-emerald-500" /> Vacant
        </span>
        <span className="flex items-center gap-1.5 text-rose-400 font-medium">
          <span className="w-2.5 h-2.5 rounded-sm bg-rose-500/30 border border-rose-500" /> Occupied
        </span>
        <span className="flex items-center gap-1.5 text-amber-400 font-medium">
          <span className="w-2.5 h-2.5 rounded-sm bg-amber-500/30 border border-amber-500" /> Waiting (Est.)
        </span>
        <span className="flex items-center gap-1.5 text-sky-400 font-medium">
          <span className="w-2.5 h-2.5 rounded-sm bg-sky-500/30 border border-sky-500" /> Dining (Est.)
        </span>
        <span className="flex items-center gap-1.5 text-slate-400 font-medium">
          <span className="w-2.5 h-2.5 rounded-sm bg-slate-500/30 border border-slate-500" /> Unknown
        </span>
        {queuePoly && (
          <span className="flex items-center gap-1.5 text-blue-400 font-medium">
            <span className="w-2.5 h-2.5 rounded-sm bg-blue-500/30 border border-blue-500" /> Queue Zone
          </span>
        )}
        {entrancePoly && (
          <span className="flex items-center gap-1.5 text-yellow-400 font-medium">
            <span className="w-2.5 h-2.5 rounded-sm bg-yellow-500/30 border border-yellow-500" /> Entrance
          </span>
        )}
      </div>
    </div>
  );
}
