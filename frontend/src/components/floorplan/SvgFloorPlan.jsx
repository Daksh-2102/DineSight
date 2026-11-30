import React, { useState } from 'react';
import { StatusBadge } from '../common/StatusBadge';
import { Users, Utensils, Clock } from 'lucide-react';

// Exact normalized ROI geometries from config/rois.json (0.0 to 1.0)
const ROI_LAYOUT = {
  tables: [
    {
      id: 'table_1',
      name: 'Table 1 (Foreground)',
      polygon: [[0.35, 0.66], [0.64, 0.66], [0.64, 0.98], [0.35, 0.98]],
      capacity: 4,
    },
    {
      id: 'table_2',
      name: 'Table 2 (Center)',
      polygon: [[0.30, 0.42], [0.62, 0.42], [0.62, 0.66], [0.30, 0.66]],
      capacity: 2,
    },
    {
      id: 'table_3',
      name: 'Table 3 (Left Booth FG)',
      polygon: [[0.05, 0.40], [0.34, 0.40], [0.34, 0.96], [0.05, 0.96]],
      capacity: 2,
    },
    {
      id: 'table_4',
      name: 'Table 4 (Left Booth BG)',
      polygon: [[0.12, 0.30], [0.34, 0.30], [0.34, 0.42], [0.12, 0.42]],
      capacity: 2,
    },
    {
      id: 'table_5',
      name: 'Table 5 (Back Center)',
      polygon: [[0.48, 0.28], [0.68, 0.28], [0.68, 0.42], [0.48, 0.42]],
      capacity: 2,
    },
  ],
  zones: [
    {
      id: 'counter_zone',
      name: 'Service Counter',
      polygon: [[0.68, 0.30], [0.88, 0.30], [0.88, 0.62], [0.68, 0.62]],
      color: 'stroke-purple-500/40 fill-purple-500/10',
      labelColor: 'text-purple-400',
    },
    {
      id: 'queue_zone',
      name: 'Service Queue Zone',
      polygon: [[0.65, 0.38], [0.98, 0.38], [0.98, 0.98], [0.65, 0.98]],
      color: 'stroke-blue-500/40 fill-blue-500/10',
      labelColor: 'text-blue-400',
    },
    {
      id: 'entrance_zone',
      name: 'Entrance Zone',
      polygon: [[0.02, 0.05], [0.35, 0.05], [0.35, 0.32], [0.02, 0.32]],
      color: 'stroke-amber-500/40 fill-amber-500/10',
      labelColor: 'text-amber-400',
    },
  ],
  tripwire: [[0.02, 0.32], [0.35, 0.32]],
};

export function SvgFloorPlan({ tableStates = {}, selectedTableId, onSelectTable }) {
  const [hoveredTable, setHoveredTable] = useState(null);

  // Helper to convert normalized [[x, y], ...] to SVG polygon points string
  function pointsToString(polygon) {
    return polygon.map(([x, y]) => `${x * 1000},${y * 1000}`).join(' ');
  }

  // Calculate polygon centroid for label placement
  function getCentroid(polygon) {
    const x = polygon.reduce((sum, p) => sum + p[0], 0) / polygon.length;
    const y = polygon.reduce((sum, p) => sum + p[1], 0) / polygon.length;
    return { x: x * 1000, y: y * 1000 };
  }

  function getTableStyle(state, isSelected, isHovered) {
    const norm = (state || 'VACANT').toUpperCase();
    let base = {
      fill: 'rgba(16, 185, 129, 0.15)',
      stroke: 'rgba(16, 185, 129, 0.6)',
      text: 'text-emerald-400',
    };

    if (norm === 'OCCUPIED') {
      base = {
        fill: 'rgba(244, 63, 94, 0.18)',
        stroke: 'rgba(244, 63, 94, 0.7)',
        text: 'text-rose-400',
      };
    } else if (norm === 'WAITING_FOR_FOOD') {
      base = {
        fill: 'rgba(245, 158, 11, 0.18)',
        stroke: 'rgba(245, 158, 11, 0.7)',
        text: 'text-amber-400',
      };
    } else if (norm === 'DINING') {
      base = {
        fill: 'rgba(56, 189, 248, 0.18)',
        stroke: 'rgba(56, 189, 248, 0.7)',
        text: 'text-sky-400',
      };
    }

    if (isSelected) {
      base.stroke = '#3b82f6';
      base.strokeWidth = 4;
    } else if (isHovered) {
      base.strokeWidth = 3;
    } else {
      base.strokeWidth = 2;
    }

    return base;
  }

  return (
    <div className="relative w-full aspect-[4/3] max-h-[640px] bg-slate-950 rounded-2xl border border-slate-800 p-4 shadow-xl overflow-hidden select-none">
      <svg
        viewBox="0 0 1000 1000"
        className="w-full h-full"
        preserveAspectRatio="xMidYMid meet"
      >
        {/* Floor Grid Guidelines */}
        <defs>
          <pattern id="grid" width="50" height="50" patternUnits="userSpaceOnUse">
            <path d="M 50 0 L 0 0 0 50" fill="none" stroke="rgba(51, 65, 85, 0.2)" strokeWidth="1" />
          </pattern>
        </defs>
        <rect width="1000" height="1000" fill="url(#grid)" />

        {/* Operational Zones (Counter, Queue, Entrance) */}
        {ROI_LAYOUT.zones.map((zone) => {
          const center = getCentroid(zone.polygon);
          return (
            <g key={zone.id}>
              <polygon
                points={pointsToString(zone.polygon)}
                className={`${zone.color} stroke-dashed stroke-2`}
                strokeDasharray="6 4"
              />
              <text
                x={center.x}
                y={center.y}
                textAnchor="middle"
                className={`text-[22px] font-medium fill-slate-400/80 pointer-events-none`}
              >
                {zone.name}
              </text>
            </g>
          );
        })}

        {/* Entrance Tripwire Line */}
        <line
          x1={ROI_LAYOUT.tripwire[0][0] * 1000}
          y1={ROI_LAYOUT.tripwire[0][1] * 1000}
          x2={ROI_LAYOUT.tripwire[1][0] * 1000}
          y2={ROI_LAYOUT.tripwire[1][1] * 1000}
          stroke="#eab308"
          strokeWidth="4"
          strokeDasharray="8 4"
        />
        <text
          x={(ROI_LAYOUT.tripwire[0][0] + ROI_LAYOUT.tripwire[1][0]) * 500}
          y={(ROI_LAYOUT.tripwire[0][1] * 1000) - 10}
          textAnchor="middle"
          className="text-[18px] font-mono fill-amber-400 font-semibold"
        >
          TRIPWIRE
        </text>

        {/* Configured Dining Tables */}
        {ROI_LAYOUT.tables.map((table) => {
          const liveData = tableStates[table.id] || {};
          const currentState = liveData.current_state || 'VACANT';
          const occupantCount = liveData.occupant_count ?? 0;
          const tablewareDetected = liveData.tableware_detected ?? false;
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
                className="transition-colors"
              />

              {/* Table Name */}
              <text
                x={center.x}
                y={center.y - 20}
                textAnchor="middle"
                className="text-[26px] font-bold fill-white pointer-events-none drop-shadow"
              >
                {table.id.toUpperCase().replace('_', ' ')}
              </text>

              {/* State Pill */}
              <text
                x={center.x}
                y={center.y + 15}
                textAnchor="middle"
                className={`text-[20px] font-bold font-mono pointer-events-none ${
                  currentState === 'OCCUPIED' ? 'fill-rose-400' :
                  currentState === 'WAITING_FOR_FOOD' ? 'fill-amber-400' :
                  currentState === 'DINING' ? 'fill-sky-400' : 'fill-emerald-400'
                }`}
              >
                {currentState}
              </text>

              {/* Occupancy Indicator */}
              <text
                x={center.x}
                y={center.y + 45}
                textAnchor="middle"
                className="text-[18px] font-mono fill-slate-300 pointer-events-none"
              >
                {occupantCount} / {table.capacity} Seated
                {tablewareDetected ? ' • [🍽️]' : ''}
              </text>
            </g>
          );
        })}
      </svg>

      {/* Legend overlay */}
      <div className="absolute bottom-4 left-4 flex flex-wrap items-center gap-3 bg-slate-900/85 backdrop-blur px-3 py-2 rounded-xl border border-slate-800 text-xs">
        <span className="flex items-center gap-1.5 text-emerald-400 font-medium">
          <span className="w-2.5 h-2.5 rounded bg-emerald-500/30 border border-emerald-500" /> Vacant
        </span>
        <span className="flex items-center gap-1.5 text-rose-400 font-medium">
          <span className="w-2.5 h-2.5 rounded bg-rose-500/30 border border-rose-500" /> Occupied
        </span>
        <span className="flex items-center gap-1.5 text-amber-400 font-medium">
          <span className="w-2.5 h-2.5 rounded bg-amber-500/30 border border-amber-500" /> Waiting Food
        </span>
        <span className="flex items-center gap-1.5 text-sky-400 font-medium">
          <span className="w-2.5 h-2.5 rounded bg-sky-500/30 border border-sky-500" /> Dining
        </span>
      </div>
    </div>
  );
}
