import React from 'react';

export function StatusBadge({ state, size = 'md' }) {
  const normState = (state || 'UNKNOWN').toUpperCase();

  const config = {
    VACANT: {
      label: 'VACANT',
      classes: 'bg-emerald-500/12 border-emerald-500/35 text-emerald-300',
      dot: 'bg-emerald-400',
    },
    OCCUPIED: {
      label: 'OCCUPIED',
      classes: 'bg-rose-500/12 border-rose-500/35 text-rose-300',
      dot: 'bg-rose-400',
    },
    WAITING_FOR_FOOD: {
      label: 'EST. WAITING',
      classes: 'bg-amber-500/12 border-amber-500/35 text-amber-300',
      dot: 'bg-amber-400',
    },
    DINING: {
      label: 'EST. DINING',
      classes: 'bg-sky-500/12 border-sky-500/35 text-sky-300',
      dot: 'bg-sky-400',
    },
    UNKNOWN: {
      label: 'UNKNOWN',
      classes: 'bg-slate-700/30 border-slate-600/45 text-slate-300',
      dot: 'bg-slate-400',
    },
  }[normState] || {
    label: normState,
    classes: 'bg-slate-700/30 border-slate-600/45 text-slate-300',
    dot: 'bg-slate-400',
  };

  const sizeClasses =
    size === 'sm'
      ? 'px-2 py-0.5 text-[11px] font-medium'
      : size === 'lg'
        ? 'px-3 py-1 text-xs font-semibold'
        : 'px-2.5 py-0.5 text-[11px] font-semibold';

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border tracking-wide ${config.classes} ${sizeClasses}`}
    >
      <span className={`w-1.5 h-1.5 rounded-full ${config.dot}`} />
      {config.label}
    </span>
  );
}
