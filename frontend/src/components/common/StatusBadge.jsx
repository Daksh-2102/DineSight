import React from 'react';

export function StatusBadge({ state, size = 'md' }) {
  const normState = (state || 'UNKNOWN').toUpperCase();

  const config = {
    VACANT: {
      label: 'VACANT',
      classes: 'bg-emerald-500/15 border-emerald-500/40 text-emerald-400',
      dot: 'bg-emerald-400',
    },
    OCCUPIED: {
      label: 'OCCUPIED',
      classes: 'bg-rose-500/15 border-rose-500/40 text-rose-400',
      dot: 'bg-rose-400',
    },
    WAITING_FOR_FOOD: {
      label: 'WAITING FOOD',
      classes: 'bg-amber-500/15 border-amber-500/40 text-amber-400',
      dot: 'bg-amber-400',
    },
    DINING: {
      label: 'DINING',
      classes: 'bg-sky-500/15 border-sky-500/40 text-sky-400',
      dot: 'bg-sky-400',
    },
    UNKNOWN: {
      label: 'UNKNOWN',
      classes: 'bg-slate-700/30 border-slate-600/40 text-slate-400',
      dot: 'bg-slate-400',
    },
  }[normState] || {
    label: normState,
    classes: 'bg-slate-700/30 border-slate-600/40 text-slate-400',
    dot: 'bg-slate-400',
  };

  const sizeClasses = size === 'sm' 
    ? 'px-2 py-0.5 text-xs' 
    : size === 'lg' 
      ? 'px-3 py-1.5 text-sm font-semibold' 
      : 'px-2.5 py-1 text-xs font-medium';

  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border ${config.classes} ${sizeClasses}`}>
      <span className={`w-1.5 h-1.5 rounded-full ${config.dot} animate-pulse`} />
      {config.label}
    </span>
  );
}
