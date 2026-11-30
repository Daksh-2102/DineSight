import React from 'react';

export function MetricCard({ 
  title, 
  value, 
  subtitle, 
  icon: Icon, 
  color = 'blue', 
  trend = null,
  loading = false 
}) {
  const colorStyles = {
    blue: {
      iconBg: 'bg-blue-500/10 text-blue-400 border-blue-500/20',
      border: 'hover:border-blue-500/30',
    },
    emerald: {
      iconBg: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20',
      border: 'hover:border-emerald-500/30',
    },
    rose: {
      iconBg: 'bg-rose-500/10 text-rose-400 border-rose-500/20',
      border: 'hover:border-rose-500/30',
    },
    amber: {
      iconBg: 'bg-amber-500/10 text-amber-400 border-amber-500/20',
      border: 'hover:border-amber-500/30',
    },
    purple: {
      iconBg: 'bg-purple-500/10 text-purple-400 border-purple-500/20',
      border: 'hover:border-purple-500/30',
    },
  }[color] || {
    iconBg: 'bg-slate-800 text-slate-400 border-slate-700',
    border: 'hover:border-slate-700',
  };

  return (
    <div className={`relative overflow-hidden rounded-xl bg-slate-800/60 border border-slate-700/60 p-5 shadow-sm backdrop-blur transition-all ${colorStyles.border}`}>
      <div className="flex items-start justify-between">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">{title}</p>
          {loading ? (
            <div className="mt-2 h-8 w-24 animate-pulse rounded bg-slate-700" />
          ) : (
            <h3 className="mt-1 text-2xl font-bold tracking-tight text-white">{value}</h3>
          )}
          {subtitle && (
            <p className="mt-1 text-xs text-slate-400 flex items-center gap-1.5">
              {subtitle}
            </p>
          )}
        </div>
        {Icon && (
          <div className={`rounded-lg border p-2.5 ${colorStyles.iconBg}`}>
            <Icon className="h-5 w-5" />
          </div>
        )}
      </div>

      {trend && (
        <div className="mt-3 pt-3 border-t border-slate-700/40 text-xs flex items-center justify-between text-slate-400">
          <span>{trend.label}</span>
          <span className={trend.positive ? 'text-emerald-400 font-medium' : 'text-slate-400'}>
            {trend.value}
          </span>
        </div>
      )}
    </div>
  );
}
