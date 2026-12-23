import React from 'react';
import { ExplainHover } from './ExplainHover';

export function MetricCard({
  title,
  value,
  subtitle,
  icon: Icon,
  color = 'blue',
  trend = null,
  loading = false,
  explain = null,
}) {
  const colorStyles = {
    blue: {
      accent: 'from-blue-500/70 via-blue-400/20 to-transparent',
      iconBg: 'bg-blue-500/10 text-blue-400 ring-1 ring-blue-500/25',
      border: 'hover:border-blue-500/35',
    },
    emerald: {
      accent: 'from-emerald-500/70 via-emerald-400/20 to-transparent',
      iconBg: 'bg-emerald-500/10 text-emerald-400 ring-1 ring-emerald-500/25',
      border: 'hover:border-emerald-500/35',
    },
    rose: {
      accent: 'from-rose-500/70 via-rose-400/20 to-transparent',
      iconBg: 'bg-rose-500/10 text-rose-400 ring-1 ring-rose-500/25',
      border: 'hover:border-rose-500/35',
    },
    amber: {
      accent: 'from-amber-500/70 via-amber-400/20 to-transparent',
      iconBg: 'bg-amber-500/10 text-amber-400 ring-1 ring-amber-500/25',
      border: 'hover:border-amber-500/35',
    },
    purple: {
      accent: 'from-purple-500/70 via-purple-400/20 to-transparent',
      iconBg: 'bg-purple-500/10 text-purple-400 ring-1 ring-purple-500/25',
      border: 'hover:border-purple-500/35',
    },
  }[color] || {
    accent: 'from-slate-500/40 to-transparent',
    iconBg: 'bg-slate-800 text-slate-400 ring-1 ring-slate-700',
    border: 'hover:border-slate-700',
  };

  const cardBody = (
    <div
      className={`group relative overflow-hidden rounded-2xl bg-[#0b1120]/90 border border-slate-800/80 p-5 shadow-[inset_0_1px_0_0_rgba(255,255,255,0.03),0_10px_28px_-14px_rgba(0,0,0,0.75)] transition-all duration-200 hover:-translate-y-0.5 h-full ${colorStyles.border}`}
    >
      {/* Subtle top semantic hairline */}
      <div className={`absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r ${colorStyles.accent}`} />

      <div className="flex items-start justify-between gap-3 pr-5">
        <div className="min-w-0">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            {title}
          </p>
          {loading ? (
            <div className="mt-2.5 h-8 w-24 animate-pulse rounded-lg bg-slate-800" />
          ) : (
            <h3 className="mt-1.5 text-2xl sm:text-[28px] font-bold tracking-tight text-white tabular-metrics leading-tight">
              {value}
            </h3>
          )}
          {subtitle && (
            <p className="mt-1.5 text-xs sm:text-[13px] text-slate-400 leading-snug">{subtitle}</p>
          )}
        </div>
        {Icon && (
          <div className={`rounded-xl p-2.5 shrink-0 transition-transform duration-200 group-hover:scale-105 ${colorStyles.iconBg}`}>
            <Icon className="h-5 w-5" />
          </div>
        )}
      </div>

      {trend && (
        <div className="mt-4 pt-3 border-t border-slate-800/80 text-xs flex items-center justify-between text-slate-400">
          <span>{trend.label}</span>
          <span
            className={`font-medium tabular-metrics ${
              trend.positive ? 'text-emerald-400' : 'text-slate-300'
            }`}
          >
            {trend.value}
          </span>
        </div>
      )}
    </div>
  );

  return explain ? (
    <ExplainHover explain={explain} className="h-full">
      {cardBody}
    </ExplainHover>
  ) : (
    cardBody
  );
}
