import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  LayoutDashboard,
  Map,
  Activity,
  Users,
  UtensilsCrossed,
  BarChart3,
  Bell,
  Settings,
  Eye,
  ShieldCheck,
  X,
  BrainCircuit,
  Layers,
} from 'lucide-react';

const navItems = [
  { path: '/', label: 'Overview', icon: LayoutDashboard },
  { path: '/floorplan', label: 'Live Floor Plan', icon: Map },
  { path: '/monitor', label: 'Live Monitor', icon: Activity },
  { path: '/queue', label: 'Queue Monitoring', icon: Users },
  { path: '/tables', label: 'Table Management', icon: UtensilsCrossed },
  { path: '/analytics', label: 'Analytics & Reports', icon: BarChart3 },
  { path: '/intelligence', label: 'Scene Intelligence', icon: BrainCircuit },
  { path: '/batch', label: 'Batch Evaluation', icon: Layers },
  { path: '/alerts', label: 'Operational Alerts', icon: Bell },
  { path: '/settings', label: 'System Settings', icon: Settings },
];

export function Sidebar({ isOpen = false, onClose }) {
  return (
    <>
      {isOpen && (
        <div
          className="fixed inset-0 bg-black/65 backdrop-blur-sm z-40 md:hidden"
          onClick={onClose}
        />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-50 w-64 bg-[#080d1a] border-r border-slate-800/80 flex flex-col shrink-0 select-none transform transition-transform duration-200 md:static md:translate-x-0 ${
          isOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        {/* Brand header */}
        <div className="h-16 px-5 border-b border-slate-800/80 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-blue-500 to-indigo-600 flex items-center justify-center text-white shadow-lg shadow-blue-600/25 ring-1 ring-white/15">
              <Eye className="h-5 w-5" />
            </div>
            <div>
              <h1 className="font-bold text-sm tracking-tight text-white">DineSight AI</h1>
              <p className="text-[10px] text-blue-400/90 font-mono tracking-wider uppercase">
                Vision &amp; Analytics
              </p>
            </div>
          </div>
          {onClose && (
            <button
              onClick={onClose}
              className="md:hidden p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-900"
              aria-label="Close navigation menu"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>

        {/* Navigation menu */}
        <nav className="flex-1 px-3 py-5 space-y-1 overflow-y-auto">
          <div className="px-3 pb-2 text-[10px] font-semibold uppercase tracking-widest text-slate-500">
            Core Operations
          </div>
          {navItems.slice(0, 5).map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.path}
                to={item.path}
                end={item.path === '/'}
                onClick={() => onClose && onClose()}
                className={({ isActive }) =>
                  `group relative flex items-center gap-3 px-3 py-2.5 rounded-xl text-xs font-medium transition-all ${
                    isActive
                      ? 'bg-blue-600/15 text-blue-300 ring-1 ring-blue-500/30 shadow-sm'
                      : 'text-slate-400 hover:text-slate-100 hover:bg-slate-900/70'
                  }`
                }
              >
                {({ isActive }) => (
                  <>
                    {isActive && (
                      <span className="absolute left-0 top-2 bottom-2 w-1 rounded-r-full bg-blue-500" />
                    )}
                    <Icon
                      className={`h-4 w-4 shrink-0 transition-colors ${
                        isActive ? 'text-blue-400' : 'text-slate-500 group-hover:text-slate-300'
                      }`}
                    />
                    <span>{item.label}</span>
                  </>
                )}
              </NavLink>
            );
          })}

          <div className="px-3 pt-5 pb-2 text-[10px] font-semibold uppercase tracking-widest text-slate-500">
            Intelligence
          </div>
          {navItems.slice(5).map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.path}
                to={item.path}
                onClick={() => onClose && onClose()}
                className={({ isActive }) =>
                  `group relative flex items-center gap-3 px-3 py-2.5 rounded-xl text-xs font-medium transition-all ${
                    isActive
                      ? 'bg-blue-600/15 text-blue-300 ring-1 ring-blue-500/30 shadow-sm'
                      : 'text-slate-400 hover:text-slate-100 hover:bg-slate-900/70'
                  }`
                }
              >
                {({ isActive }) => (
                  <>
                    {isActive && (
                      <span className="absolute left-0 top-2 bottom-2 w-1 rounded-r-full bg-blue-500" />
                    )}
                    <Icon
                      className={`h-4 w-4 shrink-0 transition-colors ${
                        isActive ? 'text-blue-400' : 'text-slate-500 group-hover:text-slate-300'
                      }`}
                    />
                    <span>{item.label}</span>
                  </>
                )}
              </NavLink>
            );
          })}
        </nav>

        {/* Footer Privacy & Engine Card */}
        <div className="p-3.5 border-t border-slate-800/80 bg-slate-950/70">
          <div className="rounded-xl bg-slate-900/70 border border-slate-800/80 p-3 space-y-1.5">
            <div className="text-[11px] text-slate-300 font-medium flex items-center justify-between">
              <span className="flex items-center gap-1.5">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
                Privacy-by-Design
              </span>
              <span className="font-mono text-[10px] text-slate-500">v1.0</span>
            </div>
            <p className="text-[10px] text-slate-500 leading-snug">
              Local edge inference • Zero biometric storage
            </p>
          </div>
        </div>
      </aside>
    </>
  );
}
