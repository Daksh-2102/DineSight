import React from 'react';
import { useLocation } from 'react-router-dom';
import { useSystem } from '../../context/SystemContext';
import { Server, Video, RefreshCw, LogOut, UserCheck, PanelLeftClose, PanelLeftOpen, Film, Sun, Moon } from 'lucide-react';
import { NotificationBell } from './NotificationBell';

const ROUTE_TITLES = {
  '/': 'Operations Overview',
  '/floorplan': 'Live Floor Plan',
  '/monitor': 'Live Vision Monitor',
  '/queue': 'Queue Monitoring',
  '/tables': 'Table Management',
  '/analytics': 'Analytics & Reports',
  '/events': 'Event Intelligence Timeline',
  '/waiters': 'Waiter Analytics, WSQI & RSQI',
  '/search': 'Intelligent Video Search',
  '/incidents': 'Incident Detection & Verification',
  '/crm': 'Customer Feedback & CRM Insights',
  '/intelligence': 'Scene Intelligence',
  '/batch': 'Batch Evaluation',
  '/annotate': 'Role Crop Annotation',
  '/alerts': 'Operational Alerts',
  '/settings': 'System Settings',
};

export function Navbar({ onRefresh, sidebarOpen = true, onToggleSidebar }) {
  const {
    isConnected,
    isPipelineActive,
    videoStatus,
    sessions,
    activeSessionId,
    setActiveSessionId,
    lastSync,
    user,
    logout,
    theme,
    toggleTheme,
  } = useSystem();
  const location = useLocation();
  const pageTitle = ROUTE_TITLES[location.pathname] || 'Operations Console';
  const isPaused = Boolean(videoStatus?.is_paused);

  return (
    <header className="h-16 bg-[#080d1a]/85 backdrop-blur-md border-b border-slate-800/80 px-4 md:px-6 flex items-center justify-between shrink-0 z-30">
      {/* Left: Slider Sidebar Toggle + Active View Breadcrumb */}
      <div className="flex items-center gap-3 min-w-0">
        {onToggleSidebar && (
          <button
            onClick={onToggleSidebar}
            className="p-2 rounded-xl bg-slate-900 border border-slate-800 text-slate-300 hover:text-white hover:border-slate-700 transition-colors"
            title={sidebarOpen ? 'Slide sidebar closed' : 'Slide sidebar open'}
            aria-label={sidebarOpen ? 'Slide sidebar closed' : 'Slide sidebar open'}
          >
            {sidebarOpen ? (
              <PanelLeftClose className="h-4 w-4 text-blue-400" />
            ) : (
              <PanelLeftOpen className="h-4 w-4 text-blue-400" />
            )}
          </button>
        )}
        <div className="flex items-center gap-2 text-xs truncate">
          <span className="text-slate-500 hidden sm:inline">Console</span>
          <span className="text-slate-700 hidden sm:inline">/</span>
          <span className="font-semibold text-slate-200 truncate">{pageTitle}</span>
        </div>
      </div>

      {/* Right: Live Telemetry Pills & User Identity */}
      <div className="flex items-center gap-2.5">
        {/* Session Context Switcher */}
        {sessions.length > 0 && (
          <div className="hidden sm:flex items-center gap-1.5 rounded-xl bg-slate-900/90 border border-slate-800 px-2.5 py-1.5 text-xs">
            <Film className="h-3.5 w-3.5 text-blue-400 shrink-0" />
            <select
              value={activeSessionId || ''}
              onChange={(e) => setActiveSessionId(e.target.value || null)}
              aria-label="Active CCTV Session"
              className="bg-transparent text-slate-200 text-xs font-mono focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 rounded cursor-pointer pr-1 max-w-[140px] lg:max-w-none"
              title="Active CCTV Session"
            >
              {sessions.map((s) => (
                <option key={s.session_id} value={s.session_id} className="bg-slate-950 text-slate-200">
                  {s.session_id} ({s.status})
                </option>
              ))}
            </select>
          </div>
        )}

        {/* Backend DB Status */}
        <div className="flex items-center gap-2 rounded-xl bg-slate-900/90 border border-slate-800 px-3 py-1.5 text-xs">
          <Server className={`h-3.5 w-3.5 ${isConnected ? 'text-emerald-400' : 'text-rose-400'}`} />
          <span className="text-slate-400 hidden sm:inline">API:</span>
          <span className={`font-semibold ${isConnected ? 'text-emerald-400' : 'text-rose-400'}`}>
            {isConnected ? 'ONLINE' : 'OFFLINE'}
          </span>
        </div>

        {/* CV Pipeline Status */}
        <div className="flex items-center gap-2 rounded-xl bg-slate-900/90 border border-slate-800 px-3 py-1.5 text-xs">
          <Video className={`h-3.5 w-3.5 ${isPipelineActive ? 'text-emerald-400' : 'text-amber-400'}`} />
          <span className="text-slate-400 hidden sm:inline">Vision:</span>
          <span
            className={`font-semibold flex items-center gap-1.5 ${
              isPaused ? 'text-amber-300' : isPipelineActive ? 'text-emerald-400' : 'text-amber-400'
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                isPaused ? 'bg-amber-400' : isPipelineActive ? 'bg-emerald-400 animate-ping' : 'bg-amber-400'
              }`}
            />
            {isPaused ? 'PAUSED' : isPipelineActive ? 'LIVE' : 'IDLE'}
          </span>
        </div>

        {/* Sync Timestamp */}
        {lastSync && (
          <span className="text-[11px] text-slate-500 font-mono hidden xl:inline tabular-metrics px-1">
            {lastSync.toLocaleTimeString()}
          </span>
        )}

        {/* Live Notifications Bell & Urgent Toast */}
        <NotificationBell />

        {/* Authenticated User Role Pill */}
        {user && (
          <div className="flex items-center gap-2 rounded-xl bg-slate-900/90 border border-slate-800 px-2.5 py-1.5 text-xs">
            <UserCheck className="h-3.5 w-3.5 text-blue-400" />
            <span className="text-slate-200 font-medium hidden sm:inline">{user.username}</span>
            <span
              className={`px-1.5 py-0.5 rounded-md text-[10px] font-bold uppercase tracking-wider ${
                user.role === 'owner'
                  ? 'bg-blue-500/20 text-blue-300 ring-1 ring-blue-500/30'
                  : 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/30'
              }`}
            >
              {user.role}
            </span>
          </div>
        )}

        {/* Theme Switcher (Light / Dark Mode) */}
        <button
          onClick={toggleTheme}
          title={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
          aria-label={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
          className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-slate-900/90 border border-slate-800 text-xs font-medium text-slate-300 hover:text-white hover:border-slate-700 transition-colors"
        >
          {theme === 'dark' ? (
            <>
              <Sun className="h-3.5 w-3.5 text-amber-400" />
              <span className="hidden md:inline">Light</span>
            </>
          ) : (
            <>
              <Moon className="h-3.5 w-3.5 text-blue-600" />
              <span className="hidden md:inline">Dark</span>
            </>
          )}
        </button>

        {/* Manual Refresh */}
        {onRefresh && (
          <button
            onClick={onRefresh}
            title="Refresh active view"
            className="p-2 rounded-xl bg-slate-900/90 border border-slate-800 text-slate-400 hover:text-slate-100 hover:border-slate-700 transition-colors"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        )}

        {/* Sign Out */}
        {user && (
          <button
            onClick={logout}
            title="Sign out"
            className="p-2 rounded-xl bg-slate-900/90 border border-slate-800 text-slate-400 hover:text-rose-400 hover:border-rose-500/40 transition-colors"
          >
            <LogOut className="h-3.5 w-3.5" />
          </button>
        )}
      </div>
    </header>
  );
}
