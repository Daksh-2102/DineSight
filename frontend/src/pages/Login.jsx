import React, { useState } from 'react';
import { useSystem } from '../context/SystemContext';
import { Lock, User, Eye, ShieldCheck, AlertCircle, LogIn, Sun, Moon } from 'lucide-react';

export function Login() {
  const { login, isConnected, theme, toggleTheme } = useSystem();
  const [username, setUsername] = useState('owner');
  const [password, setPassword] = useState('');
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      await login(username, password);
    } catch (err) {
      setError(err.message || 'Authentication failed. Check username and password.');
    } finally {
      setLoading(false);
    }
  }

  function fillDemo(role) {
    setUsername(role);
    setPassword(role === 'owner' ? 'owner123' : 'manager123');
    setError(null);
  }

  return (
    <div className="min-h-screen bg-[#070b14] text-slate-100 flex items-center justify-center p-6 relative overflow-hidden">
      {/* Subtle architectural radial glow */}
      <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_top,_rgba(37,99,235,0.14),_transparent_55%)]" />

      {/* Top-right Theme Toggle */}
      <button
        type="button"
        onClick={toggleTheme}
        aria-label={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
        className="absolute top-5 right-5 z-20 flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-900/90 border border-slate-800 text-xs font-medium text-slate-300 hover:border-slate-700 transition-colors shadow-sm"
      >
        {theme === 'dark' ? (
          <>
            <Sun className="h-3.5 w-3.5 text-amber-400" />
            <span>Light Mode</span>
          </>
        ) : (
          <>
            <Moon className="h-3.5 w-3.5 text-blue-600" />
            <span>Dark Mode</span>
          </>
        )}
      </button>

      <div className="relative w-full max-w-md space-y-6">
        {/* Branding Header */}
        <div className="text-center space-y-2.5">
          <div className="inline-flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-blue-500 to-indigo-600 text-white shadow-xl shadow-blue-600/25 ring-1 ring-white/15 mx-auto">
            <Eye className="h-6 w-6" />
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-white">DineSight AI</h1>
          <p className="text-sm text-slate-400">
            Intelligent Restaurant Vision &amp; Operations Console
          </p>
        </div>

        {/* Login Card */}
        <form onSubmit={handleSubmit} className="ds-card p-6 sm:p-7 space-y-4">
          <div className="flex items-center justify-between text-xs pb-3.5 border-b border-slate-800/80">
            <span className="font-semibold text-slate-200 flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-blue-400" />
              Role-Based Sign-In
            </span>
            <span
              className={`px-2.5 py-0.5 rounded-full text-[10px] font-semibold tracking-wide ${
                isConnected
                  ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                  : 'bg-rose-500/15 text-rose-300 border border-rose-500/30'
              }`}
            >
              API: {isConnected ? 'ONLINE' : 'OFFLINE'}
            </span>
          </div>

          {error && (
            <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 px-3.5 py-2.5 text-xs text-rose-300 flex items-center gap-2">
              <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
              <span>{error}</span>
            </div>
          )}

          <div className="space-y-1.5">
            <label htmlFor="login-username" className="block text-xs font-medium text-slate-300">Username</label>
            <div className="relative">
              <User className="h-4 w-4 text-slate-500 absolute left-3.5 top-3" />
              <input
                id="login-username"
                type="text"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                required
                placeholder="owner or manager"
                className="w-full rounded-xl bg-slate-900/90 border border-slate-800 pl-10 pr-3.5 py-2.5 text-sm text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus:border-blue-500 transition-colors"
              />
            </div>
          </div>

          <div className="space-y-1.5">
            <label htmlFor="login-password" className="block text-xs font-medium text-slate-300">Password</label>
            <div className="relative">
              <Lock className="h-4 w-4 text-slate-500 absolute left-3.5 top-3" />
              <input
                id="login-password"
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                placeholder="Enter password"
                className="w-full rounded-xl bg-slate-900/90 border border-slate-800 pl-10 pr-3.5 py-2.5 text-sm text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus:border-blue-500 transition-colors"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 py-2.5 text-xs font-semibold text-white flex items-center justify-center gap-2 shadow-lg shadow-blue-600/20 transition-all"
          >
            <LogIn className="h-4 w-4" />
            {loading ? 'Signing In...' : 'Sign In to Console'}
          </button>

          {/* Local Prototype Quick Fill */}
          <div className="pt-3.5 border-t border-slate-800/80 space-y-2.5">
            <p className="text-[11px] text-slate-400">
              Quick-fill local role credentials (PBKDF2-SHA256):
            </p>
            <div className="grid grid-cols-2 gap-2.5">
              <button
                type="button"
                onClick={() => fillDemo('owner')}
                className="rounded-xl bg-slate-900/80 hover:bg-slate-800/90 border border-slate-800 hover:border-blue-500/40 px-3 py-2.5 text-left transition-all"
              >
                <div className="text-[11px] font-bold text-blue-400">Owner Role</div>
                <div className="text-[10px] text-slate-400 font-mono mt-0.5">owner / owner123</div>
              </button>
              <button
                type="button"
                onClick={() => fillDemo('manager')}
                className="rounded-xl bg-slate-900/80 hover:bg-slate-800/90 border border-slate-800 hover:border-emerald-500/40 px-3 py-2.5 text-left transition-all"
              >
                <div className="text-[11px] font-bold text-emerald-400">Manager Role</div>
                <div className="text-[10px] text-slate-400 font-mono mt-0.5">
                  manager / manager123
                </div>
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
