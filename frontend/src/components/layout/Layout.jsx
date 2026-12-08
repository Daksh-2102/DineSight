import React, { useState } from 'react';
import { Sidebar } from './Sidebar';
import { Navbar } from './Navbar';

export function Layout({ children, onRefresh }) {
  const [sidebarOpen, setSidebarOpen] = useState(false);

  return (
    <div className="flex h-screen bg-[#070b14] text-slate-100 overflow-hidden">
      <Sidebar isOpen={sidebarOpen} onClose={() => setSidebarOpen(false)} />
      <div className="flex flex-col flex-1 min-w-0 overflow-hidden relative">
        {/* Subtle ambient top horizon wash */}
        <div className="pointer-events-none absolute inset-x-0 top-0 h-72 bg-[radial-gradient(ellipse_at_top,_rgba(37,99,235,0.10),_transparent_70%)]" />
        <Navbar onRefresh={onRefresh} onOpenMenu={() => setSidebarOpen(true)} />
        <main className="relative flex-1 overflow-y-auto p-5 md:p-8">
          <div className="max-w-7xl mx-auto space-y-6 pb-8">
            {children}
          </div>
        </main>
      </div>
    </div>
  );
}
