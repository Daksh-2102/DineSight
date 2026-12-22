import React from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { SystemProvider, useSystem } from './context/SystemContext';
import { ErrorBoundary } from './components/common/ErrorBoundary';
import { Layout } from './components/layout/Layout';
import { Login } from './pages/Login';
import { Overview } from './pages/Overview';
import { FloorPlan } from './pages/FloorPlan';
import { LiveMonitor } from './pages/LiveMonitor';
import { QueueMonitoring } from './pages/QueueMonitoring';
import { TableManagement } from './pages/TableManagement';
import { Analytics } from './pages/Analytics';
import { Alerts } from './pages/Alerts';
import { Settings } from './pages/Settings';
import { RestaurantIntelligence } from './pages/RestaurantIntelligence';
import { BatchEvaluation } from './pages/BatchEvaluation';
import { RoleAnnotation } from './pages/RoleAnnotation';
import { EventIntelligence } from './pages/EventIntelligence';
import { WaiterAnalytics } from './pages/WaiterAnalytics';
import { VideoSearch } from './pages/VideoSearch';
import { Incidents } from './pages/Incidents';
import { CrmInsights } from './pages/CrmInsights';

function ProtectedAppRoutes() {
  const { isAuthenticated, authChecking, user } = useSystem();
  const isAdminOnly = user?.role === 'administrator';

  if (authChecking) {
    return (
      <div className="min-h-screen bg-slate-950 flex items-center justify-center text-xs text-slate-400">
        Verifying session...
      </div>
    );
  }

  if (!isAuthenticated) {
    return <Login />;
  }

  return (
    <Layout>
      <Routes>
        {isAdminOnly ? (
          <>
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<Navigate to="/settings" replace />} />
          </>
        ) : (
          <>
            <Route path="/" element={<Overview />} />
            <Route path="/floorplan" element={<FloorPlan />} />
            <Route path="/monitor" element={<LiveMonitor />} />
            <Route path="/queue" element={<QueueMonitoring />} />
            <Route path="/tables" element={<TableManagement />} />
            <Route path="/analytics" element={<Analytics />} />
            <Route path="/intelligence" element={<RestaurantIntelligence />} />
            <Route path="/batch" element={<BatchEvaluation />} />
            <Route path="/annotate" element={<RoleAnnotation />} />
            <Route path="/events" element={<EventIntelligence />} />
            <Route path="/waiters" element={<WaiterAnalytics />} />
            <Route path="/search" element={<VideoSearch />} />
            <Route path="/incidents" element={<Incidents />} />
            <Route path="/crm" element={<CrmInsights />} />
            <Route path="/alerts" element={<Alerts />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </>
        )}
      </Routes>
    </Layout>
  );
}

export function App() {
  return (
    <ErrorBoundary>
      <SystemProvider>
        <BrowserRouter>
          <ProtectedAppRoutes />
        </BrowserRouter>
      </SystemProvider>
    </ErrorBoundary>
  );
}

export default App;
