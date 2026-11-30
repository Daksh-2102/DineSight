import React from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { SystemProvider } from './context/SystemContext';
import { Layout } from './components/layout/Layout';
import { Overview } from './pages/Overview';
import { FloorPlan } from './pages/FloorPlan';
import { LiveMonitor } from './pages/LiveMonitor';
import { QueueMonitoring } from './pages/QueueMonitoring';
import { TableManagement } from './pages/TableManagement';
import { Analytics } from './pages/Analytics';
import { Alerts } from './pages/Alerts';
import { Settings } from './pages/Settings';

export function App() {
  return (
    <SystemProvider>
      <BrowserRouter>
        <Layout>
          <Routes>
            <Route path="/" element={<Overview />} />
            <Route path="/floorplan" element={<FloorPlan />} />
            <Route path="/monitor" element={<LiveMonitor />} />
            <Route path="/queue" element={<QueueMonitoring />} />
            <Route path="/tables" element={<TableManagement />} />
            <Route path="/analytics" element={<Analytics />} />
            <Route path="/alerts" element={<Alerts />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Layout>
      </BrowserRouter>
    </SystemProvider>
  );
}

export default App;
