import React, { useEffect, useState } from 'react';
import { supervisorService } from '../services/supervisorService';
import { useSystem } from '../context/SystemContext';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { MetricCard } from '../components/common/MetricCard';
import { Database, Upload, AlertCircle, CheckCircle2 } from 'lucide-react';

export function CrmInsights() {
  const { isOwner } = useSystem();
  const [data, setData] = useState(null);
  const [csvText, setCsvText] = useState(
    'customer_id,record_type,table_id,rating,summary,timestamp\nguest_101,complaint,T2,2,Slow first water service,2026-12-21T12:00:00Z'
  );
  const [msg, setMsg] = useState(null);
  const [error, setError] = useState(null);
  const [loadingSample, setLoadingSample] = useState(false);

  const handleLoadSample = async () => {
    setLoadingSample(true);
    setMsg(null);
    setError(null);
    try {
      const res = await supervisorService.loadSampleCrm();
      setMsg(
        `Enabled CRM & imported ${res.imported} anonymized sample feedback record(s) matched to recent table events.`
      );
      await load();
    } catch (err) {
      setError(err.message || 'Failed to load sample CRM data.');
    } finally {
      setLoadingSample(false);
    }
  };

  const load = async () => {
    setError(null);
    try {
      const res = await supervisorService.getCrmInsights(30);
      setData(res);
    } catch (err) {
      setError(err.message || 'Failed to load CRM insights.');
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleToggleCrm = async (enabled) => {
    try {
      await supervisorService.updateRetention({ crm_enabled: enabled });
      setMsg(`Optional CRM adapter ${enabled ? 'enabled' : 'disabled'}.`);
      await load();
    } catch (err) {
      setError(err.message || 'Failed to update CRM status.');
    }
  };

  const handleImport = async (e) => {
    e.preventDefault();
    setMsg(null);
    setError(null);
    try {
      const res = await supervisorService.importCrmCsv(csvText, 'manual_csv_import');
      setMsg(`Imported ${res.imported} pseudonymized CRM record(s) (status: ${res.status}).`);
      await load();
    } catch (err) {
      setError(err.message || 'CSV import failed.');
    }
  };

  const sizes = data?.sample_sizes || {};

  return (
    <div className="space-y-6">
      <div className="ds-card p-6 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-lg font-bold tracking-tight flex items-center gap-2">
            <Database className="h-5 w-5 text-blue-400" />
            Guest Reviews &amp; CRM Feedback
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Optional feedback import that links guest ratings with table wait times — names and emails are hashed for privacy.
          </p>
        </div>
        {isOwner && data && (
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={handleLoadSample}
              disabled={loadingSample}
              className="px-3.5 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-xs font-semibold text-white"
            >
              {loadingSample ? 'Loading Sample...' : 'Load Anonymized Sample'}
            </button>
            <button
              onClick={() => handleToggleCrm(!data.enabled)}
              className={`px-4 py-2 rounded-xl text-xs font-semibold ${
                data.enabled
                  ? 'bg-rose-500/20 text-rose-300 hover:bg-rose-500/30'
                  : 'bg-blue-600 text-white hover:bg-blue-500'
              }`}
            >
              {data.enabled ? 'Disable CRM Module' : 'Enable Optional CRM Module'}
            </button>
          </div>
        )}
      </div>

      {error && <ErrorBanner message={error} onRetry={load} />}
      {msg && (
        <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/30 p-3 text-xs text-emerald-300 flex items-center gap-2">
          <CheckCircle2 className="h-4 w-4" />
          {msg}
        </div>
      )}

      {data && !data.enabled ? (
        <div className="ds-card p-8 text-center space-y-3">
          <AlertCircle className="h-8 w-8 text-slate-400 mx-auto" />
          <h2 className="text-sm font-semibold">Optional CRM Adapter Disabled by Default</h2>
          <p className="text-xs text-slate-400 max-w-md mx-auto">
            {data.message} Core video analytics, table occupancy, WSQI/RSQI, search, and incidents operate independently.
          </p>
          {isOwner && (
            <button
              onClick={handleLoadSample}
              disabled={loadingSample}
              className="mt-2 px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white"
            >
              {loadingSample ? 'Loading Sample...' : 'Enable & Load Sample Feedback'}
            </button>
          )}
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
            <MetricCard title="Total Records" value={sizes.total_records ?? 0} icon={Database} />
            <MetricCard title="Feedback" value={sizes.feedback ?? 0} icon={Database} />
            <MetricCard title="Complaints" value={sizes.complaints ?? 0} icon={AlertCircle} />
            <MetricCard title="Average Rating" value={data?.avg_rating ?? 'N/A'} subtitle="Out of 5.0" icon={Database} />
          </div>

          {isOwner && (
            <form onSubmit={handleImport} className="ds-card p-5 space-y-3">
              <h2 className="text-sm font-semibold flex items-center gap-2">
                <Upload className="h-4 w-4 text-blue-400" />
                Import Pseudonymized CRM CSV (Owner Only)
              </h2>
              <textarea
                rows={4}
                value={csvText}
                onChange={(e) => setCsvText(e.target.value)}
                className="w-full bg-slate-900 border border-slate-700 rounded-xl p-3 text-xs font-mono"
              />
              <button type="submit" className="px-4 py-2 rounded-xl bg-blue-600 text-xs font-semibold text-white">
                Import &amp; Pseudonymize CSV
              </button>
            </form>
          )}

          <div className="ds-card p-6 space-y-3">
            <h2 className="text-base font-bold">Feedback Matched to Camera Events</h2>
            <p className="text-xs text-amber-300">{data?.disclaimer}</p>
            {(data?.associations || []).length === 0 ? (
              <p className="text-sm text-slate-500 py-4">No guest feedback loaded yet — click &ldquo;Load Anonymized Sample&rdquo; above to preview.</p>
            ) : (
              <div className="space-y-2.5 text-sm">
                {data.associations.map((a) => (
                  <div key={a.crm_id} className="rounded-xl bg-slate-900/70 border border-slate-800 p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                    <div>
                      <span className="font-semibold text-blue-300 capitalize">{a.record_type}</span>
                      {a.table_id ? <span className="text-slate-300"> • Table {a.table_id}</span> : null}
                      <span className="text-xs text-slate-500 font-mono ml-2">({a.pseudonym_key})</span>
                      <div className="text-xs text-slate-400 mt-0.5">{a.sample_note}</div>
                    </div>
                    <div className="text-left sm:text-right text-xs font-medium text-slate-300">
                      <div>Camera Events: <span className="font-bold">{a.associated_event_count}</span></div>
                      <div>Incidents: <span className="font-bold">{a.associated_incident_count}</span></div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
