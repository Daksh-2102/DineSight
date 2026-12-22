import React, { useEffect, useState, useRef } from 'react';
import { supervisorService } from '../../services/supervisorService';
import { useSystem } from '../../context/SystemContext';
import { ErrorBanner } from '../common/ErrorBanner';
import {
  Mic,
  MicOff,
  Send,
  Volume2,
  CheckCircle2,
  AlertTriangle,
  Clock,
  Utensils,
} from 'lucide-react';

const PRESET_COMMANDS = [
  { label: 'Order Food', text: 'We would like to order two burgers and one cola' },
  { label: 'Water & Napkins', text: 'Please bring fresh water and napkins to our table' },
  { label: 'Call Waiter', text: 'Excuse me, please send our waiter over' },
  { label: 'Request Bill', text: 'Can we have the bill and card machine please' },
  { label: 'Urgent Complaint', text: 'We have been waiting too long, call the manager' },
];

export function VoiceBoxPanel() {
  const { activeSessionId } = useSystem();
  const [devices, setDevices] = useState([]);
  const [requests, setRequests] = useState([]);
  const [summary, setSummary] = useState({});
  const [selectedTable, setSelectedTable] = useState('T1');
  const [transcript, setTranscript] = useState('');
  const [listening, setListening] = useState(false);
  const [sending, setSending] = useState(false);
  const [statusMsg, setStatusMsg] = useState(null);
  const [error, setError] = useState(null);
  const recognitionRef = useRef(null);

  const loadVoiceState = async () => {
    setError(null);
    try {
      const [devRes, reqRes] = await Promise.all([
        supervisorService.getVoiceDevices(activeSessionId),
        supervisorService.getVoiceRequests(),
      ]);
      const devs = devRes?.devices || [];
      setDevices(devs);
      if (devs.length > 0 && !devs.some((d) => d.table_id === selectedTable)) {
        setSelectedTable(devs[0].table_id);
      }
      setRequests(reqRes?.requests || []);
      setSummary(reqRes?.summary || {});
    } catch (err) {
      setError(err.message || 'Failed to load IoT Table Voice Box state.');
    }
  };

  useEffect(() => {
    loadVoiceState();
  }, [activeSessionId]);

  const sendCommand = async (rawText, mode = 'iot_voice_box') => {
    const clean = (rawText || '').trim();
    if (!clean) return;
    setSending(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await supervisorService.submitVoiceCommand({
        table_id: selectedTable,
        transcript: clean,
        session_id: activeSessionId,
        camera_id: 'cam_main',
        source_mode: mode,
      });
      setTranscript('');
      setStatusMsg(
        res.escalated_incident_id
          ? `${res.device_id} logged ${res.intent} AND escalated incident ${res.escalated_incident_id} to Manager!`
          : `${res.device_id} received [${res.intent}]: ${res.summary}`
      );
      await loadVoiceState();
    } catch (err) {
      setError(err.message || 'Failed to submit table voice command.');
    } finally {
      setSending(false);
    }
  };

  const handleMicToggle = () => {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      setError('Browser Web Speech API unavailable in this environment — type or pick a quick preset command below.');
      return;
    }
    if (listening && recognitionRef.current) {
      recognitionRef.current.stop();
      setListening(false);
      return;
    }
    setError(null);
    const rec = new SpeechRec();
    rec.lang = 'en-US';
    rec.interimResults = false;
    rec.maxAlternatives = 1;
    rec.onresult = (e) => {
      const spoken = e.results?.[0]?.[0]?.transcript || '';
      setTranscript(spoken);
      setListening(false);
      if (spoken) sendCommand(spoken, 'web_speech_mic');
    };
    rec.onerror = () => {
      setListening(false);
      setError('Microphone capture interrupted or blocked — type or click a preset command.');
    };
    rec.onend = () => setListening(false);
    recognitionRef.current = rec;
    setListening(true);
    rec.start();
  };

  const handleStatusUpdate = async (requestId, nextStatus) => {
    setError(null);
    try {
      await supervisorService.updateVoiceRequestStatus(requestId, nextStatus);
      await loadVoiceState();
    } catch (err) {
      setError(err.message || 'Failed to update voice request.');
    }
  };

  return (
    <div className="space-y-5">
      {error && <ErrorBanner message={error} onRetry={loadVoiceState} />}
      {statusMsg && (
        <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/30 p-3 text-xs text-emerald-300 flex items-center gap-2">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{statusMsg}</span>
        </div>
      )}

      {/* Hardware Table Nodes + Summary */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <div className="ds-card p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold flex items-center gap-2">
              <Volume2 className="h-4 w-4 text-blue-400" />
              Table IoT Voice Nodes
            </h2>
            <span className="text-[11px] font-mono text-emerald-400">
              {devices.length} Online
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-2 gap-2">
            {devices.map((d) => {
              const active = selectedTable === d.table_id;
              return (
                <button
                  key={d.device_id}
                  onClick={() => setSelectedTable(d.table_id)}
                  className={`p-2.5 rounded-xl border text-left transition-all ${
                    active
                      ? 'bg-blue-600/20 border-blue-500/60 text-white'
                      : 'bg-slate-900/70 border-slate-800 text-slate-300 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-xs font-bold text-blue-300">{d.device_id}</span>
                    {d.pending_requests > 0 && (
                      <span className="px-1.5 py-0.5 rounded-full text-[10px] font-bold bg-amber-500/20 text-amber-300">
                        {d.pending_requests}
                      </span>
                    )}
                  </div>
                  <div className="text-[10px] text-slate-400 truncate mt-0.5">{d.table_name}</div>
                </button>
              );
            })}
          </div>

          <div className="grid grid-cols-3 gap-2 pt-2 border-t border-slate-800/80 text-center">
            <div className="rounded-lg bg-slate-900/70 p-2">
              <div className="text-[10px] text-slate-400">Pending</div>
              <div className="font-mono text-sm font-bold text-amber-300">{summary.pending_count ?? 0}</div>
            </div>
            <div className="rounded-lg bg-slate-900/70 p-2">
              <div className="text-[10px] text-slate-400">Fulfilled</div>
              <div className="font-mono text-sm font-bold text-emerald-300">{summary.fulfilled_count ?? 0}</div>
            </div>
            <div className="rounded-lg bg-slate-900/70 p-2">
              <div className="text-[10px] text-slate-400">Avg SLA</div>
              <div className="font-mono text-sm font-bold text-blue-300">
                {summary.mean_response_sec !== null && summary.mean_response_sec !== undefined
                  ? `${summary.mean_response_sec}s`
                  : 'N/A'}
              </div>
            </div>
          </div>
        </div>

        {/* Voice Intake & Dispatch */}
        <div className="lg:col-span-2 ds-card p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold flex items-center gap-2">
                <Mic className="h-4 w-4 text-purple-400" />
                Live Customer Voice Box Console ({`VBOX-${selectedTable}`})
              </h2>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Speak via microphone or send a voice command — parses orders, bill/waiter calls, and auto-escalates complaints
              </p>
            </div>
            <button
              type="button"
              onClick={handleMicToggle}
              className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition-all ${
                listening
                  ? 'bg-rose-600 text-white animate-pulse'
                  : 'bg-purple-600/20 border border-purple-500/40 text-purple-200 hover:bg-purple-600/30'
              }`}
            >
              {listening ? <MicOff className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
              {listening ? 'Stop Mic' : 'Speak into Table Mic'}
            </button>
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendCommand(transcript);
            }}
            className="flex gap-2"
          >
            <input
              value={transcript}
              onChange={(e) => setTranscript(e.target.value)}
              placeholder={`Speak or type command for ${selectedTable} (e.g. "Two burgers and bring water please")...`}
              className="flex-1 bg-slate-900 border border-slate-700 rounded-xl px-3.5 py-2.5 text-xs text-slate-100 focus:outline-none focus:border-blue-500"
            />
            <button
              type="submit"
              disabled={sending || !transcript.trim()}
              className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-xs font-semibold text-white"
            >
              <Send className="h-3.5 w-3.5" />
              Send
            </button>
          </form>

          <div className="flex flex-wrap gap-2">
            {PRESET_COMMANDS.map((p) => (
              <button
                key={p.label}
                type="button"
                disabled={sending}
                onClick={() => sendCommand(p.text)}
                className="px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-[11px] text-slate-300 transition-colors"
              >
                + {p.label}
              </button>
            ))}
          </div>

          {/* Dispatch Queue */}
          <div className="pt-2 space-y-2.5 max-h-80 overflow-y-auto">
            {requests.length === 0 ? (
              <p className="text-xs text-slate-500 py-4 text-center">
                No table voice requests logged yet. Select a table node and trigger a sample command above.
              </p>
            ) : (
              requests.map((req) => (
                <div
                  key={req.request_id}
                  className={`rounded-xl border p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3 ${
                    req.intent === 'SERVICE_COMPLAINT' && req.status !== 'fulfilled'
                      ? 'bg-rose-500/10 border-rose-500/40'
                      : 'bg-slate-900/70 border-slate-800'
                  }`}
                >
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <span className="font-mono font-bold text-blue-300">{req.device_id}</span>
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-slate-800 text-slate-200">
                        {req.intent}
                      </span>
                      {req.priority === 'urgent' && (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-rose-500/20 text-rose-300">
                          <AlertTriangle className="h-3 w-3" /> Escalated
                        </span>
                      )}
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                          req.status === 'fulfilled'
                            ? 'bg-emerald-500/20 text-emerald-300'
                            : req.status === 'acknowledged'
                              ? 'bg-amber-500/20 text-amber-300'
                              : 'bg-purple-500/20 text-purple-300'
                        }`}
                      >
                        {req.status}
                      </span>
                      {req.response_time_sec !== null && (
                        <span className="inline-flex items-center gap-1 text-[10px] font-mono text-slate-400">
                          <Clock className="h-3 w-3" /> {req.response_time_sec}s SLA
                        </span>
                      )}
                    </div>
                    <p className="text-xs text-slate-200">&ldquo;{req.raw_transcript}&rdquo;</p>
                    {req.parsed_items?.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 pt-0.5">
                        {req.parsed_items.map((it, i) => (
                          <span
                            key={i}
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-blue-500/15 text-blue-300 text-[10px] font-mono"
                          >
                            <Utensils className="h-2.5 w-2.5" /> {it.qty}x {it.item}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>

                  {req.status !== 'fulfilled' && (
                    <div className="flex items-center gap-1.5 shrink-0">
                      {req.status === 'pending' && (
                        <button
                          onClick={() => handleStatusUpdate(req.request_id, 'acknowledged')}
                          className="px-2.5 py-1.5 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 text-amber-300 text-[11px] font-semibold"
                        >
                          Acknowledge
                        </button>
                      )}
                      <button
                        onClick={() => handleStatusUpdate(req.request_id, 'fulfilled')}
                        className="px-2.5 py-1.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-300 text-[11px] font-semibold"
                      >
                        Mark Fulfilled
                      </button>
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
