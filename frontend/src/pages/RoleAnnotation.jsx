import React, { useCallback, useEffect, useState } from 'react';
import { intelligenceService } from '../services/intelligenceService';
import { ErrorBanner } from '../components/common/ErrorBanner';
import {
  Tag,
  CheckCircle2,
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Eye,
  RotateCcw,
  Users,
  UserCheck,
  Shield,
  HelpCircle,
} from 'lucide-react';

const ROLE_BUTTONS = [
  {
    key: '1',
    role: 'CUSTOMER',
    label: 'Customer',
    hint: 'Seated/lobby patron dining or waiting',
    cls: 'bg-emerald-600/20 hover:bg-emerald-600/35 text-emerald-300 ring-1 ring-emerald-500/40',
    activeCls: 'bg-emerald-600 text-white ring-2 ring-emerald-300 shadow-lg shadow-emerald-600/30',
  },
  {
    key: '2',
    role: 'WAITER',
    label: 'Waiter',
    hint: 'Uniformed server / clearing or serving food',
    cls: 'bg-amber-600/20 hover:bg-amber-600/35 text-amber-300 ring-1 ring-amber-500/40',
    activeCls: 'bg-amber-500 text-slate-950 font-bold ring-2 ring-amber-200 shadow-lg shadow-amber-500/30',
  },
  {
    key: '3',
    role: 'MANAGER',
    label: 'Manager',
    hint: 'Confirmed floor supervisor (do not guess)',
    cls: 'bg-cyan-600/20 hover:bg-cyan-600/35 text-cyan-300 ring-1 ring-cyan-500/40',
    activeCls: 'bg-cyan-500 text-slate-950 font-bold ring-2 ring-cyan-200 shadow-lg shadow-cyan-500/30',
  },
  {
    key: '4',
    role: 'UNKNOWN',
    label: 'Unknown',
    hint: 'Occluded, blurry, or false background crop',
    cls: 'bg-slate-700/40 hover:bg-slate-700/60 text-slate-300 ring-1 ring-slate-600',
    activeCls: 'bg-slate-500 text-white ring-2 ring-slate-200',
  },
];

export function RoleAnnotation() {
  const [crops, setCrops] = useState([]);
  const [progress, setProgress] = useState(null);
  const [videoFilter, setVideoFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [currentIdx, setCurrentIdx] = useState(0);
  const [notes, setNotes] = useState('');
  const [showContext, setShowContext] = useState(false);
  const [saving, setSaving] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [flashMsg, setFlashMsg] = useState('');

  const loadCrops = useCallback(async (keepCropId = null) => {
    setLoading(true);
    setError(null);
    try {
      const resp = await intelligenceService.getAnnotationCrops(videoFilter, statusFilter);
      const list = resp?.crops || [];
      setCrops(list);
      setProgress(resp?.progress || null);
      if (keepCropId) {
        const idx = list.findIndex((c) => c.crop_id === keepCropId);
        setCurrentIdx(idx >= 0 ? idx : 0);
      } else {
        const firstUnv = list.findIndex((c) => c.label_status !== 'VERIFIED');
        setCurrentIdx(firstUnv >= 0 ? firstUnv : 0);
      }
    } catch (err) {
      setError(err.message || 'Failed to load role crops.');
    } finally {
      setLoading(false);
    }
  }, [videoFilter, statusFilter]);

  useEffect(() => {
    loadCrops();
  }, [loadCrops]);

  const activeCrop = crops[currentIdx] || null;

  useEffect(() => {
    setNotes(activeCrop?.annotator_notes || '');
  }, [activeCrop?.crop_id, activeCrop?.annotator_notes]);

  const handleAssignRole = useCallback(async (role, clear = false) => {
    if (!activeCrop || saving) return;
    setSaving(true);
    setError(null);
    setFlashMsg('');
    try {
      const resp = await intelligenceService.saveAnnotationUpdates([
        {
          crop_id: activeCrop.crop_id,
          manual_role_label: clear ? '' : role,
          annotator_notes: notes,
          clear,
        },
      ]);
      setProgress(resp?.progress || null);
      setCrops((prev) => {
        const next = prev.map((c) =>
          c.crop_id === activeCrop.crop_id
            ? {
                ...c,
                manual_role_label: clear ? '' : role,
                label_status: clear ? 'UNVERIFIED' : 'VERIFIED',
                annotator_notes: notes,
              }
            : c
        );
        return next;
      });
      setFlashMsg(clear ? `Cleared ${activeCrop.crop_id}` : `Saved ${activeCrop.crop_id} as ${role}`);
      // Advance automatically to next item on assignment
      if (!clear && currentIdx < crops.length - 1) {
        setCurrentIdx((i) => Math.min(crops.length - 1, i + 1));
      }
    } catch (err) {
      setError(err.message || 'Failed to save annotation.');
    } finally {
      setSaving(false);
    }
  }, [activeCrop, saving, notes, currentIdx, crops.length]);

  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT')) {
        return;
      }
      if (e.key === '1') handleAssignRole('CUSTOMER');
      else if (e.key === '2') handleAssignRole('WAITER');
      else if (e.key === '3') handleAssignRole('MANAGER');
      else if (e.key === '4') handleAssignRole('UNKNOWN');
      else if (e.key === 'ArrowRight') setCurrentIdx((i) => Math.min(crops.length - 1, i + 1));
      else if (e.key === 'ArrowLeft') setCurrentIdx((i) => Math.max(0, i - 1));
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleAssignRole, crops.length]);

  const clsDist = progress?.verified_class_distribution || { CUSTOMER: 0, WAITER: 0, MANAGER: 0, UNKNOWN: 0 };
  const draftStats = progress?.draft_yolo_object_annotations || {};

  return (
    <div className="space-y-6">
      {/* Header & Filters */}
      <div className="ds-card p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="h-9 w-9 rounded-xl bg-emerald-600/15 ring-1 ring-emerald-500/30 flex items-center justify-center text-emerald-400">
            <Tag className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight">Manual Role Crop Annotation</h1>
            <p className="text-xs text-slate-400">
              Pure human verification (zero heuristic auto-labels) — saves directly to <span className="font-mono">role_labeling_sheet.csv</span>
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 text-xs">
          <select
            value={videoFilter}
            onChange={(e) => setVideoFilter(e.target.value)}
            className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-slate-100"
          >
            <option value="">All 4 Role Videos</option>
            <option value="cctv1">cctv1 (train)</option>
            <option value="ccvt7">ccvt7 (train)</option>
            <option value="ccvt8">ccvt8 (train)</option>
            <option value="ccvt9">ccvt9 (validation)</option>
          </select>

          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-slate-100"
          >
            <option value="">All Statuses</option>
            <option value="UNVERIFIED">Unverified Only</option>
            <option value="VERIFIED">Verified Only</option>
          </select>

          <button
            onClick={() => setShowContext((s) => !s)}
            className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border transition-colors ${
              showContext
                ? 'bg-blue-600/20 border-blue-500/40 text-blue-300'
                : 'bg-slate-900/70 border-slate-800 text-slate-300'
            }`}
          >
            <Eye className="h-3.5 w-3.5" />
            {showContext ? 'Hide Context Frame' : 'Show Full Scene Frame'}
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={() => loadCrops(activeCrop?.crop_id)} />}

      {/* Progress & Class Distribution Bar */}
      <div className="grid grid-cols-2 md:grid-cols-6 gap-4">
        <div className="col-span-2 ds-card p-4 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-400 font-medium">Verification Progress</span>
            <span className="font-mono font-bold">
              {progress?.verified_crops ?? 0} / {progress?.total_crops ?? 0} ({progress?.completion_percentage ?? 0}%)
            </span>
          </div>
          <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
            <div
              className="h-full bg-emerald-500 transition-all duration-300"
              style={{ width: `${progress?.completion_percentage ?? 0}%` }}
            />
          </div>
          <p className="text-[11px] text-slate-400">
            Training Gate: {progress?.ready_for_3class_role_training ? 'READY (3-Class)' : 'BLOCKED until verified targets met'}
          </p>
        </div>

        <div className="ds-card p-4 flex items-center justify-between">
          <div>
            <div className="text-[11px] text-slate-400">CUSTOMER</div>
            <div className="text-xl font-bold font-mono text-emerald-400">{clsDist.CUSTOMER}</div>
          </div>
          <Users className="h-5 w-5 text-emerald-500/60" />
        </div>
        <div className="ds-card p-4 flex items-center justify-between">
          <div>
            <div className="text-[11px] text-slate-400">WAITER</div>
            <div className="text-xl font-bold font-mono text-amber-400">{clsDist.WAITER}</div>
          </div>
          <UserCheck className="h-5 w-5 text-amber-500/60" />
        </div>
        <div className="ds-card p-4 flex items-center justify-between">
          <div>
            <div className="text-[11px] text-slate-400">MANAGER</div>
            <div className="text-xl font-bold font-mono text-cyan-400">{clsDist.MANAGER}</div>
          </div>
          <Shield className="h-5 w-5 text-cyan-500/60" />
        </div>
        <div className="ds-card p-4 flex items-center justify-between">
          <div>
            <div className="text-[11px] text-slate-400">UNKNOWN</div>
            <div className="text-xl font-bold font-mono text-slate-300">{clsDist.UNKNOWN}</div>
          </div>
          <HelpCircle className="h-5 w-5 text-slate-500" />
        </div>
      </div>

      {/* Main Labeling Workspace */}
      {loading ? (
        <div className="ds-card p-10 text-center text-xs text-slate-400">Loading person crops...</div>
      ) : !activeCrop ? (
        <div className="ds-card p-10 text-center text-xs text-slate-400">
          No crops match the active filter. Switch back to &ldquo;All Statuses&rdquo;.
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
          {/* Image / Context Panel */}
          <div className="xl:col-span-6 ds-card p-5 space-y-4">
            <div className="flex items-center justify-between text-xs">
              <div className="font-mono text-slate-300">
                [{currentIdx + 1} / {crops.length}] {activeCrop.crop_id}
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setCurrentIdx((i) => Math.max(0, i - 1))}
                  disabled={currentIdx === 0}
                  className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40"
                >
                  <ChevronLeft className="h-4 w-4" />
                </button>
                <button
                  onClick={() => setCurrentIdx((i) => Math.min(crops.length - 1, i + 1))}
                  disabled={currentIdx >= crops.length - 1}
                  className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40"
                >
                  <ChevronRight className="h-4 w-4" />
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4">
              <div className="rounded-xl bg-slate-950 border border-slate-800 p-4 flex items-center justify-center min-h-[280px]">
                <img
                  src={intelligenceService.getCropImageUrl(activeCrop.crop_id)}
                  alt={activeCrop.crop_id}
                  className="max-h-80 w-auto object-contain rounded-lg"
                />
              </div>
              {showContext && (
                <div className="rounded-xl bg-slate-950 border border-slate-800 p-2 overflow-hidden">
                  <img
                    src={intelligenceService.getCropContextFrameUrl(activeCrop.crop_id)}
                    alt={`Context for ${activeCrop.crop_id}`}
                    className="w-full h-auto object-contain rounded-lg"
                  />
                </div>
              )}
            </div>

            <div className="grid grid-cols-4 gap-2 text-[11px] font-mono text-slate-400">
              <div className="ds-card-subtle p-2">Video: {activeCrop.video_id}</div>
              <div className="ds-card-subtle p-2">Split: {activeCrop.split}</div>
              <div className="ds-card-subtle p-2">Frame: {activeCrop.frame_index} ({activeCrop.timestamp_sec}s)</div>
              <div className="ds-card-subtle p-2">Track #{activeCrop.track_id} ({activeCrop.crop_width}x{activeCrop.crop_height})</div>
            </div>
          </div>

          {/* Label Controls & Audit Status */}
          <div className="xl:col-span-6 space-y-6">
            <div className="ds-card p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold">Select Verified Role (Shortcuts: 1–4, Arrows)</h2>
                {activeCrop.label_status === 'VERIFIED' ? (
                  <span className="inline-flex items-center gap-1 text-xs font-semibold text-emerald-400">
                    <CheckCircle2 className="h-3.5 w-3.5" /> VERIFIED ({activeCrop.manual_role_label})
                  </span>
                ) : (
                  <span className="text-xs font-mono text-amber-400">UNVERIFIED</span>
                )}
              </div>

              <div className="grid grid-cols-2 gap-3">
                {ROLE_BUTTONS.map((btn) => {
                  const isSelected = activeCrop.label_status === 'VERIFIED' && activeCrop.manual_role_label === btn.role;
                  return (
                    <button
                      key={btn.role}
                      disabled={saving}
                      onClick={() => handleAssignRole(btn.role)}
                      className={`p-3.5 rounded-xl text-left transition-all ${
                        isSelected ? btn.activeCls : btn.cls
                      }`}
                    >
                      <div className="flex items-center justify-between text-xs font-semibold">
                        <span>{btn.label}</span>
                        <span className="font-mono text-[10px] opacity-80">Key {btn.key}</span>
                      </div>
                      <p className="text-[11px] opacity-80 mt-1">{btn.hint}</p>
                    </button>
                  );
                })}
              </div>

              <div className="space-y-2 pt-1">
                <label className="text-xs text-slate-400 block">Annotator Notes (optional)</label>
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    placeholder="e.g., burgundy uniform + notepad, or seated patron"
                    className="flex-1 bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-xs text-slate-100"
                  />
                  {activeCrop.label_status === 'VERIFIED' && (
                    <button
                      disabled={saving}
                      onClick={() => handleAssignRole('', true)}
                      className="inline-flex items-center gap-1 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-300"
                      title="Clear verification for this crop"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      Clear
                    </button>
                  )}
                </div>
              </div>

              {flashMsg && (
                <div className="text-xs text-emerald-400 font-mono">{flashMsg}</div>
              )}
            </div>

            {/* Dataset Readiness & Draft YOLO Audit Summary */}
            <div className="ds-card p-5 space-y-3 text-xs">
              <div className="flex items-center gap-2 text-amber-300 font-semibold">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                Dataset &amp; Draft Object Annotation Audit
              </div>
              <ul className="space-y-1.5 text-slate-300 list-disc pl-4">
                <li>
                  <strong>Zero Role Crops in Test Split:</strong> All {progress?.total_crops ?? 183} role crops belong to <span className="font-mono">train</span> (135: cctv1, ccvt7, ccvt8) and <span className="font-mono">validation</span> (48: ccvt9); extract/verify <span className="font-mono">test</span> crops from <span className="font-mono">ccvt2</span> / <span className="font-mono">1796713816471</span> for unseen-venue evaluation.
                </li>
                <li>
                  <strong>Insufficient MANAGER Class:</strong> 0 confirmed manager examples exist in current clips; do not invent manager labels.
                </li>
                <li>
                  <strong>Separate Draft YOLO Boxes ({draftStats.total_boxes ?? 1288}):</strong> <span className="font-mono">{draftStats.total_images ?? 144}</span> images hold unverified COCO draft boxes only (all humans tagged provisional draft class 0; 0 waiter/manager/dining_table/tray boxes verified).
                </li>
              </ul>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
