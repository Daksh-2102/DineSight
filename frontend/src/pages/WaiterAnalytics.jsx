import React, { useEffect, useState } from 'react';
import { supervisorService } from '../services/supervisorService';
import { useSystem } from '../context/SystemContext';
import { MetricCard } from '../components/common/MetricCard';
import { ExplainHover } from '../components/common/ExplainHover';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { CrmInsights } from './CrmInsights';
import {
  UserCheck,
  Award,
  AlertCircle,
  Sliders,
  CheckCircle2,
  ShieldCheck,
  RefreshCw,
  Database,
  ChevronLeft,
  ChevronRight,
  Search,
  Info,
  HelpCircle,
} from 'lucide-react';

const RSQI_LABELS = {
  R1_approach_promptness: {
    label: 'Greeting Speed',
    desc: 'How quickly waiters reach newly seated guests (under 30s = 100%).',
  },
  R2_on_time_rate: {
    label: 'On-Time Greetings',
    desc: 'Share of seated tables greeted within 60 seconds.',
  },
  R3_attendance_continuity: {
    label: 'Table Attention',
    desc: 'How little time occupied tables sit unattended.',
  },
  R4_incident_rate: {
    label: 'Safety & Incidents',
    desc: 'Higher score means fewer confirmed issues per 100 seatings.',
  },
  R5_workload_balance: {
    label: 'Workload Balance',
    desc: 'How evenly table seatings are shared across active waiters.',
  },
  R6_crm_rating: {
    label: 'Guest Reviews (CRM)',
    desc: 'Average guest rating when CRM feedback is connected (5+ reviews).',
  },
};

const WSQI_LABELS = {
  S1_approach_promptness: {
    label: 'Greeting Speed',
    hint: 'Fast first approach after guests sit down',
  },
  S2_on_time_rate: {
    label: 'On-Time Rate',
    hint: 'Reached table within 60 seconds',
  },
  S3_attendance_continuity: {
    label: 'Floor Attention',
    hint: 'Low unattended time in assigned area',
  },
  S4_revisit_regularity: {
    label: 'Follow-Up Visits',
    hint: 'Checked back on longer seatings',
  },
};

function formatWaiterName(label) {
  const s = String(label || '');
  if (s.startsWith('S-')) return `Waiter #${s.slice(2)}`;
  if (s.startsWith('C-')) return `Guest #${s.slice(2)}`;
  if (s.startsWith('U-')) return `Person #${s.slice(2)}`;
  return s;
}

function getScoreGrade(score) {
  if (score === null || score === undefined) {
    return {
      text: 'Not Enough Data',
      bar: 'bg-slate-600',
      badge: 'bg-slate-800 text-slate-300 ring-slate-700',
    };
  }
  if (score >= 85) {
    return {
      text: 'Excellent Service',
      bar: 'bg-emerald-500',
      badge: 'bg-emerald-500/15 text-emerald-300 ring-emerald-500/30',
    };
  }
  if (score >= 70) {
    return {
      text: 'Good Service',
      bar: 'bg-blue-500',
      badge: 'bg-blue-500/15 text-blue-300 ring-blue-500/30',
    };
  }
  if (score >= 55) {
    return {
      text: 'Fair — Needs Speed',
      bar: 'bg-amber-500',
      badge: 'bg-amber-500/15 text-amber-300 ring-amber-500/30',
    };
  }
  return {
    text: 'Needs Attention',
    bar: 'bg-rose-500',
    badge: 'bg-rose-500/15 text-rose-300 ring-rose-500/30',
  };
}

function friendlyInsufficientReason(reason) {
  if (!reason) return null;
  const m = String(reason).match(/\((\d+)\)\s*<\s*N_min\s*\((\d+)\)/i);
  if (m) {
    return `Only ${m[1]} table(s) observed — needs at least ${m[2]} tables for a fair score.`;
  }
  return String(reason);
}

function ScoreBar({ value, label, desc, unavailableText = 'Not enough data yet', explain = null }) {
  const isAvail = value !== null && value !== undefined;
  const pct = isAvail ? Math.max(0, Math.min(100, Math.round(Number(value) * 100))) : 0;
  const barColor =
    pct >= 80 ? 'bg-emerald-500' : pct >= 60 ? 'bg-blue-500' : pct >= 40 ? 'bg-amber-500' : 'bg-rose-500';

  const body = (
    <div className="rounded-xl bg-slate-900/70 border border-slate-800 hover:border-blue-500/40 transition-colors p-3.5 pr-8 space-y-2 h-full">
      <div className="flex items-center justify-between gap-2">
        <span className="text-sm font-semibold text-slate-100">{label}</span>
        <span className={`text-sm font-bold tabular-metrics ${isAvail ? 'text-blue-300' : 'text-slate-400'}`}>
          {isAvail ? `${pct}%` : '—'}
        </span>
      </div>
      <div className="h-2.5 w-full rounded-full bg-slate-800 overflow-hidden">
        {isAvail && (
          <div className={`h-full rounded-full transition-all duration-500 ${barColor}`} style={{ width: `${pct}%` }} />
        )}
      </div>
      <p className="text-xs text-slate-400 leading-snug">
        {isAvail ? desc : unavailableText}
      </p>
    </div>
  );

  return explain ? (
    <ExplainHover explain={explain} className="h-full">
      {body}
    </ExplainHover>
  ) : (
    body
  );
}

function buildFactorExplain(key, info, thresh) {
  const p = info?.params || {};
  const val = info?.value;
  const pctStr = val !== null && val !== undefined ? `${Math.round(val * 100)}%` : 'N/A';
  const tGood = p.T_good_sec ?? thresh.T_good_sec ?? 30;
  const tDelay = p.T_delay_sec ?? thresh.T_delay_sec ?? 60;
  const tPoor = p.T_poor_sec ?? thresh.T_poor_sec ?? 180;
  const uMax = p.U_max ?? thresh.U_max ?? 0.5;
  const iMax = p.I_max_per_100 ?? thresh.I_max_per_100 ?? 20;
  const cvMax = p.CV_max ?? thresh.CV_max ?? 1.0;

  switch (key) {
    case 'R1_approach_promptness':
      return {
        title: 'Greeting Speed (R1)',
        result: pctStr,
        basis: 'Average promptness score across seated tables where a waiter first approach was detected within the same camera run.',
        formula: 'g(t) = clamp((T_poor − t) / (T_poor − T_good), 0, 1);  R1 = mean(g(t))',
        parameters: [
          { name: 'approached_seatings', value: p.approached_seatings ?? 0 },
          { name: 'mean_first_approach_sec', value: p.mean_first_approach_sec != null ? `${p.mean_first_approach_sec}s` : 'N/A' },
          { name: 'T_good_sec', value: `${tGood}s` },
          { name: 'T_poor_sec', value: `${tPoor}s` },
          { name: 'weight (w_R1)', value: p.weight ?? 0.25 },
        ],
        rules: [
          `If first approach ≤ ${tGood}s → score = 1.0 (100%)`,
          `If first approach ≥ ${tPoor}s → score = 0.0 (0%)`,
          `Between ${tGood}s and ${tPoor}s → linear decrease`,
        ],
        calculation:
          val !== null && val !== undefined && p.mean_first_approach_sec != null
            ? `mean(${p.approached_seatings} approached, avg ${p.mean_first_approach_sec}s) → ${val.toFixed(4)} (${pctStr})`
            : 'No approached seatings detected yet.',
      };
    case 'R2_on_time_rate':
      return {
        title: 'On-Time Greetings (R2)',
        result: pctStr,
        basis: 'Fraction of approached seatings where a waiter arrived within the on-time SLA threshold.',
        formula: 'R2 = on_time_seatings / approached_seatings',
        parameters: [
          { name: 'on_time_seatings', value: p.on_time_seatings ?? 0 },
          { name: 'approached_seatings', value: p.approached_seatings ?? 0 },
          { name: 'T_delay_sec', value: `${tDelay}s` },
          { name: 'weight (w_R2)', value: p.weight ?? 0.2 },
        ],
        rules: [
          `Counts as on-time when first approach ≤ ${tDelay}s`,
          'Only includes seatings with a detected approach inside the same run',
        ],
        calculation:
          p.approached_seatings > 0
            ? `${p.on_time_seatings} / ${p.approached_seatings} = ${val?.toFixed(4)} (${pctStr})`
            : 'Division unavailable (0 approached seatings).',
      };
    case 'R3_attendance_continuity':
      return {
        title: 'Table Attention (R3)',
        result: pctStr,
        basis: 'Measures how much total seated table time went unattended before any waiter approached.',
        formula: 'R3 = max(0, 1 − min(1, (unattended_sec / occupied_sec) / U_max))',
        parameters: [
          { name: 'total_unattended_sec', value: p.total_unattended_sec != null ? `${p.total_unattended_sec}s` : 'N/A' },
          { name: 'total_occupied_sec', value: p.total_occupied_sec != null ? `${p.total_occupied_sec}s` : 'N/A' },
          { name: 'unattended_ratio (u)', value: p.unattended_ratio ?? 'N/A' },
          { name: 'U_max threshold', value: uMax },
          { name: 'weight (w_R3)', value: p.weight ?? 0.2 },
        ],
        rules: [
          'Unclosed seatings stop at the end of their continuous run (gap > 30m splits runs)',
          `If unattended_ratio ≥ ${uMax} (50%+) → score clamps to 0%`,
          'Never-approached seatings count their full observed duration as unattended',
        ],
        calculation:
          p.unattended_ratio != null
            ? `max(0, 1 − min(1, ${p.unattended_ratio} / ${uMax})) = ${val?.toFixed(4)} (${pctStr})`
            : 'No occupied table time recorded.',
      };
    case 'R4_incident_rate':
      return {
        title: 'Safety & Incidents (R4)',
        result: pctStr,
        basis: 'Penalizes confirmed (Verified) operational incidents normalized per 100 seated tables.',
        formula: 'rate = (verified_incidents / total_seatings) × 100;  R4 = max(0, 1 − min(1, rate / I_max))',
        parameters: [
          { name: 'verified_incidents', value: p.verified_incidents ?? 0 },
          { name: 'total_seatings', value: p.total_seatings ?? 0 },
          { name: 'incidents_per_100', value: p.incidents_per_100 ?? 'N/A' },
          { name: 'I_max_per_100', value: iMax },
          { name: 'weight (w_R4)', value: p.weight ?? 0.2 },
        ],
        rules: [
          'Only manager-verified incidents count (unreviewed Candidate alerts are excluded)',
          `0 verified incidents = 100%; ≥ ${iMax} per 100 seatings = 0%`,
        ],
        calculation:
          p.total_seatings > 0
            ? `rate=(${p.verified_incidents}/${p.total_seatings})×100=${p.incidents_per_100} → 1 − (${p.incidents_per_100}/${iMax}) = ${val?.toFixed(4)}`
            : 'No seated tables recorded.',
      };
    case 'R5_workload_balance':
      return {
        title: 'Workload Balance (R5)',
        result: pctStr,
        basis: 'Checks how evenly attributed table seatings are distributed across active anonymous waiter tracks.',
        formula: 'CV = std(seatings) / mean(seatings);  R5 = max(0, 1 − min(1, CV / CV_max))',
        parameters: [
          { name: 'active_staff_tracks', value: p.active_staff_tracks ?? 0 },
          { name: 'tracks_with_seatings', value: p.tracks_with_seatings ?? 0 },
          { name: 'mean_seatings_per_track', value: p.mean_seatings_per_track ?? 'N/A' },
          { name: 'std_seatings', value: p.std_seatings ?? 'N/A' },
          { name: 'CV (std / mean)', value: p.cv ?? 'N/A' },
          { name: 'CV_max threshold', value: cvMax },
          { name: 'weight (w_R5)', value: p.weight ?? 0.15 },
        ],
        rules: [
          'Requires ≥ 2 active staff tracks with > 0 total seatings',
          `CV = 0 (equal share) → 100%; CV ≥ ${cvMax} (highly skewed) → 0%`,
        ],
        calculation:
          p.cv != null
            ? `CV=${p.std_seatings}/${p.mean_seatings_per_track}=${p.cv} → max(0, 1 − min(1, ${p.cv}/${cvMax})) = ${val?.toFixed(4)}`
            : 'Needs ≥ 2 active staff tracks.',
        note: 'Unequal loads can also reflect short clips where only a few waiters greeted tables.',
      };
    case 'R6_crm_rating':
    default:
      return {
        title: 'Guest Reviews (R6)',
        result: pctStr,
        basis: 'Optional customer rating factor normalized from a 1–5 star CRM scale.',
        formula: 'R6 = clamp((avg_rating − 1) / 4, 0, 1)',
        parameters: [
          { name: 'crm_enabled', value: p.crm_enabled ? 'Yes' : 'No (disabled)' },
          { name: 'crm_rating_count', value: p.crm_rating_count ?? 0 },
          { name: 'min_required (n_min_crm)', value: p.n_min_crm ?? 5 },
          { name: 'crm_avg_rating', value: p.crm_avg_rating ?? 'N/A' },
          { name: 'weight (w_R6)', value: p.weight ?? 0 },
        ],
        rules: [
          'Included only when CRM module is enabled AND sample size ≥ 5 ratings',
          'Disabled by default for privacy — weight is renormalized across active factors',
        ],
        calculation:
          p.crm_avg_rating != null
            ? `(${p.crm_avg_rating} − 1) / 4 = ${val?.toFixed(4)} (${pctStr})`
            : 'Excluded until CRM is enabled with ≥ 5 guest ratings.',
      };
  }
}

function SimplePager({ page, totalItems, pageSize, onPageChange, itemLabel = 'items' }) {
  const totalPages = Math.max(1, Math.ceil(totalItems / pageSize));
  if (totalItems === 0) return null;
  const start = (page - 1) * pageSize + 1;
  const end = Math.min(totalItems, page * pageSize);

  return (
    <div className="pt-3 border-t border-slate-800/80 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 text-sm">
      <span className="text-slate-400">
        Showing <span className="font-semibold text-slate-200">{start}–{end}</span> of{' '}
        <span className="font-semibold text-slate-200">{totalItems}</span> {itemLabel}
      </span>
      <div className="flex items-center gap-2">
        <button
          onClick={() => onPageChange(Math.max(1, page - 1))}
          disabled={page <= 1}
          className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs font-semibold text-slate-200"
        >
          <ChevronLeft className="h-4 w-4" />
          Prev
        </button>
        <span className="px-2 text-xs font-semibold text-slate-300">
          Page {page} / {totalPages}
        </span>
        <button
          onClick={() => onPageChange(Math.min(totalPages, page + 1))}
          disabled={page >= totalPages}
          className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs font-semibold text-slate-200"
        >
          Next
          <ChevronRight className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}

export function WaiterAnalytics() {
  const { isOwner, activeSessionId } = useSystem();
  const [waiterTab, setWaiterTab] = useState('indices');
  const [scopeMode, setScopeMode] = useState('all'); // 'all' | 'session'
  const [waiterData, setWaiterData] = useState(null);
  const [indicesData, setIndicesData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [saveMsg, setSaveMsg] = useState(null);
  const [overridingTrack, setOverridingTrack] = useState(null);

  // Table search, filter & pagination
  const [searchTerm, setSearchTerm] = useState('');
  const [onlyWithSeatings, setOnlyWithSeatings] = useState(false);
  const [tablePage, setTablePage] = useState(1);
  const [wsqiPage, setWsqiPage] = useState(1);
  const [onlyScoredWsqi, setOnlyScoredWsqi] = useState(false);

  // Manual Role Correction Form State
  const [corrSession, setCorrSession] = useState('');
  const [corrTrackId, setCorrTrackId] = useState('');
  const [corrRole, setCorrRole] = useState('STAFF_CANDIDATE');
  const [corrSection, setCorrSection] = useState('');
  const [corrNote, setCorrNote] = useState('');

  // Owner Score Weights Editor State
  const [weights, setWeights] = useState({
    S1_approach_promptness: 0.35,
    S2_on_time_rate: 0.25,
    S3_attendance_continuity: 0.25,
    S4_revisit_regularity: 0.15,
  });
  const [weightNote, setWeightNote] = useState('');

  const effectiveSessionId = scopeMode === 'session' ? activeSessionId : null;

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [w, idx] = await Promise.all([
        supervisorService.getWaiterAnalytics(effectiveSessionId),
        supervisorService.getServiceIndices(effectiveSessionId),
      ]);
      setWaiterData(w);
      setIndicesData(idx);
      if (idx?.wsqi_tracks?.[0]?.weights_used) {
        setWeights(idx.wsqi_tracks[0].weights_used);
      }
      if (!corrSession && w?.track_sessions?.[0]) {
        setCorrSession(w.track_sessions[0].session_id);
        setCorrTrackId(String(w.track_sessions[0].raw_track_id));
      }
    } catch (err) {
      setError(err.message || 'Failed to load waiter performance data.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
    setTablePage(1);
    setWsqiPage(1);
  }, [effectiveSessionId]);

  const handleQuickRoleOverride = async (trackLabel, newRole) => {
    setOverridingTrack(trackLabel);
    setSaveMsg(null);
    setError(null);
    try {
      const match = (waiterData?.track_sessions || []).find(
        (t) => t.anonymous_label === trackLabel
      );
      const numericId = Number(String(trackLabel).split('-')[1] || 0);
      const res = await supervisorService.correctTrackRole({
        session_id: match?.session_id || effectiveSessionId || activeSessionId || 'LEGACY_SESSION',
        camera_id: match?.camera_id || 'cam_main',
        raw_track_id: match?.raw_track_id ?? numericId,
        new_role: newRole,
        note: `Quick role fix from Waiter page (${trackLabel} -> ${newRole})`,
      });
      setSaveMsg(
        `Saved: ${formatWaiterName(trackLabel)} updated to ${formatWaiterName(res.anonymous_label)}.`
      );
      await loadData();
    } catch (err) {
      setError(err.message || 'Could not update role.');
    } finally {
      setOverridingTrack(null);
    }
  };

  const handleCorrectRole = async (e) => {
    e.preventDefault();
    setSaveMsg(null);
    setError(null);
    try {
      const res = await supervisorService.correctTrackRole({
        session_id: corrSession || 'LEGACY_SESSION',
        camera_id: 'cam_main',
        raw_track_id: Number(corrTrackId || 1),
        new_role: corrRole,
        assigned_section: corrSection || null,
        note: corrNote || 'Manual role correction from dashboard',
      });
      setSaveMsg(`Correction saved: ${formatWaiterName(res.anonymous_label)} (${res.role_label.replace('_CANDIDATE', '')}).`);
      await loadData();
    } catch (err) {
      setError(err.message || 'Role correction failed.');
    }
  };

  const handleSaveWeights = async (e) => {
    e.preventDefault();
    setSaveMsg(null);
    setError(null);
    try {
      const numeric = Object.fromEntries(
        Object.entries(weights).map(([k, v]) => [k, Number(v)])
      );
      const res = await supervisorService.updateIndexWeights({
        wsqi_weights: numeric,
        change_note: weightNote || 'Updated score priority weights',
      });
      setSaveMsg(`Saved new scoring rules (${res.version}).`);
      await loadData();
    } catch (err) {
      setError(err.message || 'Could not save weights.');
    }
  };

  const rsqi = indicesData?.rsqi || {};
  const rsqiScore = rsqi.rsqi_score;
  const calc = rsqi.calculation_details || {};
  const thresh = indicesData?.thresholds || rsqi.thresholds_used || {};
  const rWeights = rsqi.weights_used || {};
  const grade = getScoreGrade(rsqiScore);
  const allStaffMetrics = waiterData?.staff_metrics || [];
  const allWsqiTracks = indicesData?.wsqi_tracks || [];
  const desk = waiterData?.service_desk_metrics || {};
  const sens = indicesData?.sensitivity_analysis || {};

  const rsqiExplain = {
    title: `Restaurant Service Score (${indicesData?.config_version || 'v1.0.0'})`,
    result: rsqiScore !== null && rsqiScore !== undefined ? `${rsqiScore}/100` : 'N/A',
    basis: 'Weighted composite of independent restaurant-level indicators computed solely from observed DB events.',
    formula: 'RSQI = 100 × (Σ w_i × R_i) / (Σ available w_i)',
    parameters: [
      { name: 'total_seatings', value: rsqi.total_seatings ?? 0 },
      { name: 'approached_seatings', value: calc.approached_seatings ?? 0 },
      { name: 'unapproached_seatings', value: calc.unapproached_seatings ?? 0 },
      { name: 'available_weight_sum', value: calc.available_weight_sum ?? 0 },
      { name: 'weighted_score_sum', value: calc.weighted_score_sum ?? 0 },
      { name: 'n_min_seatings', value: calc.n_min_seatings ?? thresh.N_min_seatings ?? 10 },
      { name: 'min_weight_share', value: calc.min_weight_share ?? thresh.min_weight_share ?? 0.6 },
    ],
    rules: [
      `Requires ≥ ${calc.n_min_seatings ?? 10} total seatings & ≥ ${Math.round((calc.min_weight_share ?? 0.6) * 100)}% available weight share`,
      'Never averages individual WSQI scores into RSQI (prevents double-counting)',
      'Unavailable factors (e.g. CRM when disabled) are renormalized out',
    ],
    calculation:
      rsqiScore !== null && rsqiScore !== undefined && calc.available_weight_sum > 0
        ? `100 × (${calc.weighted_score_sum} / ${calc.available_weight_sum}) = ${rsqiScore}`
        : rsqi.insufficient_reason || 'Insufficient data.',
  };

  const wsqiTerms = Object.entries(rsqi.sub_indicators || {})
    .filter(([, v]) => v.status === 'available')
    .map(([k, v]) => `${rWeights[k] ?? 0}×${v.value.toFixed(2)}`)
    .join(' + ');
  if (wsqiTerms && calc.available_weight_sum > 0 && rsqiScore != null) {
    rsqiExplain.calculation = `100 × (${wsqiTerms}) / ${calc.available_weight_sum} = ${rsqiScore}`;
  }

  // Sort staff with greeted seatings first, then highest visits
  const sortedStaff = [...allStaffMetrics].sort(
    (a, b) =>
      (b.attributed_seatings_count || 0) - (a.attributed_seatings_count || 0) ||
      (b.table_visits_count || 0) - (a.table_visits_count || 0)
  );
  const filteredStaff = sortedStaff.filter((m) => {
    if (onlyWithSeatings && (m.attributed_seatings_count || 0) === 0) return false;
    if (searchTerm.trim()) {
      const q = searchTerm.trim().toLowerCase();
      return (
        m.track_label.toLowerCase().includes(q) ||
        formatWaiterName(m.track_label).toLowerCase().includes(q)
      );
    }
    return true;
  });

  const TABLE_PAGE_SIZE = 10;
  const WSQI_PAGE_SIZE = 6;
  const pagedStaff = filteredStaff.slice((tablePage - 1) * TABLE_PAGE_SIZE, tablePage * TABLE_PAGE_SIZE);

  const sortedWsqi = [...allWsqiTracks].sort(
    (a, b) =>
      (b.wsqi_score !== null ? 1 : 0) - (a.wsqi_score !== null ? 1 : 0) ||
      (b.attributed_seatings_count || 0) - (a.attributed_seatings_count || 0)
  );
  const filteredWsqi = onlyScoredWsqi
    ? sortedWsqi.filter((c) => c.wsqi_score !== null)
    : sortedWsqi;
  const pagedWsqi = filteredWsqi.slice((wsqiPage - 1) * WSQI_PAGE_SIZE, wsqiPage * WSQI_PAGE_SIZE);

  const totalSeatings = waiterData?.total_seatings ?? 0;
  const delayedSeatings = waiterData?.delayed_service_seatings ?? 0;
  const slowPct = totalSeatings > 0 ? Math.round((delayedSeatings / totalSeatings) * 100) : 0;

  return (
    <div className="space-y-6">
      {/* Clean Header */}
      <div className="ds-card p-6 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight flex items-center gap-2.5">
            <Award className="h-6 w-6 text-blue-400 shrink-0" />
            Waiter &amp; Service Quality
          </h1>
          <p className="text-sm text-slate-400 mt-1 max-w-2xl">
            See how quickly guests are greeted, how often waiters visit tables, and your overall restaurant service score — all without scanning faces.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="inline-flex items-center rounded-xl bg-slate-900 border border-slate-800 p-1 text-xs">
            <button
              onClick={() => setScopeMode('all')}
              className={`px-3 py-1.5 rounded-lg font-semibold transition-colors ${
                scopeMode === 'all' ? 'bg-blue-600 text-white' : 'text-slate-400 hover:text-white'
              }`}
            >
              All Recordings
            </button>
            <button
              onClick={() => setScopeMode('session')}
              disabled={!activeSessionId}
              className={`px-3 py-1.5 rounded-lg font-semibold transition-colors disabled:opacity-40 ${
                scopeMode === 'session' ? 'bg-blue-600 text-white' : 'text-slate-400 hover:text-white'
              }`}
              title={activeSessionId ? `Only show ${activeSessionId}` : 'Select a session in the top bar first'}
            >
              Current Video Only
            </button>
          </div>
          <button
            onClick={loadData}
            disabled={loading}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-sm font-medium text-slate-200"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {/* Sub-Navigation Tabs */}
      <div role="tablist" aria-label="Waiter service views" className="flex flex-wrap items-center gap-2 border-b border-slate-800/80 pb-3">
        {[
          { id: 'indices', label: 'Service Overview & Waiters', icon: Award },
          { id: 'audit_crm', label: 'Fix Roles, Weights & Guest Reviews', icon: Database },
        ].map((tab) => {
          const Icon = tab.icon;
          const active = waiterTab === tab.id;
          return (
            <button
              key={tab.id}
              role="tab"
              aria-selected={active}
              onClick={() => setWaiterTab(tab.id)}
              className={`inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-sm font-semibold transition-all focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
                active
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'bg-slate-900/70 text-slate-300 hover:bg-slate-800 border border-slate-800'
              }`}
            >
              <Icon className="h-4 w-4" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {error && <ErrorBanner message={error} onRetry={loadData} />}
      {saveMsg && (
        <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/30 px-4 py-3 text-sm text-emerald-300 flex items-center gap-2">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          {saveMsg}
        </div>
      )}

      {waiterTab === 'indices' && (
      <>
        {/* Plain-English Hero Summary */}
        <ExplainHover explain={rsqiExplain}>
        <div className="ds-card p-6 border border-blue-500/25 hover:border-blue-500/50 transition-colors space-y-4">
          <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 pr-6">
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center gap-2.5">
                <span className="text-xs font-bold uppercase tracking-wider text-blue-400">
                  Overall Restaurant Service Score
                </span>
                <span className={`px-3 py-0.5 rounded-full text-xs font-bold ring-1 ${grade.badge}`}>
                  {grade.text}
                </span>
              </div>
              <div className="flex items-baseline gap-2">
                <span className="text-4xl font-bold tracking-tight tabular-metrics">
                  {rsqiScore !== null && rsqiScore !== undefined ? rsqiScore : '—'}
                </span>
                <span className="text-base text-slate-400 font-medium">/ 100</span>
              </div>
            </div>
            <div className="w-full md:w-80 space-y-2">
              <div className="h-3.5 rounded-full bg-slate-800 overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-500 ${grade.bar}`}
                  style={{ width: `${rsqiScore ? Math.max(4, Math.min(100, rsqiScore)) : 0}%` }}
                />
              </div>
              <div className="flex justify-between text-xs text-slate-400">
                <span>0 (Needs Help)</span>
                <span>100 (Excellent)</span>
              </div>
            </div>
          </div>

          <p className="text-sm text-slate-200 leading-relaxed bg-slate-900/60 border border-slate-800 rounded-xl px-4 py-3">
            {totalSeatings === 0
              ? 'No table seatings found in this selection yet. Switch to "All Recordings" or analyze a restaurant video in Behavior, Fights & AI Insights.'
              : `Out of ${totalSeatings} seated table(s), ${delayedSeatings} (${slowPct}%) waited more than 60 seconds for a waiter greeting. We tracked ${waiterData?.active_staff_tracks ?? 0} anonymous waiter IDs across the floor and factored in ${rsqi.verified_incidents_count ?? 0} confirmed incident(s).`}
          </p>

          <div className="flex items-start gap-2 text-xs text-slate-400">
            <Info className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
            <span>
              <span className="font-semibold text-amber-300">Fairness note:</span> Hover any card below (or click to pin) to inspect the exact formula, live DB parameters, and rules behind that number.
            </span>
          </div>
        </div>
        </ExplainHover>

        {/* 5 Clean, Un-Truncated KPI Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-4">
          <MetricCard
            title="Tables Seated"
            value={totalSeatings}
            subtitle="Guests detected sitting at tables"
            icon={UserCheck}
            color="blue"
            explain={{
              title: 'Tables Seated',
              result: totalSeatings,
              basis: 'Count of CUSTOMER_SEATED temporal events passing minimum detection confidence.',
              formula: 'count(event_type == "CUSTOMER_SEATED" AND confidence ≥ 0.35)',
              parameters: [
                { name: 'included_seatings', value: totalSeatings },
                { name: 'excluded_low_conf', value: waiterData?.excluded_unknown_seatings ?? 0 },
                { name: 'approached_within_run', value: calc.approached_seatings ?? 0 },
                { name: 'unapproached_within_run', value: calc.unapproached_seatings ?? 0 },
                { name: 'scope', value: effectiveSessionId || 'All Sessions' },
              ],
              rules: [
                'Confidence < 0.35 seatings are excluded from KPIs',
                'Continuous runs split automatically on event gaps > 30m',
              ],
              calculation: `${totalSeatings} valid seatings (${calc.approached_seatings ?? 0} greeted + ${calc.unapproached_seatings ?? 0} unapproached)`,
            }}
          />
          <MetricCard
            title="Waiters Spotted"
            value={waiterData?.active_staff_tracks ?? 0}
            subtitle="Anonymous IDs (resets each video)"
            icon={UserCheck}
            color="emerald"
            explain={{
              title: 'Waiters Spotted',
              result: waiterData?.active_staff_tracks ?? 0,
              basis: 'Distinct anonymous staff-candidate tracks (S-*) that approached or were attributed a table.',
              formula: 'count(distinct S-track IDs in staff_visits ∪ attributed_seatings)',
              parameters: [
                { name: 'active_staff_tracks', value: waiterData?.active_staff_tracks ?? 0 },
                { name: 'tracks_with_seatings', value: rsqi.sub_indicators?.R5_workload_balance?.params?.tracks_with_seatings ?? 0 },
                { name: 'total_table_visits', value: allStaffMetrics.reduce((a, b) => a + (b.table_visits_count || 0), 0) },
                { name: 'biometric_storage', value: 'None (privacy-safe)' },
              ],
              rules: [
                'IDs are session-scoped (no face recognition or cross-video identity)',
                'Use "Mark Guest" or "Ignore" in the table below to fix mislabeled tracks',
              ],
            }}
          />
          <MetricCard
            title="Counter Visits"
            value={desk.total_desk_visits ?? 0}
            subtitle={`Waiters: ${desk.staff_desk_visits ?? 0} · Guests/Other: ${desk.patron_counter_visits ?? 0}${
              desk.mean_desk_dwell_sec != null ? ` (${desk.mean_desk_dwell_sec}s avg)` : ''
            }`}
            icon={Database}
            color="purple"
            explain={{
              title: 'Counter & Service Desk Visits',
              result: desk.total_desk_visits ?? 0,
              basis: 'Count of entries inside the configured POS Counter / Service Desk ROI zone.',
              formula: 'count(event_type ∈ {"STAFF_AT_SERVICE_DESK", "SERVICE_DESK_VISIT"})',
              parameters: [
                { name: 'total_desk_visits', value: desk.total_desk_visits ?? 0 },
                { name: 'staff_desk_visits (S-*)', value: desk.staff_desk_visits ?? 0 },
                { name: 'patron_or_unknown (C-*/U-*)', value: desk.patron_counter_visits ?? 0 },
                { name: 'mean_desk_dwell_sec', value: desk.mean_desk_dwell_sec != null ? `${desk.mean_desk_dwell_sec}s` : 'N/A' },
                { name: 'mean_dispatch_to_table_sec', value: desk.mean_dispatch_to_table_sec != null ? `${desk.mean_dispatch_to_table_sec}s` : 'N/A' },
              ],
              rules: [
                'Only tracks tagged S-* increment "Waiters" count',
                'Guests/Unknown counter visits still contribute to average dwell time',
              ],
              calculation: `${desk.staff_desk_visits ?? 0} waiter + ${desk.patron_counter_visits ?? 0} guest/unk = ${desk.total_desk_visits ?? 0} total`,
            }}
          />
          <MetricCard
            title="Slow Greetings"
            value={delayedSeatings}
            subtitle="Waited over 60 sec for waiter"
            icon={AlertCircle}
            color="rose"
            explain={{
              title: 'Slow Greetings (Delayed Service)',
              result: delayedSeatings,
              basis: 'Seated tables whose wait time before first approach (or observed unattended duration if unapproached) reached T_delay_sec.',
              formula: 'count(unattended_duration_sec ≥ T_delay_sec)',
              parameters: [
                { name: 'delayed_seatings', value: delayedSeatings },
                { name: 'total_seatings', value: totalSeatings },
                { name: 'share_delayed', value: `${slowPct}%` },
                { name: 'T_delay_sec', value: `${calc.t_delay_sec ?? thresh.T_delay_sec ?? 60}s` },
                { name: 'run_gap_split_sec', value: '1800s (30m)' },
              ],
              rules: [
                'Approached tables use (first_approach_ts − seated_ts)',
                'Unapproached tables stop at the end of their continuous run (never stretched across days)',
              ],
              calculation: `${delayedSeatings} / ${totalSeatings} seatings = ${slowPct}% waited ≥ ${calc.t_delay_sec ?? 60}s`,
            }}
          />
          <MetricCard
            title="Confirmed Incidents"
            value={rsqi.verified_incidents_count ?? 0}
            subtitle="Verified issues lowering the score"
            icon={ShieldCheck}
            color="amber"
            explain={{
              title: 'Confirmed (Verified) Incidents',
              result: rsqi.verified_incidents_count ?? 0,
              basis: 'Manager-reviewed incidents explicitly marked status = "Verified" in the incidents table.',
              formula: 'count(OperationalIncidentRecord WHERE status == "Verified")',
              parameters: [
                { name: 'verified_incidents', value: rsqi.verified_incidents_count ?? 0 },
                { name: 'total_seatings', value: totalSeatings },
                { name: 'rate_per_100_seatings', value: calc.incidents_per_100 ?? 0 },
                { name: 'I_max_per_100', value: thresh.I_max_per_100 ?? 20 },
              ],
              rules: [
                'Candidate / unreviewed alerts do NOT penalize RSQI',
                'Used directly inside R4 (Safety & Incidents)',
              ],
              calculation: `(${rsqi.verified_incidents_count ?? 0} / ${totalSeatings || 1}) × 100 = ${calc.incidents_per_100 ?? 0} per 100 seatings`,
            }}
          />
        </div>

        {/* Section 1: What Makes Up the Score? (Visual Bars) */}
        <div className="ds-card p-6 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
            <div>
              <h2 className="text-lg font-bold">How Is the Service Score Calculated?</h2>
              <p className="text-sm text-slate-400 mt-0.5">
                Each bar shows one camera-measurable piece of the dining experience (0%–100%).
              </p>
            </div>
            {indicesData?.sensitivity_analysis && (
              <ExplainHover
                showBadge={false}
                explain={{
                  title: 'Fairness & Sensitivity Check',
                  result: sens.ranking_changed ? 'Sensitive' : 'Stable',
                  basis: 'Tests whether perturbing every WSQI weight up and down by ±20% changes waiter rankings.',
                  formula: 'w\'_i = normalize(w_i × {0.8, 1.2}) for each sub-indicator',
                  parameters: [
                    { name: 'perturbed_runs', value: sens.perturbed_runs ?? 0 },
                    { name: 'max_score_delta', value: sens.max_score_delta ?? 'N/A' },
                    { name: 'ranking_changed', value: String(Boolean(sens.ranking_changed)) },
                  ],
                  rules: [
                    'Re-scores all eligible waiters (≥ N_min seatings) across perturbed weights',
                    'Stable ranking proves results are not overly dependent on exact weight choices',
                  ],
                }}
              >
                <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-900 border border-slate-800 hover:border-blue-500/40 text-xs text-slate-300">
                  <ShieldCheck className="h-4 w-4 text-emerald-400 shrink-0" />
                  {sens.ranking_changed
                    ? 'Tip: Small weight changes shift rankings'
                    : 'Fairness check: Rankings stay steady (±20% test)'}
                </div>
              </ExplainHover>
            )}
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3.5">
            {Object.entries(rsqi.sub_indicators || {}).map(([k, v]) => {
              const meta = RSQI_LABELS[k] || { label: k.replaceAll('_', ' '), desc: 'Service factor' };
              return (
                <ScoreBar
                  key={k}
                  label={meta.label}
                  desc={meta.desc}
                  value={v.status === 'available' ? v.value : null}
                  unavailableText={
                    k === 'R6_crm_rating'
                      ? 'Connect Guest Reviews (CRM) in Tab 2 to include this.'
                      : 'Needs more camera observations.'
                  }
                  explain={buildFactorExplain(k, v, thresh)}
                />
              );
            })}
          </div>
        </div>

        {/* Section 2: Paginated Waiter Activity Table */}
        <div className="ds-card p-6 space-y-4">
          <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
            <div>
              <h2 className="text-lg font-bold">Waiter Activity Breakdown</h2>
              <p className="text-sm text-slate-400 mt-0.5">
                Raw counts observed per anonymous waiter track. Each seating counts toward the first waiter who approaches.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <div className="relative">
                <Search className="h-4 w-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  value={searchTerm}
                  onChange={(e) => {
                    setSearchTerm(e.target.value);
                    setTablePage(1);
                  }}
                  placeholder="Find waiter (e.g. #1)..."
                  className="bg-slate-900 border border-slate-700 rounded-xl pl-9 pr-3 py-2 text-sm w-48"
                />
              </div>
              <label className="inline-flex items-center gap-2 px-3 py-2 rounded-xl bg-slate-900 border border-slate-800 text-xs font-medium text-slate-300 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={onlyWithSeatings}
                  onChange={(e) => {
                    setOnlyWithSeatings(e.target.checked);
                    setTablePage(1);
                  }}
                  className="rounded border-slate-600 text-blue-500 h-4 w-4"
                />
                Greeted a table only
              </label>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="border-b border-slate-800 text-slate-400 text-xs uppercase tracking-wide">
                <tr>
                  <th className="py-3 pr-4">Waiter</th>
                  <th className="py-3 pr-4">Tables Greeted First</th>
                  <th className="py-3 pr-4">Total Visits</th>
                  <th className="py-3 pr-4">Avg. Greeting Wait</th>
                  <th className="py-3 pr-4">Unattended Time</th>
                  <th className="py-3 pr-4">Visibility</th>
                  <th className="py-3 pr-4">Status</th>
                  <th className="py-3 pr-2">Wrong Tag?</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {pagedStaff.length === 0 ? (
                  <tr>
                    <td colSpan={8} className="py-8 text-center text-sm text-slate-500">
                      No matching waiters found. Try clearing your filter or switching to &ldquo;All Recordings&rdquo;.
                    </td>
                  </tr>
                ) : (
                  pagedStaff.map((m) => (
                    <tr key={m.track_label} className="hover:bg-slate-900/40 transition-colors">
                      <td className="py-3.5 pr-4 whitespace-nowrap">
                        <div className="font-semibold text-amber-300">{formatWaiterName(m.track_label)}</div>
                        <div className="text-xs text-slate-500 font-mono">ID: {m.track_label}</div>
                      </td>
                      <td className="py-3.5 pr-4 font-semibold">{m.attributed_seatings_count}</td>
                      <td className="py-3.5 pr-4">{m.table_visits_count}</td>
                      <td className="py-3.5 pr-4 whitespace-nowrap">
                        {m.mean_estimated_response_sec !== null
                          ? `${m.mean_estimated_response_sec} sec`
                          : <span className="text-slate-400">—</span>}
                      </td>
                      <td className="py-3.5 pr-4 whitespace-nowrap">{m.unattended_duration_sec} sec</td>
                      <td className="py-3.5 pr-4">{Math.round((m.observation_coverage || 0) * 100)}%</td>
                      <td className="py-3.5 pr-4 whitespace-nowrap">
                        <span
                          className={`px-2.5 py-1 rounded-full text-xs font-semibold ${
                            m.quality_flag === 'ok'
                              ? 'bg-emerald-500/15 text-emerald-300'
                              : 'bg-amber-500/15 text-amber-300'
                          }`}
                        >
                          {m.quality_flag === 'ok' ? 'Reliable' : 'Low Data'}
                        </span>
                      </td>
                      <td className="py-3.5 pr-2 whitespace-nowrap">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            onClick={() => handleQuickRoleOverride(m.track_label, 'CUSTOMER_CANDIDATE')}
                            disabled={overridingTrack === m.track_label}
                            className="px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 border border-slate-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
                            title="Reclassify this person as a Guest"
                          >
                            Mark Guest
                          </button>
                          <button
                            onClick={() => handleQuickRoleOverride(m.track_label, 'UNKNOWN')}
                            disabled={overridingTrack === m.track_label}
                            className="px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-400 border border-slate-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"
                            title="Exclude from waiter stats"
                          >
                            Ignore
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>

          <div className="text-xs text-slate-400 flex items-start gap-2 bg-slate-900/50 border border-slate-800/80 rounded-xl px-3.5 py-2.5">
            <HelpCircle className="h-4 w-4 text-blue-400 shrink-0 mt-0.5" />
            <span>
              <strong>Why do some waiters show &ldquo;0&rdquo; Tables Greeted First?</strong> They walked up after another waiter had already greeted that table — those visits still count in <strong>Total Visits</strong>.
            </span>
          </div>

          <SimplePager
            page={tablePage}
            totalItems={filteredStaff.length}
            pageSize={TABLE_PAGE_SIZE}
            onPageChange={setTablePage}
            itemLabel="waiters"
          />
        </div>

        {/* Section 3: Paginated Individual Waiter Scores */}
        <div className="ds-card p-6 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div>
              <h2 className="text-lg font-bold">Individual Waiter Scores (Fair-Sample Guarded)</h2>
              <p className="text-sm text-slate-400 mt-0.5">
                A waiter only gets a score after <strong>10+ seated tables</strong> so 1–2 short clips never produce an unfair rating.
              </p>
            </div>
            <label className="inline-flex items-center gap-2 px-3 py-2 rounded-xl bg-slate-900 border border-slate-800 text-xs font-medium text-slate-300 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={onlyScoredWsqi}
                onChange={(e) => {
                  setOnlyScoredWsqi(e.target.checked);
                  setWsqiPage(1);
                }}
                className="rounded border-slate-600 text-blue-500 h-4 w-4"
              />
              Show scored waiters only
            </label>
          </div>

          {pagedWsqi.length === 0 ? (
            <p className="text-sm text-slate-500 py-8 text-center">
              {onlyScoredWsqi
                ? 'No individual waiter has reached 10+ attributed seatings yet — uncheck the filter to view all waiters.'
                : 'No waiter data recorded yet.'}
            </p>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {pagedWsqi.map((c) => {
                const cGrade = getScoreGrade(c.wsqi_score);
                const wExplain = {
                  title: `${formatWaiterName(c.track_label)} — Individual WSQI`,
                  result: c.wsqi_score !== null ? `${c.wsqi_score}/100` : 'N/A',
                  basis: 'Computed from seatings attributed to this anonymous waiter track using active WSQI weights.',
                  formula: 'WSQI = 100 × (Σ w_k × S_k) / (Σ available w_k)',
                  parameters: [
                    { name: 'attributed_seatings', value: c.attributed_seatings_count },
                    { name: 'N_min_seatings', value: thresh.N_min_seatings ?? 10 },
                    { name: 'observation_coverage', value: `${Math.round((c.observation_coverage || 0) * 100)}%` },
                    { name: 'available_weight_share', value: `${Math.round((c.available_weight_share || 0) * 100)}%` },
                    {
                      name: '95%_bootstrap_CI',
                      value: c.uncertainty_interval_95
                        ? `${c.uncertainty_interval_95.low}–${c.uncertainty_interval_95.high}`
                        : 'N/A',
                    },
                  ],
                  rules: [
                    `Needs ≥ ${thresh.N_min_seatings ?? 10} attributed seatings before assigning a score`,
                    `Needs observation coverage ≥ ${Math.round((thresh.min_coverage ?? 0.7) * 100)}%`,
                    `Needs ≥ ${Math.round((thresh.min_weight_share ?? 0.6) * 100)}% available weight share`,
                  ],
                  calculation:
                    c.wsqi_score !== null
                      ? `Computed WSQI = ${c.wsqi_score}/100 (${c.attributed_seatings_count} seatings)`
                      : friendlyInsufficientReason(c.insufficient_reason) || 'Insufficient sample.',
                };
                return (
                  <ExplainHover key={c.track_label} explain={wExplain}>
                  <div
                    className="rounded-2xl bg-slate-900/60 border border-slate-800 hover:border-blue-500/40 transition-colors p-4 pr-8 space-y-3 h-full"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <span className="text-base font-bold text-blue-300">
                          {formatWaiterName(c.track_label)}
                        </span>
                        <span className="ml-2 text-xs text-slate-500 font-mono">
                          {c.attributed_seatings_count} table(s)
                        </span>
                      </div>
                      <span className={`px-3 py-1 rounded-full text-xs font-bold ring-1 ${cGrade.badge}`}>
                        {c.wsqi_score !== null ? `Score: ${c.wsqi_score}/100` : 'Needs More Data'}
                      </span>
                    </div>

                    {c.insufficient_reason && (
                      <div className="text-xs text-amber-300 bg-amber-500/10 border border-amber-500/20 rounded-xl px-3 py-2">
                        {friendlyInsufficientReason(c.insufficient_reason)}
                      </div>
                    )}

                    <div className="grid grid-cols-2 gap-2 text-xs">
                      {Object.entries(c.sub_indicators || {}).map(([k, v]) => {
                        const meta = WSQI_LABELS[k] || { label: k };
                        return (
                          <div
                            key={k}
                            className="flex items-center justify-between bg-slate-950/70 rounded-xl px-3 py-2 border border-slate-800/80"
                            title={meta.hint}
                          >
                            <span className="text-slate-300">{meta.label}</span>
                            <span className="font-bold text-slate-100 tabular-metrics">
                              {v.status === 'available' ? `${Math.round(v.value * 100)}%` : '—'}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                  </ExplainHover>
                );
              })}
            </div>
          )}

          <SimplePager
            page={wsqiPage}
            totalItems={filteredWsqi.length}
            pageSize={WSQI_PAGE_SIZE}
            onPageChange={setWsqiPage}
            itemLabel="waiter cards"
          />
        </div>
      </>
      )}

      {waiterTab === 'audit_crm' && (
      <div className="space-y-6">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <form onSubmit={handleCorrectRole} className="ds-card p-6 space-y-4">
            <div>
              <h2 className="text-base font-bold">Fix a Person&rsquo;s Role</h2>
              <p className="text-xs text-slate-400 mt-0.5">
                If the camera labeled a guest as a waiter (or vice versa), fix it here. Every change is logged.
              </p>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
              <label className="space-y-1">
                <span className="text-xs font-medium text-slate-400">Video Session</span>
                <input
                  value={corrSession}
                  onChange={(e) => setCorrSession(e.target.value)}
                  placeholder="e.g. SUP_ccvt8"
                  className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm"
                />
              </label>
              <label className="space-y-1">
                <span className="text-xs font-medium text-slate-400">Person ID Number</span>
                <input
                  value={corrTrackId}
                  onChange={(e) => setCorrTrackId(e.target.value)}
                  placeholder="e.g. 3"
                  className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm"
                />
              </label>
              <label className="space-y-1">
                <span className="text-xs font-medium text-slate-400">Correct Role</span>
                <select
                  value={corrRole}
                  onChange={(e) => setCorrRole(e.target.value)}
                  className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm"
                >
                  <option value="STAFF_CANDIDATE">Waiter / Staff</option>
                  <option value="CUSTOMER_CANDIDATE">Guest / Customer</option>
                  <option value="UNKNOWN">Ignore / Unknown</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-xs font-medium text-slate-400">Table Section (optional)</span>
                <input
                  value={corrSection}
                  onChange={(e) => setCorrSection(e.target.value)}
                  placeholder="e.g. T1-T3"
                  className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm"
                />
              </label>
            </div>
            <label className="space-y-1 block">
              <span className="text-xs font-medium text-slate-400">Reason for change</span>
              <input
                value={corrNote}
                onChange={(e) => setCorrNote(e.target.value)}
                placeholder="e.g. Wearing guest jacket, not staff uniform"
                className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm"
              />
            </label>
            <button
              type="submit"
              className="px-5 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 text-sm font-semibold text-white"
            >
              Save Role Correction
            </button>
          </form>

          <form onSubmit={handleSaveWeights} className="ds-card p-6 space-y-4">
            <div>
              <h2 className="text-base font-bold flex items-center gap-2">
                <Sliders className="h-4 w-4 text-blue-400" />
                Adjust Score Priorities (Owner Only)
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                Control how much each service factor matters when calculating waiter scores (should add up to 1.00).
              </p>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
              {Object.entries(weights).map(([k, val]) => {
                const meta = WSQI_LABELS[k] || { label: k, hint: '' };
                return (
                  <label key={k} className="space-y-1">
                    <span className="text-xs font-medium text-slate-300 flex justify-between">
                      <span>{meta.label}</span>
                      <span className="text-slate-400">{Math.round(Number(val || 0) * 100)}%</span>
                    </span>
                    <input
                      type="number"
                      step="0.05"
                      min="0"
                      max="1"
                      disabled={!isOwner}
                      value={val}
                      onChange={(e) => setWeights({ ...weights, [k]: e.target.value })}
                      className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm disabled:opacity-50"
                    />
                  </label>
                );
              })}
            </div>
            <label className="space-y-1 block">
              <span className="text-xs font-medium text-slate-400">Note about this update</span>
              <input
                disabled={!isOwner}
                value={weightNote}
                onChange={(e) => setWeightNote(e.target.value)}
                placeholder="e.g. Emphasized greeting speed during lunch rush"
                className="w-full bg-slate-900 border border-slate-700 rounded-xl px-3 py-2 text-sm disabled:opacity-50"
              />
            </label>
            <button
              type="submit"
              disabled={!isOwner}
              className="px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-sm font-semibold text-white"
            >
              {isOwner ? 'Save Scoring Priorities' : 'Owner Sign-In Required'}
            </button>
          </form>
        </div>
        <CrmInsights />
      </div>
      )}
    </div>
  );
}
