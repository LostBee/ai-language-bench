import { useMemo, useState } from 'react';
import summaryData from '../data/summary.json';

type ProviderFilter = 'All' | 'Google' | 'Anthropic' | 'OpenAI';
type ViewTab = 'rankings' | 'frontiers' | 'diagnostics';
type FrontierAxis = 'reliability' | 'cost';
type SortKey =
  | 'rcr_mean'
  | 'rcr_worst_run'
  | 'pass_at_k'
  | 'full_recovery_rate'
  | 'spec_lift'
  | 'mean_raw_ratio'
  | 'cost_usd';

interface ModelEntry {
  rank: number;
  model_id: string;
  display_name: string;
  provider: string;
  runs: number;
  metrics: {
    rcr_mean: number;
    rcr_ci95_low: number;
    rcr_ci95_high: number;
    rcr_worst_run: number;
    rcr_run_sd: number;
    pass_at_k: number;
    full_recovery_rate: number;
    mean_raw_ratio: number;
    mean_weighted_fidelity: number;
    in_domain_rcr: number;
    hidden_domain_rcr: number;
    domain_gap: number;
    nospec_rcr: number | null;
    spec_lift: number | null;
    lofo_rcr: number | null;
  };
  per_run_rcr: number[];
  per_run_spec_chars: number[];
  per_decoder_rcr: Record<string, number>;
  slot_accuracy: Record<string, number>;
  model_usage: {
    prompt_tokens: number;
    completion_tokens: number;
    reasoning_tokens: number;
    cost_usd: number;
    repair_runs: number;
    truncated_runs: number;
  };
}

const MODELS: ModelEntry[] = summaryData.models as ModelEntry[];
const PLAIN_RCR = summaryData.baselines.plain_english.rcr;
const SHORTHAND_RCR = summaryData.baselines.shorthand_3line.rcr;
const DECODER_QWEN = 'qwen/qwen3.5-9b';
const DECODER_GEMMA = 'google/gemma-4-26b-a4b-it';
const DECODER_MISTRAL = 'mistralai/ministral-8b-2512';

const SLOT_ORDER: readonly string[] = [
  'actor',
  'action',
  'negated',
  'tense',
  'modality',
  'quantity',
  'unit',
  'object',
  'recipient',
  'location',
  'time_rel',
  'time_val',
  'relation',
  'sub_subject',
  'sub_action',
  'sub_value',
];

function shortModelName(displayName: string): string {
  return displayName.replace(/\s*\(Medium\)$/i, '');
}

function getSortValue(m: ModelEntry, key: SortKey): number {
  if (key === 'cost_usd') return m.model_usage.cost_usd;
  if (key === 'spec_lift') return m.metrics.spec_lift ?? -999;
  return m.metrics[key];
}

export default function CodebookDashboard() {
  const [provider, setProvider] = useState<ProviderFilter>('All');
  const [tab, setTab] = useState<ViewTab>('rankings');
  const [frontierAxis, setFrontierAxis] = useState<FrontierAxis>('reliability');
  const [sortKey, setSortKey] = useState<SortKey>('rcr_mean');
  const [sortDesc, setSortDesc] = useState<boolean>(true);
  const [selectedId, setSelectedId] = useState<string>(MODELS[0]?.model_id ?? '');

  const filtered = useMemo(() => {
    const base =
      provider === 'All' ? [...MODELS] : MODELS.filter((m) => m.provider === provider);
    base.sort((a, b) => {
      const av = getSortValue(a, sortKey);
      const bv = getSortValue(b, sortKey);
      return sortDesc ? bv - av : av - bv;
    });
    return base;
  }, [provider, sortKey, sortDesc]);

  const leader = MODELS[0];
  const mostReliable = useMemo(
    () => [...MODELS].sort((a, b) => b.metrics.full_recovery_rate - a.metrics.full_recovery_rate)[0],
    [],
  );
  const totalSpend = useMemo(
    () => MODELS.reduce((acc, m) => acc + m.model_usage.cost_usd, 0),
    [],
  );

  if (!leader || !mostReliable) {
    return null;
  }

  function handleSort(nextKey: SortKey) {
    if (sortKey === nextKey) {
      setSortDesc((d) => !d);
    } else {
      setSortKey(nextKey);
      setSortDesc(nextKey !== 'mean_raw_ratio' && nextKey !== 'cost_usd');
    }
  }

  const sortArrow = (k: SortKey) => (sortKey === k ? (sortDesc ? ' ↓' : ' ↑') : '');

  // Shared Lab Notebook inline style tokens (strictly CSS variables, no sans-serif, no shadows)
  const monoStyle = { fontFamily: 'var(--mono)' };
  const serifStyle = { fontFamily: 'var(--serif)' };

  const btnStyle = (active: boolean) => ({
    fontFamily: 'var(--mono)',
    fontSize: '0.75rem',
    letterSpacing: '0.02em',
    padding: '0.32rem 0.65rem',
    border: `1px solid ${active ? 'var(--accent)' : 'var(--rule)'}`,
    background: active ? 'var(--accent-wash)' : 'transparent',
    color: active ? 'var(--accent)' : 'var(--ink)',
    cursor: 'pointer',
    borderRadius: 0,
  });

  // --- SVG geometry for Rankings Dot & Whisker chart ---
  const chartW = 760;
  const rowH = 38;
  const padL = 165;
  const padR = 54;
  const padT = 26;
  const padB = 34;
  const rcrMin = 0.85;
  const rcrMax = 1.85;
  const xRcr = (v: number) =>
    padL + ((Math.max(rcrMin, Math.min(rcrMax, v)) - rcrMin) / (rcrMax - rcrMin)) * (chartW - padL - padR);
  const rankChartH = padT + filtered.length * rowH + padB;

  // --- SVG geometry for Frontier scatter chart ---
  const scatW = 760;
  const scatH = 300;
  const sPadL = 62;
  const sPadR = 28;
  const sPadT = 22;
  const sPadB = 42;
  const xRatio = (r: number) => sPadL + ((r - 0.50) / (0.88 - 0.50)) * (scatW - sPadL - sPadR);
  const yFull = (f: number) => scatH - sPadB - ((f - 0.15) / (1.0 - 0.15)) * (scatH - sPadT - sPadB);
  const xCost = (c: number) => sPadL + (c / 5.5) * (scatW - sPadL - sPadR);
  const yRcr = (v: number) => scatH - sPadB - ((v - 0.95) / (1.85 - 0.95)) * (scatH - sPadT - sPadB);

  return (
    <div style={{ ...serifStyle, color: 'var(--ink)', width: '100%' }}>
      {/* Top KPI Strip */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
          borderTop: '1px solid var(--ink)',
          borderBottom: '1px solid var(--rule)',
          padding: '0.75rem 0',
          gap: '0.75rem 1.25rem',
          marginBottom: '0.9rem',
        }}
      >
        <div>
          <div style={{ ...monoStyle, fontSize: '0.7rem', color: 'var(--muted)', textTransform: 'uppercase' }}>
            Top RCR (5-run mean)
          </div>
          <div style={{ ...monoStyle, fontSize: '1.2rem', fontWeight: 600, color: 'var(--accent)' }}>
            {leader.metrics.rcr_mean.toFixed(3)}x
          </div>
          <div style={{ fontSize: '0.82rem', color: 'var(--ink-soft)' }}>
            {shortModelName(leader.display_name)}
          </div>
        </div>
        <div>
          <div style={{ ...monoStyle, fontSize: '0.7rem', color: 'var(--muted)', textTransform: 'uppercase' }}>
            Highest Reliability
          </div>
          <div style={{ ...monoStyle, fontSize: '1.2rem', fontWeight: 600 }}>
            {(mostReliable.metrics.full_recovery_rate * 100).toFixed(1)}%
          </div>
          <div style={{ fontSize: '0.82rem', color: 'var(--ink-soft)' }}>
            {shortModelName(mostReliable.display_name)} (pass^5 {(mostReliable.metrics.pass_at_k * 100).toFixed(0)}%)
          </div>
        </div>
        <div>
          <div style={{ ...monoStyle, fontSize: '0.7rem', color: 'var(--muted)', textTransform: 'uppercase' }}>
            Shorthand Floor
          </div>
          <div style={{ ...monoStyle, fontSize: '1.2rem', fontWeight: 600 }}>
            {SHORTHAND_RCR.toFixed(3)}x
          </div>
          <div style={{ fontSize: '0.82rem', color: 'var(--ink-soft)' }}>
            4 / 6 models clear 3-line baseline
          </div>
        </div>
        <div>
          <div style={{ ...monoStyle, fontSize: '0.7rem', color: 'var(--muted)', textTransform: 'uppercase' }}>
            Evaluation Scope
          </div>
          <div style={{ ...monoStyle, fontSize: '1.2rem', fontWeight: 600 }}>
            30 runs · 0 cutoffs
          </div>
          <div style={{ fontSize: '0.82rem', color: 'var(--ink-soft)' }}>
            6 models × 5 runs × 60 items · ${totalSpend.toFixed(2)}
          </div>
        </div>
      </div>

      {/* Controls Bar */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: '0.6rem',
          marginBottom: '1rem',
        }}
      >
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem' }} role="tablist" aria-label="Dashboard views">
          <button type="button" role="tab" aria-selected={tab === 'rankings'} style={btnStyle(tab === 'rankings')} onClick={() => setTab('rankings')}>
            1. Rankings & Run Spread
          </button>
          <button type="button" role="tab" aria-selected={tab === 'frontiers'} style={btnStyle(tab === 'frontiers')} onClick={() => setTab('frontiers')}>
            2. Compression & Cost Frontiers
          </button>
          <button type="button" role="tab" aria-selected={tab === 'diagnostics'} style={btnStyle(tab === 'diagnostics')} onClick={() => setTab('diagnostics')}>
            3. 16-Slot Matrix & Bias Audit
          </button>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '0.3rem' }}>
          <span style={{ ...monoStyle, fontSize: '0.72rem', color: 'var(--muted)', marginRight: '0.2rem' }}>
            Provider:
          </span>
          {(['All', 'Google', 'Anthropic', 'OpenAI'] as ProviderFilter[]).map((p) => (
            <button key={p} type="button" style={btnStyle(provider === p)} onClick={() => setProvider(p)}>
              {p}
            </button>
          ))}
        </div>
      </div>

      {/* VIEW 1: Rankings & Run Spread */}
      {tab === 'rankings' && (
        <div>
          <svg
            viewBox={`0 0 ${chartW} ${rankChartH}`}
            style={{ width: '100%', height: 'auto', display: 'block', marginBottom: '1rem' }}
            role="img"
            aria-label="Repair-adjusted Compression Ratio rankings with 95% confidence intervals and 5 individual run scores"
          >
            {/* Gridlines */}
            {[1.0, 1.2, 1.4, 1.6, 1.8].map((tick) => (
              <g key={tick}>
                <line
                  x1={xRcr(tick)}
                  y1={padT - 6}
                  x2={xRcr(tick)}
                  y2={rankChartH - padB}
                  stroke="var(--rule)"
                  strokeWidth={1}
                />
                <text
                  x={xRcr(tick)}
                  y={rankChartH - padB + 16}
                  textAnchor="middle"
                  fill="var(--muted)"
                  fontSize="10.5"
                  fontFamily="var(--mono)"
                >
                  {tick.toFixed(1)}x
                </text>
              </g>
            ))}

            {/* Plain English & 3-line Shorthand reference lines */}
            <line
              x1={xRcr(PLAIN_RCR)}
              y1={padT - 8}
              x2={xRcr(PLAIN_RCR)}
              y2={rankChartH - padB}
              stroke="var(--ink)"
              strokeDasharray="2 3"
              strokeWidth={1}
            />
            <text
              x={xRcr(PLAIN_RCR)}
              y={padT - 12}
              textAnchor="middle"
              fill="var(--muted)"
              fontSize="9.5"
              fontFamily="var(--mono)"
            >
              Plain (1.00)
            </text>

            <line
              x1={xRcr(SHORTHAND_RCR)}
              y1={padT - 8}
              x2={xRcr(SHORTHAND_RCR)}
              y2={rankChartH - padB}
              stroke="var(--ink)"
              strokeDasharray="4 3"
              strokeWidth={1.1}
            />
            <text
              x={xRcr(SHORTHAND_RCR)}
              y={padT - 12}
              textAnchor="middle"
              fill="var(--ink-soft)"
              fontSize="9.5"
              fontFamily="var(--mono)"
            >
              3-Line Shorthand ({SHORTHAND_RCR.toFixed(2)})
            </text>

            {/* Top & bottom frame rules */}
            <line x1={padL} y1={padT - 6} x2={chartW - padR} y2={padT - 6} stroke="var(--ink)" strokeWidth={1} />
            <line x1={padL} y1={rankChartH - padB} x2={chartW - padR} y2={rankChartH - padB} stroke="var(--ink)" strokeWidth={1} />

            {filtered.map((m, i) => {
              const y = padT + i * rowH + rowH / 2;
              const isTop = m.rank === 1;
              const isSel = m.model_id === selectedId;
              const strokeCol = isTop ? 'var(--accent)' : 'var(--ink)';
              return (
                <g
                  key={m.model_id}
                  style={{ cursor: 'pointer' }}
                  onClick={() => setSelectedId(m.model_id)}
                >
                  {isSel && (
                    <rect
                      x={0}
                      y={padT + i * rowH + 2}
                      width={chartW}
                      height={rowH - 4}
                      fill="var(--accent-wash)"
                    />
                  )}
                  <text
                    x={padL - 10}
                    y={y + 4}
                    textAnchor="end"
                    fill={isTop ? 'var(--accent)' : 'var(--ink)'}
                    fontSize="12"
                    fontWeight={isTop ? 600 : 400}
                    fontFamily="var(--serif)"
                  >
                    {shortModelName(m.display_name)}
                  </text>
                  {/* Individual 5-run dots */}
                  {m.per_run_rcr.map((rv, rIdx) => (
                    <circle
                      key={rIdx}
                      cx={xRcr(rv)}
                      cy={y + (rIdx - 2) * 2.2}
                      r={2.5}
                      fill="none"
                      stroke="var(--muted)"
                      strokeWidth={1}
                    />
                  ))}
                  {/* 95% CI whisker */}
                  <line
                    x1={xRcr(m.metrics.rcr_ci95_low)}
                    y1={y}
                    x2={xRcr(m.metrics.rcr_ci95_high)}
                    y2={y}
                    stroke={strokeCol}
                    strokeWidth={2}
                  />
                  {/* Mean dot */}
                  <circle cx={xRcr(m.metrics.rcr_mean)} cy={y} r={4.5} fill={strokeCol} />
                  {/* Numeric label */}
                  <text
                    x={chartW - padR + 8}
                    y={y + 4}
                    textAnchor="start"
                    fill={strokeCol}
                    fontSize="11.5"
                    fontWeight={600}
                    fontFamily="var(--mono)"
                  >
                    {m.metrics.rcr_mean.toFixed(3)}
                  </text>
                </g>
              );
            })}
          </svg>

          {/* Sortable Leaderboard Table */}
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.84rem' }}>
              <thead>
                <tr style={{ borderTop: '1px solid var(--ink)', borderBottom: '1px solid var(--ink)' }}>
                  <th style={{ textAlign: 'left', padding: '0.45rem 0.4rem', ...monoStyle, fontSize: '0.72rem' }}>Model</th>
                  <th style={{ textAlign: 'right', padding: '0.45rem 0.4rem', ...monoStyle, fontSize: '0.72rem', cursor: 'pointer' }} onClick={() => handleSort('rcr_mean')}>
                    RCR (95% CI){sortArrow('rcr_mean')}
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.45rem 0.4rem', ...monoStyle, fontSize: '0.72rem', cursor: 'pointer' }} onClick={() => handleSort('rcr_worst_run')}>
                    Worst{sortArrow('rcr_worst_run')}
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.45rem 0.4rem', ...monoStyle, fontSize: '0.72rem', cursor: 'pointer' }} onClick={() => handleSort('pass_at_k')}>
                    pass^5{sortArrow('pass_at_k')}
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.45rem 0.4rem', ...monoStyle, fontSize: '0.72rem', cursor: 'pointer' }} onClick={() => handleSort('full_recovery_rate')}>
                    Full-Rec{sortArrow('full_recovery_rate')}
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.45rem 0.4rem', ...monoStyle, fontSize: '0.72rem', cursor: 'pointer' }} onClick={() => handleSort('spec_lift')}>
                    Spec Lift{sortArrow('spec_lift')}
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.45rem 0.4rem', ...monoStyle, fontSize: '0.72rem', cursor: 'pointer' }} onClick={() => handleSort('mean_raw_ratio')}>
                    L/O{sortArrow('mean_raw_ratio')}
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.45rem 0.4rem', ...monoStyle, fontSize: '0.72rem' }}>
                    Core / Hid
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.45rem 0.4rem', ...monoStyle, fontSize: '0.72rem', cursor: 'pointer' }} onClick={() => handleSort('cost_usd')}>
                    Cost{sortArrow('cost_usd')}
                  </th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((m) => {
                  const isTop = m.rank === 1;
                  const isSel = m.model_id === selectedId;
                  return (
                    <tr
                      key={m.model_id}
                      onClick={() => setSelectedId(m.model_id)}
                      style={{
                        borderBottom: '1px solid var(--rule)',
                        background: isSel ? 'var(--accent-wash)' : 'transparent',
                        cursor: 'pointer',
                      }}
                    >
                      <td style={{ padding: '0.42rem 0.4rem', fontWeight: isTop ? 600 : 400, color: isTop ? 'var(--accent)' : 'var(--ink)' }}>
                        {shortModelName(m.display_name)}
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.42rem 0.4rem', ...monoStyle, fontWeight: 600, color: isTop ? 'var(--accent)' : 'var(--ink)' }}>
                        {m.metrics.rcr_mean.toFixed(3)}{' '}
                        <span style={{ color: 'var(--muted)', fontWeight: 400, fontSize: '0.75rem' }}>
                          [{m.metrics.rcr_ci95_low.toFixed(2)}, {m.metrics.rcr_ci95_high.toFixed(2)}]
                        </span>
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.42rem 0.4rem', ...monoStyle }}>
                        {m.metrics.rcr_worst_run.toFixed(3)}
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.42rem 0.4rem', ...monoStyle }}>
                        {(m.metrics.pass_at_k * 100).toFixed(1)}%
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.42rem 0.4rem', ...monoStyle }}>
                        {(m.metrics.full_recovery_rate * 100).toFixed(1)}%
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.42rem 0.4rem', ...monoStyle }}>
                        {m.metrics.spec_lift !== null ? `${m.metrics.spec_lift >= 0 ? '+' : ''}${m.metrics.spec_lift.toFixed(3)}` : '—'}
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.42rem 0.4rem', ...monoStyle }}>
                        {m.metrics.mean_raw_ratio.toFixed(2)}
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.42rem 0.4rem', ...monoStyle, color: 'var(--ink-soft)' }}>
                        {m.metrics.in_domain_rcr.toFixed(2)} / {m.metrics.hidden_domain_rcr.toFixed(2)}
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.42rem 0.4rem', ...monoStyle }}>
                        ${m.model_usage.cost_usd.toFixed(2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p style={{ ...monoStyle, fontSize: '0.72rem', color: 'var(--muted)', marginTop: '0.5rem' }}>
            Hollow circles mark the 5 individual run RCR scores; solid dots and horizontal bars show the 5-run mean and item-level hierarchical bootstrap 95% CI. Click any column header to sort.
          </p>
        </div>
      )}

      {/* VIEW 2: Compression vs Reliability & Cost Frontiers */}
      {tab === 'frontiers' && (
        <div>
          <div style={{ display: 'flex', gap: '0.4rem', marginBottom: '0.75rem' }}>
            <button type="button" style={btnStyle(frontierAxis === 'reliability')} onClick={() => setFrontierAxis('reliability')}>
              Raw Length Ratio (L/O) vs. Full-Recovery %
            </button>
            <button type="button" style={btnStyle(frontierAxis === 'cost')} onClick={() => setFrontierAxis('cost')}>
              5-Run Model Spend ($) vs. RCR
            </button>
          </div>

          <svg
            viewBox={`0 0 ${scatW} ${scatH}`}
            style={{ width: '100%', height: 'auto', display: 'block', borderTop: '1px solid var(--ink)', borderBottom: '1px solid var(--ink)' }}
            role="img"
            aria-label={
              frontierAxis === 'reliability'
                ? 'Scatter plot of raw encoded length ratio versus full-recovery rate'
                : 'Scatter plot of 5-run API spend versus RCR'
            }
          >
            {frontierAxis === 'reliability' ? (
              <>
                {[0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85].map((xt) => (
                  <g key={xt}>
                    <line x1={xRatio(xt)} y1={sPadT} x2={xRatio(xt)} y2={scatH - sPadB} stroke="var(--rule)" />
                    <text x={xRatio(xt)} y={scatH - sPadB + 15} textAnchor="middle" fill="var(--muted)" fontSize="10" fontFamily="var(--mono)">
                      {xt.toFixed(2)}
                    </text>
                  </g>
                ))}
                {[0.20, 0.40, 0.60, 0.80, 1.00].map((yt) => (
                  <g key={yt}>
                    <line x1={sPadL} y1={yFull(yt)} x2={scatW - sPadR} y2={yFull(yt)} stroke="var(--rule)" />
                    <text x={sPadL - 8} y={yFull(yt) + 3.5} textAnchor="end" fill="var(--muted)" fontSize="10" fontFamily="var(--mono)">
                      {(yt * 100).toFixed(0)}%
                    </text>
                  </g>
                ))}
                <text x={(sPadL + scatW - sPadR) / 2} y={scatH - 8} textAnchor="middle" fill="var(--ink-soft)" fontSize="10.5" fontFamily="var(--mono)">
                  Raw Encoded Length Ratio L/O (lower = tighter compression)
                </text>
                {filtered.map((m) => {
                  const cx = xRatio(m.metrics.mean_raw_ratio);
                  const cy = yFull(m.metrics.full_recovery_rate);
                  const isTop = m.rank === 1;
                  const fill = isTop ? 'var(--accent)' : 'var(--ink)';
                  return (
                    <g key={m.model_id}>
                      <circle cx={cx} cy={cy} r={isTop ? 6 : 4.5} fill={fill} />
                      <text
                        x={cx + (m.metrics.mean_raw_ratio > 0.75 ? -8 : 8)}
                        y={cy + (m.model_id === 'google/gemini-4-carbon' ? 14 : -6)}
                        textAnchor={m.metrics.mean_raw_ratio > 0.75 ? 'end' : 'start'}
                        fill={fill}
                        fontSize="11"
                        fontWeight={isTop ? 600 : 400}
                        fontFamily="var(--serif)"
                      >
                        {shortModelName(m.display_name)} ({m.metrics.mean_raw_ratio.toFixed(2)}, {(m.metrics.full_recovery_rate * 100).toFixed(0)}%)
                      </text>
                    </g>
                  );
                })}
              </>
            ) : (
              <>
                {[0, 1, 2, 3, 4, 5].map((xt) => (
                  <g key={xt}>
                    <line x1={xCost(xt)} y1={sPadT} x2={xCost(xt)} y2={scatH - sPadB} stroke="var(--rule)" />
                    <text x={xCost(xt)} y={scatH - sPadB + 15} textAnchor="middle" fill="var(--muted)" fontSize="10" fontFamily="var(--mono)">
                      ${xt}
                    </text>
                  </g>
                ))}
                {[1.0, 1.2, 1.4, 1.6, 1.8].map((yt) => (
                  <g key={yt}>
                    <line x1={sPadL} y1={yRcr(yt)} x2={scatW - sPadR} y2={yRcr(yt)} stroke="var(--rule)" />
                    <text x={sPadL - 8} y={yRcr(yt) + 3.5} textAnchor="end" fill="var(--muted)" fontSize="10" fontFamily="var(--mono)">
                      {yt.toFixed(1)}x
                    </text>
                  </g>
                ))}
                <line
                  x1={sPadL}
                  y1={yRcr(SHORTHAND_RCR)}
                  x2={scatW - sPadR}
                  y2={yRcr(SHORTHAND_RCR)}
                  stroke="var(--ink)"
                  strokeDasharray="4 3"
                />
                <text x={scatW - sPadR - 4} y={yRcr(SHORTHAND_RCR) - 5} textAnchor="end" fill="var(--muted)" fontSize="9.5" fontFamily="var(--mono)">
                  3-Line Shorthand ({SHORTHAND_RCR.toFixed(2)}x)
                </text>
                <text x={(sPadL + scatW - sPadR) / 2} y={scatH - 8} textAnchor="middle" fill="var(--ink-soft)" fontSize="10.5" fontFamily="var(--mono)">
                  Total Model API Cost Across 5 Independent Runs (USD)
                </text>
                {filtered.map((m) => {
                  const cx = xCost(m.model_usage.cost_usd);
                  const cy = yRcr(m.metrics.rcr_mean);
                  const isTop = m.rank === 1;
                  const fill = isTop ? 'var(--accent)' : 'var(--ink)';
                  return (
                    <g key={m.model_id}>
                      <circle cx={cx} cy={cy} r={isTop ? 6 : 4.5} fill={fill} />
                      <text
                        x={cx + (m.model_usage.cost_usd > 4 ? -8 : 8)}
                        y={cy - 6}
                        textAnchor={m.model_usage.cost_usd > 4 ? 'end' : 'start'}
                        fill={fill}
                        fontSize="11"
                        fontWeight={isTop ? 600 : 400}
                        fontFamily="var(--serif)"
                      >
                        {shortModelName(m.display_name)} (${m.model_usage.cost_usd.toFixed(2)} · {m.metrics.rcr_mean.toFixed(3)}x)
                      </text>
                    </g>
                  );
                })}
              </>
            )}
          </svg>
          <p style={{ ...monoStyle, fontSize: '0.72rem', color: 'var(--muted)', marginTop: '0.5rem' }}>
            {frontierAxis === 'reliability'
              ? 'Top-left is optimal (shortest messages + highest lossless recovery). Gemini 4 Neon and Claude Fable 5.2 define the empirical Pareto frontier.'
              : 'Top-left is optimal (highest RCR per dollar). Claude Opus 5.5 ($1.50) and Gemini 4 Neon ($2.38) dominate Gemini 4 Carbon ($5.04, 224k reasoning tokens).'}
          </p>
        </div>
      )}

      {/* VIEW 3: 16-Slot Accuracy Matrix & 3-Lab Decoder Bias Audit */}
      {tab === 'diagnostics' && (
        <div>
          <div style={{ ...monoStyle, fontSize: '0.75rem', color: 'var(--ink-soft)', marginBottom: '0.4rem', textTransform: 'uppercase' }}>
            A. Per-Slot Majority Accuracy Across All 16 Universal Slots (Cells &lt; 90% Highlighted)
          </div>
          <div style={{ overflowX: 'auto', marginBottom: '1.25rem' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.78rem', ...monoStyle }}>
              <thead>
                <tr style={{ borderTop: '1px solid var(--ink)', borderBottom: '1px solid var(--ink)' }}>
                  <th style={{ textAlign: 'left', padding: '0.35rem 0.4rem' }}>Slot</th>
                  {filtered.map((m) => (
                    <th key={m.model_id} style={{ textAlign: 'right', padding: '0.35rem 0.4rem' }}>
                      {shortModelName(m.display_name).replace('Gemini 4 ', 'G4 ').replace('Claude ', 'Cl. ')}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {SLOT_ORDER.map((slot) => (
                  <tr key={slot} style={{ borderBottom: '1px solid var(--rule)' }}>
                    <td style={{ padding: '0.28rem 0.4rem', color: 'var(--ink-soft)' }}>{slot}</td>
                    {filtered.map((m) => {
                      const v = m.slot_accuracy[slot] ?? 0;
                      const low = v < 0.9;
                      return (
                        <td
                          key={m.model_id}
                          style={{
                            textAlign: 'right',
                            padding: '0.28rem 0.4rem',
                            background: low ? 'var(--accent-wash)' : 'transparent',
                            color: low ? 'var(--accent)' : v >= 0.995 ? 'var(--ink)' : 'var(--ink-soft)',
                            fontWeight: low ? 600 : 400,
                          }}
                        >
                          {(v * 100).toFixed(1)}%
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div style={{ ...monoStyle, fontSize: '0.75rem', color: 'var(--ink-soft)', marginBottom: '0.4rem', textTransform: 'uppercase' }}>
            B. 3-Lab Decoder Breakdown & Own-Family Bias Check (Gemma vs. Qwen+Mistral)
          </div>
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.8rem', ...monoStyle }}>
              <thead>
                <tr style={{ borderTop: '1px solid var(--ink)', borderBottom: '1px solid var(--ink)' }}>
                  <th style={{ textAlign: 'left', padding: '0.38rem 0.4rem' }}>Model</th>
                  <th style={{ textAlign: 'right', padding: '0.38rem 0.4rem' }}>Panel RCR</th>
                  <th style={{ textAlign: 'right', padding: '0.38rem 0.4rem' }}>Qwen3.5-9B</th>
                  <th style={{ textAlign: 'right', padding: '0.38rem 0.4rem' }}>Gemma-4-26B</th>
                  <th style={{ textAlign: 'right', padding: '0.38rem 0.4rem' }}>Ministral-8B</th>
                  <th style={{ textAlign: 'right', padding: '0.38rem 0.4rem' }}>Gemma − (Q+M)/2</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((m) => {
                  const q = m.per_decoder_rcr[DECODER_QWEN] ?? 0;
                  const g = m.per_decoder_rcr[DECODER_GEMMA] ?? 0;
                  const mi = m.per_decoder_rcr[DECODER_MISTRAL] ?? 0;
                  const delta = g - (q + mi) / 2;
                  return (
                    <tr key={m.model_id} style={{ borderBottom: '1px solid var(--rule)' }}>
                      <td style={{ padding: '0.35rem 0.4rem', ...serifStyle }}>{shortModelName(m.display_name)}</td>
                      <td style={{ textAlign: 'right', padding: '0.35rem 0.4rem', fontWeight: 600 }}>
                        {m.metrics.rcr_mean.toFixed(3)}
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.35rem 0.4rem' }}>{q.toFixed(3)}</td>
                      <td style={{ textAlign: 'right', padding: '0.35rem 0.4rem' }}>{g.toFixed(3)}</td>
                      <td style={{ textAlign: 'right', padding: '0.35rem 0.4rem' }}>{mi.toFixed(3)}</td>
                      <td style={{ textAlign: 'right', padding: '0.35rem 0.4rem', color: delta < 0 ? 'var(--accent)' : 'var(--ink-soft)' }}>
                        {delta >= 0 ? '+' : ''}
                        {delta.toFixed(3)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p style={{ ...monoStyle, fontSize: '0.72rem', color: 'var(--muted)', marginTop: '0.5rem' }}>
            Gemma-4-26B gives a smaller lift to Gemini 4 Neon (+0.073) than to GPT-6.3 Astra (+0.099) or Claude Opus 5.5 (+0.092), and is the lowest decoder on Gemini 4 Carbon (-0.051)—confirming zero Google own-family bias.
          </p>
        </div>
      )}
    </div>
  );
}
