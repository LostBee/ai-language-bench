import { useMemo, useState } from 'react';
import summaryV1Raw from '../data/summary.json';
import summaryV01Raw from '../data/summary_v0.1.0.json';

type DatasetVersion = 'v1.0.0' | 'v0.1.0';
type ViewTab = 'rankings' | 'frontiers' | 'diagnostics' | 'diff';
type FrontierAxis = 'reliability' | 'cost';
type SortKey =
  | 'rcr_mean'
  | 'rcr_worst_run'
  | 'pass_at_k'
  | 'full_recovery_rate'
  | 'spec_lift'
  | 'mean_raw_ratio'
  | 'cost_usd';

interface ModelMetrics {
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
  naturalistic_rcr?: number;
  domain_gap: number;
  nospec_rcr: number | null;
  spec_lift: number | null;
  lofo_rcr: number | null;
}

interface ModelUsage {
  prompt_tokens: number;
  completion_tokens: number;
  reasoning_tokens: number;
  cost_usd: number;
  repair_runs: number;
  truncated_runs: number;
}

interface ModelEntry {
  rank: number;
  model_id: string;
  display_name: string;
  provider: string;
  runs: number;
  metrics: ModelMetrics;
  per_run_rcr: number[];
  per_run_spec_chars: number[];
  per_decoder_rcr: Record<string, number>;
  slot_accuracy: Record<string, number>;
  model_usage: ModelUsage;
}

interface ExpertRefEntry {
  model_id: string;
  display_name: string;
  provider: string;
  runs: number;
  metrics: ModelMetrics;
  per_run_rcr: number[];
  per_decoder_rcr: Record<string, number>;
  slot_accuracy: Record<string, number>;
  model_usage: ModelUsage;
}

interface BaselineEntry {
  rcr: number;
  fidelity?: number;
  full_rec?: number;
  mean_raw_ratio?: number;
  spec_lift?: number;
}

interface SecondaryPanelEntry {
  primary_rcr: number;
  secondary_rcr: number;
  delta_rcr: number;
  secondary_ci95_low: number;
  secondary_ci95_high: number;
  primary_full_rec: number;
  secondary_full_rec: number;
  delta_full_rec: number;
}

interface SpecCapEntry {
  rcr_3000: number;
  rcr_1000: number;
  delta_rcr: number;
  full_rec_3000: number;
  full_rec_1000: number;
  delta_full_rec: number;
  mean_spec_chars_1000: number;
  runs_1000: number;
}

interface SummaryDataset {
  version: string;
  date: string;
  test_count: number;
  dev_count: number;
  runs_per_model: number;
  commitment_sha256: string;
  strata_counts: Record<string, number>;
  baselines: {
    plain_english: BaselineEntry;
    boilerplate_stripped?: BaselineEntry;
    empty: BaselineEntry;
    shorthand_3line: BaselineEntry;
    expert_reference?: BaselineEntry;
  };
  expert_reference?: ExpertRefEntry;
  ablations?: {
    secondary_panel?: {
      models: Record<string, SecondaryPanelEntry>;
    };
    spec_cap_1000?: {
      spec_max_chars: number;
      models: Record<string, SpecCapEntry>;
    };
  };
  models: ModelEntry[];
}

const SUMMARY_V1 = summaryV1Raw as unknown as SummaryDataset;
const SUMMARY_V01 = summaryV01Raw as unknown as SummaryDataset;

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

const V1_FRONTIER_LABELED: ReadonlySet<string> = new Set([
  'google/gemini-4-neon',
  'qwen/qwen4-max',
  'anthropic/claude-haiku-5.5',
  'openai/gpt-6.3-astra',
  'google/gemma-4-31b-it',
  'anthropic/claude-opus-5.5',
  'openai/gpt-6.2-sol',
  'x-ai/grok-4.7',
  'deepseek/deepseek-v4-pro',
]);

function shortModelName(displayName: string): string {
  return displayName.replace(/\s*\(Medium\)$/i, '');
}

function compactColHeader(displayName: string): string {
  return shortModelName(displayName)
    .replace('Gemini 4 ', 'G4 ')
    .replace('Gemini 3.8 ', 'G3.8 ')
    .replace('Gemma 4 31B IT', 'Gemma 31B')
    .replace('Claude ', 'Cl. ')
    .replace('Mistral Large 4', 'Mistral L4')
    .replace('Llama 4 Maverick', 'Llama 4')
    .replace('DeepSeek V4 Pro', 'DS V4');
}

function getSortValue(m: ModelEntry, key: SortKey): number {
  if (key === 'cost_usd') return m.model_usage.cost_usd;
  if (key === 'spec_lift') return m.metrics.spec_lift ?? -999;
  return m.metrics[key];
}

function validRunStats(m: ModelEntry): { validCount: number; validMean: number | null } {
  const valid = m.per_run_rcr.filter((v) => v > 0.4001);
  if (valid.length === m.per_run_rcr.length || valid.length === 0) {
    return { validCount: valid.length, validMean: null };
  }
  const sum = valid.reduce((a, b) => a + b, 0);
  return { validCount: valid.length, validMean: sum / valid.length };
}

export default function CodebookDashboard() {
  const [datasetVersion, setDatasetVersion] = useState<DatasetVersion>('v1.0.0');
  const [provider, setProvider] = useState<string>('All');
  const [tab, setTab] = useState<ViewTab>('rankings');
  const [frontierAxis, setFrontierAxis] = useState<FrontierAxis>('reliability');
  const [sortKey, setSortKey] = useState<SortKey>('rcr_mean');
  const [sortDesc, setSortDesc] = useState<boolean>(true);
  const [selectedId, setSelectedId] = useState<string>(SUMMARY_V1.models[0]?.model_id ?? '');

  const activeData = datasetVersion === 'v1.0.0' ? SUMMARY_V1 : SUMMARY_V01;
  const models = activeData.models;
  const isV1 = datasetVersion === 'v1.0.0';
  const plainRcr = activeData.baselines.plain_english.rcr;
  const boilerplateRcr = activeData.baselines.boilerplate_stripped?.rcr ?? null;
  const shorthandRcr = activeData.baselines.shorthand_3line.rcr;
  const expertRef = activeData.expert_reference ?? null;

  const providers = useMemo(() => {
    const seen: string[] = [];
    for (const m of models) {
      if (!seen.includes(m.provider)) seen.push(m.provider);
    }
    return ['All', ...seen];
  }, [models]);

  const filtered = useMemo(() => {
    const base = provider === 'All' ? [...models] : models.filter((m) => m.provider === provider);
    base.sort((a, b) => {
      const av = getSortValue(a, sortKey);
      const bv = getSortValue(b, sortKey);
      return sortDesc ? bv - av : av - bv;
    });
    return base;
  }, [models, provider, sortKey, sortDesc]);

  const leader = models[0];
  const mostReliable = useMemo(
    () => [...models].sort((a, b) => b.metrics.full_recovery_rate - a.metrics.full_recovery_rate)[0],
    [models],
  );
  const totalSpend = useMemo(
    () => models.reduce((acc, m) => acc + m.model_usage.cost_usd, 0),
    [models],
  );
  const clearShorthandCount = useMemo(
    () => models.filter((m) => m.metrics.rcr_mean > shorthandRcr).length,
    [models, shorthandRcr],
  );
  const totalRuns = useMemo(() => models.reduce((acc, m) => acc + m.runs, 0), [models]);

  const selectedModel = useMemo(
    () => models.find((m) => m.model_id === selectedId) ?? leader,
    [models, selectedId, leader],
  );

  // Overlapping models for v0.1.0 -> v1.0.0 comparison tab
  const overlapRows = useMemo(() => {
    const v1ById = new Map(SUMMARY_V1.models.map((m) => [m.model_id, m]));
    return SUMMARY_V01.models
      .filter((m0) => v1ById.has(m0.model_id))
      .map((m0) => {
        const m1 = v1ById.get(m0.model_id)!;
        return {
          model_id: m0.model_id,
          name: shortModelName(m1.display_name),
          v01_rank: m0.rank,
          v1_rank: m1.rank,
          v01_rcr: m0.metrics.rcr_mean,
          v1_rcr: m1.metrics.rcr_mean,
          delta_rcr: m1.metrics.rcr_mean - m0.metrics.rcr_mean,
          v01_full: m0.metrics.full_recovery_rate,
          v1_full: m1.metrics.full_recovery_rate,
          v01_lo: m0.metrics.mean_raw_ratio,
          v1_lo: m1.metrics.mean_raw_ratio,
          v1_nat: m1.metrics.naturalistic_rcr ?? null,
        };
      });
  }, []);

  // Panel 2 rows sorted by Panel 2 RCR
  const panel2Rows = useMemo(() => {
    const secMap = SUMMARY_V1.ablations?.secondary_panel?.models;
    if (!secMap) return [];
    const items = SUMMARY_V1.models
      .filter((m) => secMap[m.model_id] !== undefined)
      .map((m) => ({
        model_id: m.model_id,
        name: shortModelName(m.display_name),
        provider: m.provider,
        p1Rank: m.rank,
        ...secMap[m.model_id],
      }))
      .sort((a, b) => b.secondary_rcr - a.secondary_rcr);
    return items.map((row, idx) => ({ ...row, p2Rank: idx + 1 }));
  }, []);

  const specCapRows = useMemo(() => {
    const capMap = SUMMARY_V1.ablations?.spec_cap_1000?.models;
    if (!capMap) return [];
    return SUMMARY_V1.models
      .filter((m) => capMap[m.model_id] !== undefined)
      .map((m) => ({
        model_id: m.model_id,
        name: shortModelName(m.display_name),
        ...capMap[m.model_id],
      }))
      .sort((a, b) => b.rcr_1000 - a.rcr_1000);
  }, []);

  if (!leader || !mostReliable) {
    return null;
  }

  function handleVersionSwitch(next: DatasetVersion) {
    setDatasetVersion(next);
    setProvider('All');
    const nextModels = next === 'v1.0.0' ? SUMMARY_V1.models : SUMMARY_V01.models;
    setSelectedId(nextModels[0]?.model_id ?? '');
    if (tab === 'diff') {
      setTab('rankings');
    }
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

  const monoStyle = { fontFamily: 'var(--mono)' };
  const serifStyle = { fontFamily: 'var(--serif)' };

  const btnStyle = (active: boolean) => ({
    fontFamily: 'var(--mono)',
    fontSize: '0.73rem',
    letterSpacing: '0.02em',
    padding: '0.3rem 0.6rem',
    border: `1px solid ${active ? 'var(--accent)' : 'var(--rule)'}`,
    background: active ? 'var(--accent-wash)' : 'transparent',
    color: active ? 'var(--accent)' : 'var(--ink)',
    cursor: 'pointer',
    borderRadius: 0,
  });

  // --- SVG geometry for Rankings Dot & Whisker chart ---
  const chartW = 760;
  const rowH = isV1 ? 30 : 38;
  const padL = 165;
  const padR = 56;
  const padT = 28;
  const padB = 34;
  const rcrMin = isV1 ? 0.35 : 0.85;
  const rcrMax = isV1 ? 1.62 : 1.85;
  const rcrTicks = isV1 ? [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6] : [1.0, 1.2, 1.4, 1.6, 1.8];
  const xRcr = (v: number) =>
    padL + ((Math.max(rcrMin, Math.min(rcrMax, v)) - rcrMin) / (rcrMax - rcrMin)) * (chartW - padL - padR);
  const rankChartH = padT + filtered.length * rowH + padB;

  // --- SVG geometry for Frontier scatter chart ---
  const scatW = 760;
  const scatH = 320;
  const sPadL = 62;
  const sPadR = 28;
  const sPadT = 24;
  const sPadB = 42;
  const loMin = isV1 ? 0.20 : 0.50;
  const loMax = isV1 ? 0.90 : 0.88;
  const loTicks = isV1 ? [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85] : [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85];
  const fullMin = isV1 ? 0.05 : 0.15;
  const fullTicks = isV1 ? [0.1, 0.3, 0.5, 0.7, 0.9] : [0.2, 0.4, 0.6, 0.8, 1.0];
  const costMax = isV1 ? 3.4 : 5.5;
  const costTicks = isV1 ? [0, 0.5, 1, 1.5, 2, 2.5, 3] : [0, 1, 2, 3, 4, 5];
  const yRcrMin = isV1 ? 0.55 : 0.95;
  const yRcrMax = isV1 ? 1.60 : 1.85;
  const yRcrTicks = isV1 ? [0.6, 0.8, 1.0, 1.2, 1.4, 1.6] : [1.0, 1.2, 1.4, 1.6, 1.8];

  const xRatio = (r: number) => sPadL + ((r - loMin) / (loMax - loMin)) * (scatW - sPadL - sPadR);
  const yFull = (f: number) => scatH - sPadB - ((f - fullMin) / (1.0 - fullMin)) * (scatH - sPadT - sPadB);
  const xCost = (c: number) => sPadL + (c / costMax) * (scatW - sPadL - sPadR);
  const yRcr = (v: number) => scatH - sPadB - ((v - yRcrMin) / (yRcrMax - yRcrMin)) * (scatH - sPadT - sPadB);

  return (
    <div style={{ ...serifStyle, color: 'var(--ink)', width: '100%' }}>
      {/* Dataset Version Switcher Strip */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: '0.5rem',
          paddingBottom: '0.65rem',
          marginBottom: '0.65rem',
          borderBottom: '1px solid var(--rule)',
        }}
      >
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '0.35rem' }}>
          <span style={{ ...monoStyle, fontSize: '0.72rem', color: 'var(--muted)', textTransform: 'uppercase', marginRight: '0.2rem' }}>
            Dataset:
          </span>
          <button
            type="button"
            style={btnStyle(datasetVersion === 'v1.0.0' && tab !== 'diff')}
            onClick={() => handleVersionSwitch('v1.0.0')}
          >
            v1.0.0 (Current · 15 models, 100 items)
          </button>
          <button
            type="button"
            style={btnStyle(datasetVersion === 'v0.1.0' && tab !== 'diff')}
            onClick={() => handleVersionSwitch('v0.1.0')}
          >
            v0.1.0 (Pilot · 6 models, 60 items)
          </button>
        </div>
        <button
          type="button"
          style={btnStyle(tab === 'diff')}
          onClick={() => setTab('diff')}
        >
          Why v0.1.0 &amp; v1.0.0 differ
        </button>
      </div>

      {/* Notice banner when viewing retired v0.1.0 */}
      {!isV1 && tab !== 'diff' && (
        <div
          style={{
            borderLeft: '2px solid var(--accent)',
            background: 'var(--accent-wash)',
            padding: '0.45rem 0.7rem',
            marginBottom: '0.8rem',
            fontSize: '0.84rem',
            color: 'var(--ink-soft)',
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: '0.5rem',
          }}
        >
          <span>
            Viewing retired <strong>v0.1.0 pilot</strong> (6 models × 60 templated items, Dec 15). Scores are not directly comparable to v1.0.0.
          </span>
          <button
            type="button"
            onClick={() => setTab('diff')}
            style={{
              ...monoStyle,
              fontSize: '0.72rem',
              background: 'transparent',
              border: 'none',
              color: 'var(--accent)',
              cursor: 'pointer',
              textDecoration: 'underline',
              padding: 0,
            }}
          >
            Compare v0.1.0 vs. v1.0.0 →
          </button>
        </div>
      )}

      {/* Top KPI Strip (hidden on Diff tab) */}
      {tab !== 'diff' && (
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
              Top Model RCR ({activeData.version})
            </div>
            <div style={{ ...monoStyle, fontSize: '1.2rem', fontWeight: 600, color: 'var(--accent)' }}>
              {leader.metrics.rcr_mean.toFixed(3)}x
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--ink-soft)' }}>
              {shortModelName(leader.display_name)}
              {expertRef ? ` (ties Expert ${expertRef.metrics.rcr_mean.toFixed(3)}x)` : ''}
            </div>
          </div>
          <div>
            <div style={{ ...monoStyle, fontSize: '0.7rem', color: 'var(--muted)', textTransform: 'uppercase' }}>
              Highest Model Full-Rec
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
              {shorthandRcr.toFixed(3)}x
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--ink-soft)' }}>
              {clearShorthandCount} / {models.length} models clear 3-line baseline
            </div>
          </div>
          <div>
            <div style={{ ...monoStyle, fontSize: '0.7rem', color: 'var(--muted)', textTransform: 'uppercase' }}>
              Evaluation Scope
            </div>
            <div style={{ ...monoStyle, fontSize: '1.2rem', fontWeight: 600 }}>
              {totalRuns} runs · {activeData.test_count} items
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--ink-soft)' }}>
              {models.length} models × {activeData.runs_per_model} runs · ${totalSpend.toFixed(2)}
            </div>
          </div>
        </div>
      )}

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
            1. Rankings &amp; Run Spread
          </button>
          <button type="button" role="tab" aria-selected={tab === 'frontiers'} style={btnStyle(tab === 'frontiers')} onClick={() => setTab('frontiers')}>
            2. Compression &amp; Cost Frontiers
          </button>
          <button type="button" role="tab" aria-selected={tab === 'diagnostics'} style={btnStyle(tab === 'diagnostics')} onClick={() => setTab('diagnostics')}>
            3. {isV1 ? 'Slots, Bias & Panel 2' : '16-Slot Matrix & Bias Audit'}
          </button>
          <button type="button" role="tab" aria-selected={tab === 'diff'} style={btnStyle(tab === 'diff')} onClick={() => setTab('diff')}>
            4. v0.1.0 → v1.0.0 Diff
          </button>
        </div>

        {tab !== 'diff' && (
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '0.25rem' }}>
            <span style={{ ...monoStyle, fontSize: '0.7rem', color: 'var(--muted)', marginRight: '0.15rem' }}>
              Lab:
            </span>
            {providers.map((p) => (
              <button key={p} type="button" style={btnStyle(provider === p)} onClick={() => setProvider(p)}>
                {p}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* VIEW 1: Rankings & Run Spread */}
      {tab === 'rankings' && (
        <div>
          <svg
            viewBox={`0 0 ${chartW} ${rankChartH}`}
            style={{ width: '100%', height: 'auto', display: 'block', marginBottom: '1rem' }}
            role="img"
            aria-label={`AI Language Bench: Codebook Relay ${activeData.version} RCR rankings with 95% confidence intervals and 5 individual run scores`}
          >
            {/* Gridlines */}
            {rcrTicks.map((tick) => (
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

            {/* Plain English reference */}
            <line
              x1={xRcr(plainRcr)}
              y1={padT - 8}
              x2={xRcr(plainRcr)}
              y2={rankChartH - padB}
              stroke="var(--ink)"
              strokeDasharray="2 3"
              strokeWidth={1}
            />
            <text
              x={xRcr(plainRcr)}
              y={padT - 12}
              textAnchor="middle"
              fill="var(--muted)"
              fontSize="9.5"
              fontFamily="var(--mono)"
            >
              Plain ({plainRcr.toFixed(2)})
            </text>

            {/* Boilerplate-stripped subtle reference (v1.0.0) */}
            {boilerplateRcr !== null && (
              <line
                x1={xRcr(boilerplateRcr)}
                y1={padT - 6}
                x2={xRcr(boilerplateRcr)}
                y2={rankChartH - padB}
                stroke="var(--muted)"
                strokeDasharray="1 3"
                strokeWidth={1}
              />
            )}

            {/* 3-line Shorthand reference */}
            <line
              x1={xRcr(shorthandRcr)}
              y1={padT - 8}
              x2={xRcr(shorthandRcr)}
              y2={rankChartH - padB}
              stroke="var(--ink)"
              strokeDasharray="4 3"
              strokeWidth={1.1}
            />
            <text
              x={xRcr(shorthandRcr)}
              y={padT - 12}
              textAnchor="middle"
              fill="var(--ink-soft)"
              fontSize="9.5"
              fontFamily="var(--mono)"
            >
              Shorthand ({shorthandRcr.toFixed(2)})
            </text>

            {/* Blind Expert Reference (v1.0.0) */}
            {expertRef && (
              <>
                <line
                  x1={xRcr(expertRef.metrics.rcr_mean)}
                  y1={padT - 8}
                  x2={xRcr(expertRef.metrics.rcr_mean)}
                  y2={rankChartH - padB}
                  stroke="var(--accent)"
                  strokeDasharray="5 3"
                  strokeWidth={1.1}
                />
                <text
                  x={xRcr(expertRef.metrics.rcr_mean)}
                  y={padT - 12}
                  textAnchor="middle"
                  fill="var(--accent)"
                  fontSize="9.5"
                  fontFamily="var(--mono)"
                >
                  Expert Ref ({expertRef.metrics.rcr_mean.toFixed(2)})
                </text>
              </>
            )}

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
                      y={padT + i * rowH + 1}
                      width={chartW}
                      height={rowH - 2}
                      fill="var(--accent-wash)"
                    />
                  )}
                  <text
                    x={padL - 10}
                    y={y + 4}
                    textAnchor="end"
                    fill={isTop ? 'var(--accent)' : 'var(--ink)'}
                    fontSize={isV1 ? '11.2' : '12'}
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
                      cy={y + (rIdx - 2) * 1.9}
                      r={2.3}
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
                  <circle cx={xRcr(m.metrics.rcr_mean)} cy={y} r={4.2} fill={strokeCol} />
                  {/* Numeric label */}
                  <text
                    x={chartW - padR + 8}
                    y={y + 4}
                    textAnchor="start"
                    fill={strokeCol}
                    fontSize="11"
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
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.82rem' }}>
              <thead>
                <tr style={{ borderTop: '1px solid var(--ink)', borderBottom: '1px solid var(--ink)' }}>
                  <th style={{ textAlign: 'left', padding: '0.42rem 0.35rem', ...monoStyle, fontSize: '0.7rem' }}>Model</th>
                  <th style={{ textAlign: 'right', padding: '0.42rem 0.35rem', ...monoStyle, fontSize: '0.7rem', cursor: 'pointer' }} onClick={() => handleSort('rcr_mean')}>
                    RCR (95% CI){sortArrow('rcr_mean')}
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.42rem 0.35rem', ...monoStyle, fontSize: '0.7rem', cursor: 'pointer' }} onClick={() => handleSort('rcr_worst_run')}>
                    Worst{sortArrow('rcr_worst_run')}
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.42rem 0.35rem', ...monoStyle, fontSize: '0.7rem', cursor: 'pointer' }} onClick={() => handleSort('pass_at_k')}>
                    pass^5{sortArrow('pass_at_k')}
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.42rem 0.35rem', ...monoStyle, fontSize: '0.7rem', cursor: 'pointer' }} onClick={() => handleSort('full_recovery_rate')}>
                    Full-Rec{sortArrow('full_recovery_rate')}
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.42rem 0.35rem', ...monoStyle, fontSize: '0.7rem', cursor: 'pointer' }} onClick={() => handleSort('spec_lift')}>
                    Spec Lift{sortArrow('spec_lift')}
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.42rem 0.35rem', ...monoStyle, fontSize: '0.7rem', cursor: 'pointer' }} onClick={() => handleSort('mean_raw_ratio')}>
                    L/O{sortArrow('mean_raw_ratio')}
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.42rem 0.35rem', ...monoStyle, fontSize: '0.7rem' }}>
                    {isV1 ? 'Core / Hid / Nat' : 'Core / Hid'}
                  </th>
                  <th style={{ textAlign: 'right', padding: '0.42rem 0.35rem', ...monoStyle, fontSize: '0.7rem', cursor: 'pointer' }} onClick={() => handleSort('cost_usd')}>
                    Cost{sortArrow('cost_usd')}
                  </th>
                </tr>
              </thead>
              <tbody>
                {expertRef && provider === 'All' && (
                  <tr style={{ borderBottom: '1px solid var(--ink)', color: 'var(--ink-soft)', fontStyle: 'italic' }}>
                    <td style={{ padding: '0.38rem 0.35rem' }}>
                      Blind Expert Reference (CRC-1, 1 run)
                    </td>
                    <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle, fontStyle: 'normal', fontWeight: 600 }}>
                      {expertRef.metrics.rcr_mean.toFixed(3)}{' '}
                      <span style={{ color: 'var(--muted)', fontWeight: 400, fontSize: '0.73rem' }}>
                        [{expertRef.metrics.rcr_ci95_low.toFixed(2)}, {expertRef.metrics.rcr_ci95_high.toFixed(2)}]
                      </span>
                    </td>
                    <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle, fontStyle: 'normal' }}>
                      {expertRef.metrics.rcr_worst_run.toFixed(3)}
                    </td>
                    <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle, fontStyle: 'normal' }}>
                      —
                    </td>
                    <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle, fontStyle: 'normal' }}>
                      {(expertRef.metrics.full_recovery_rate * 100).toFixed(1)}%
                    </td>
                    <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle, fontStyle: 'normal' }}>
                      +{expertRef.metrics.spec_lift?.toFixed(3)}
                    </td>
                    <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle, fontStyle: 'normal' }}>
                      {expertRef.metrics.mean_raw_ratio.toFixed(2)}
                    </td>
                    <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle, fontStyle: 'normal' }}>
                      {expertRef.metrics.in_domain_rcr.toFixed(2)} / {expertRef.metrics.hidden_domain_rcr.toFixed(2)} / {(expertRef.metrics.naturalistic_rcr ?? 0).toFixed(2)}
                    </td>
                    <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle, fontStyle: 'normal' }}>
                      ${expertRef.model_usage.cost_usd.toFixed(2)}
                    </td>
                  </tr>
                )}
                {filtered.map((m) => {
                  const isTop = m.rank === 1;
                  const isSel = m.model_id === selectedId;
                  const vr = validRunStats(m);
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
                      <td style={{ padding: '0.38rem 0.35rem', fontWeight: isTop ? 600 : 400, color: isTop ? 'var(--accent)' : 'var(--ink)' }}>
                        <span>{shortModelName(m.display_name)}</span>
                        {vr.validMean !== null && (
                          <span style={{ ...monoStyle, fontSize: '0.68rem', color: 'var(--muted)', marginLeft: '0.35rem' }}>
                            ({vr.validCount}/{m.runs} valid: {vr.validMean.toFixed(2)})
                          </span>
                        )}
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle, fontWeight: 600, color: isTop ? 'var(--accent)' : 'var(--ink)' }}>
                        {m.metrics.rcr_mean.toFixed(3)}{' '}
                        <span style={{ color: 'var(--muted)', fontWeight: 400, fontSize: '0.73rem' }}>
                          [{m.metrics.rcr_ci95_low.toFixed(2)}, {m.metrics.rcr_ci95_high.toFixed(2)}]
                        </span>
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle }}>
                        {m.metrics.rcr_worst_run.toFixed(3)}
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle }}>
                        {(m.metrics.pass_at_k * 100).toFixed(1)}%
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle }}>
                        {(m.metrics.full_recovery_rate * 100).toFixed(1)}%
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle }}>
                        {m.metrics.spec_lift !== null ? `${m.metrics.spec_lift >= 0 ? '+' : ''}${m.metrics.spec_lift.toFixed(3)}` : '—'}
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle }}>
                        {m.metrics.mean_raw_ratio.toFixed(2)}
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle, color: 'var(--ink-soft)' }}>
                        {m.metrics.in_domain_rcr.toFixed(2)} / {m.metrics.hidden_domain_rcr.toFixed(2)}
                        {isV1 && typeof m.metrics.naturalistic_rcr === 'number' ? ` / ${m.metrics.naturalistic_rcr.toFixed(2)}` : ''}
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.38rem 0.35rem', ...monoStyle }}>
                        ${m.model_usage.cost_usd.toFixed(2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p style={{ ...monoStyle, fontSize: '0.72rem', color: 'var(--muted)', marginTop: '0.5rem' }}>
            Hollow circles mark the 5 individual run RCR scores; solid dots and bars show the 5-run mean and item-level hierarchical bootstrap 95% CI.
            {boilerplateRcr !== null ? ` Subtle dotted line marks Boilerplate-Stripped English (${boilerplateRcr.toFixed(3)}x).` : ''} Click any column header to sort.
          </p>
        </div>
      )}

      {/* VIEW 2: Compression vs Reliability & Cost Frontiers */}
      {tab === 'frontiers' && (
        <div>
          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: '0.5rem', marginBottom: '0.7rem' }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
              <button type="button" style={btnStyle(frontierAxis === 'reliability')} onClick={() => setFrontierAxis('reliability')}>
                Raw Length Ratio (L/O) vs. Full-Recovery %
              </button>
              <button type="button" style={btnStyle(frontierAxis === 'cost')} onClick={() => setFrontierAxis('cost')}>
                5-Run Model Spend ($) vs. RCR
              </button>
            </div>
            {selectedModel && (
              <div style={{ ...monoStyle, fontSize: '0.72rem', color: 'var(--ink-soft)' }}>
                Selected: <strong style={{ color: 'var(--accent)' }}>{shortModelName(selectedModel.display_name)}</strong> · RCR {selectedModel.metrics.rcr_mean.toFixed(3)}x · Full-Rec {(selectedModel.metrics.full_recovery_rate * 100).toFixed(1)}% · L/O {selectedModel.metrics.mean_raw_ratio.toFixed(2)} · ${selectedModel.model_usage.cost_usd.toFixed(2)}
              </div>
            )}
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
                {loTicks.map((xt) => (
                  <g key={xt}>
                    <line x1={xRatio(xt)} y1={sPadT} x2={xRatio(xt)} y2={scatH - sPadB} stroke="var(--rule)" />
                    <text x={xRatio(xt)} y={scatH - sPadB + 15} textAnchor="middle" fill="var(--muted)" fontSize="10" fontFamily="var(--mono)">
                      {xt.toFixed(2)}
                    </text>
                  </g>
                ))}
                {fullTicks.map((yt) => (
                  <g key={yt}>
                    <line x1={sPadL} y1={yFull(yt)} x2={scatW - sPadR} y2={yFull(yt)} stroke="var(--rule)" />
                    <text x={sPadL - 8} y={yFull(yt) + 3.5} textAnchor="end" fill="var(--muted)" fontSize="10" fontFamily="var(--mono)">
                      {(yt * 100).toFixed(0)}%
                    </text>
                  </g>
                ))}
                <text x={(sPadL + scatW - sPadR) / 2} y={scatH - 8} textAnchor="middle" fill="var(--ink-soft)" fontSize="10.5" fontFamily="var(--mono)">
                  Raw Encoded Length Ratio L/O (lower = tighter compression; invalid runs drag L/O left)
                </text>
                {expertRef && (
                  <g>
                    <rect
                      x={xRatio(expertRef.metrics.mean_raw_ratio) - 4.5}
                      y={yFull(expertRef.metrics.full_recovery_rate) - 4.5}
                      width={9}
                      height={9}
                      fill="none"
                      stroke="var(--accent)"
                      strokeWidth={1.6}
                    />
                    <text
                      x={xRatio(expertRef.metrics.mean_raw_ratio) + 8}
                      y={yFull(expertRef.metrics.full_recovery_rate) + 3.5}
                      fill="var(--accent)"
                      fontSize="10.5"
                      fontFamily="var(--mono)"
                    >
                      Expert Ref CRC-1 (0.68, 92%)
                    </text>
                  </g>
                )}
                {filtered.map((m) => {
                  const cx = xRatio(m.metrics.mean_raw_ratio);
                  const cy = yFull(m.metrics.full_recovery_rate);
                  const isTop = m.rank === 1;
                  const isSel = m.model_id === selectedId;
                  const fill = isTop || isSel ? 'var(--accent)' : 'var(--ink)';
                  const showLabel = !isV1 || isSel || V1_FRONTIER_LABELED.has(m.model_id);
                  const alignRight = m.metrics.mean_raw_ratio > (isV1 ? 0.72 : 0.75);
                  return (
                    <g key={m.model_id} style={{ cursor: 'pointer' }} onClick={() => setSelectedId(m.model_id)}>
                      <title>{`${shortModelName(m.display_name)}: L/O ${m.metrics.mean_raw_ratio.toFixed(2)}, Full-Rec ${(m.metrics.full_recovery_rate * 100).toFixed(1)}%, RCR ${m.metrics.rcr_mean.toFixed(3)}x`}</title>
                      <circle cx={cx} cy={cy} r={isTop || isSel ? 5.8 : 4.2} fill={fill} />
                      {showLabel && (
                        <text
                          x={cx + (alignRight ? -8 : 8)}
                          y={cy + (m.model_id === 'google/gemini-4-carbon' || m.model_id === 'anthropic/claude-opus-5.5' ? 13 : -6)}
                          textAnchor={alignRight ? 'end' : 'start'}
                          fill={fill}
                          fontSize="10.5"
                          fontWeight={isTop || isSel ? 600 : 400}
                          fontFamily="var(--serif)"
                        >
                          {shortModelName(m.display_name)} ({(m.metrics.full_recovery_rate * 100).toFixed(0)}%)
                        </text>
                      )}
                    </g>
                  );
                })}
              </>
            ) : (
              <>
                {costTicks.map((xt) => (
                  <g key={xt}>
                    <line x1={xCost(xt)} y1={sPadT} x2={xCost(xt)} y2={scatH - sPadB} stroke="var(--rule)" />
                    <text x={xCost(xt)} y={scatH - sPadB + 15} textAnchor="middle" fill="var(--muted)" fontSize="10" fontFamily="var(--mono)">
                      ${xt.toFixed(isV1 && xt % 1 !== 0 ? 1 : 0)}
                    </text>
                  </g>
                ))}
                {yRcrTicks.map((yt) => (
                  <g key={yt}>
                    <line x1={sPadL} y1={yRcr(yt)} x2={scatW - sPadR} y2={yRcr(yt)} stroke="var(--rule)" />
                    <text x={sPadL - 8} y={yRcr(yt) + 3.5} textAnchor="end" fill="var(--muted)" fontSize="10" fontFamily="var(--mono)">
                      {yt.toFixed(1)}x
                    </text>
                  </g>
                ))}
                <line
                  x1={sPadL}
                  y1={yRcr(shorthandRcr)}
                  x2={scatW - sPadR}
                  y2={yRcr(shorthandRcr)}
                  stroke="var(--ink)"
                  strokeDasharray="4 3"
                />
                <text x={scatW - sPadR - 4} y={yRcr(shorthandRcr) - 5} textAnchor="end" fill="var(--muted)" fontSize="9.5" fontFamily="var(--mono)">
                  3-Line Shorthand ({shorthandRcr.toFixed(2)}x)
                </text>
                <text x={(sPadL + scatW - sPadR) / 2} y={scatH - 8} textAnchor="middle" fill="var(--ink-soft)" fontSize="10.5" fontFamily="var(--mono)">
                  Total Model API Cost Across 5 Independent Runs (USD)
                </text>
                {filtered.map((m) => {
                  const cx = xCost(m.model_usage.cost_usd);
                  const cy = yRcr(m.metrics.rcr_mean);
                  const isTop = m.rank === 1;
                  const isSel = m.model_id === selectedId;
                  const fill = isTop || isSel ? 'var(--accent)' : 'var(--ink)';
                  const showLabel = !isV1 || isSel || V1_FRONTIER_LABELED.has(m.model_id);
                  const alignRight = m.model_usage.cost_usd > costMax * 0.72;
                  return (
                    <g key={m.model_id} style={{ cursor: 'pointer' }} onClick={() => setSelectedId(m.model_id)}>
                      <title>{`${shortModelName(m.display_name)}: $${m.model_usage.cost_usd.toFixed(2)}, RCR ${m.metrics.rcr_mean.toFixed(3)}x`}</title>
                      <circle cx={cx} cy={cy} r={isTop || isSel ? 5.8 : 4.2} fill={fill} />
                      {showLabel && (
                        <text
                          x={cx + (alignRight ? -8 : 8)}
                          y={cy + (m.model_id === 'google/gemma-4-31b-it' ? 12 : -6)}
                          textAnchor={alignRight ? 'end' : 'start'}
                          fill={fill}
                          fontSize="10.5"
                          fontWeight={isTop || isSel ? 600 : 400}
                          fontFamily="var(--serif)"
                        >
                          {shortModelName(m.display_name)} (${m.model_usage.cost_usd.toFixed(2)})
                        </text>
                      )}
                    </g>
                  );
                })}
              </>
            )}
          </svg>
          <p style={{ ...monoStyle, fontSize: '0.72rem', color: 'var(--muted)', marginTop: '0.5rem' }}>
            {isV1
              ? frontierAxis === 'reliability'
                ? 'Click any dot to inspect its full metrics. Blind Expert Reference (CRC-1, square) sits far above all 15 models on lossless recovery (92.0%) despite matching Gemini 4 Neon on Byte-RCR (1.481x).'
                : 'Click any dot to inspect. Claude Haiku 5.5 ($0.09, 1.309x) and Gemma 4 31B IT ($0.08, 1.246x) anchor the budget frontier; Qwen4-Max ($0.55, 1.333x) and Gemini 4 Neon ($3.04, 1.481x) define the peak frontier.'
              : frontierAxis === 'reliability'
                ? 'Top-left is optimal (shortest messages + highest lossless recovery). Gemini 4 Neon and Claude Fable 5.2 define the v0.1.0 Pareto frontier.'
                : 'Top-left is optimal (highest RCR per dollar). Claude Opus 5.5 ($1.50) and Gemini 4 Neon ($2.38) dominate Gemini 4 Carbon ($5.04) in v0.1.0.'}
          </p>
        </div>
      )}

      {/* VIEW 3: 16-Slot Accuracy Matrix, 3-Lab Bias Audit & Panel 2 Transfer */}
      {tab === 'diagnostics' && (
        <div>
          <div style={{ ...monoStyle, fontSize: '0.74rem', color: 'var(--ink-soft)', marginBottom: '0.4rem', textTransform: 'uppercase' }}>
            A. Per-Slot Majority Accuracy Across All 16 Universal Slots (Cells &lt; 90% Highlighted)
          </div>
          <div style={{ overflowX: 'auto', marginBottom: '1.25rem' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.74rem', ...monoStyle }}>
              <thead>
                <tr style={{ borderTop: '1px solid var(--ink)', borderBottom: '1px solid var(--ink)' }}>
                  <th style={{ textAlign: 'left', padding: '0.32rem 0.35rem' }}>Slot</th>
                  {filtered.map((m) => (
                    <th key={m.model_id} style={{ textAlign: 'right', padding: '0.32rem 0.3rem', whiteSpace: 'nowrap' }}>
                      {compactColHeader(m.display_name)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {SLOT_ORDER.map((slot) => (
                  <tr key={slot} style={{ borderBottom: '1px solid var(--rule)' }}>
                    <td style={{ padding: '0.26rem 0.35rem', color: 'var(--ink-soft)' }}>{slot}</td>
                    {filtered.map((m) => {
                      const v = m.slot_accuracy[slot] ?? 0;
                      const low = v < 0.9;
                      return (
                        <td
                          key={m.model_id}
                          style={{
                            textAlign: 'right',
                            padding: '0.26rem 0.3rem',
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

          <div style={{ ...monoStyle, fontSize: '0.74rem', color: 'var(--ink-soft)', marginBottom: '0.4rem', textTransform: 'uppercase' }}>
            B. 3-Lab Primary Decoder Breakdown &amp; Leave-Own-Family-Out (LOFO)
          </div>
          <div style={{ overflowX: 'auto', marginBottom: isV1 ? '1.35rem' : '0.4rem' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.78rem', ...monoStyle }}>
              <thead>
                <tr style={{ borderTop: '1px solid var(--ink)', borderBottom: '1px solid var(--ink)' }}>
                  <th style={{ textAlign: 'left', padding: '0.36rem 0.35rem' }}>Model</th>
                  <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>Panel RCR</th>
                  <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>Qwen3.5-9B</th>
                  <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>Gemma-4-26B</th>
                  <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>Ministral-8B</th>
                  <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>LOFO (2-of-2)</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((m) => {
                  const q = m.per_decoder_rcr[DECODER_QWEN] ?? 0;
                  const g = m.per_decoder_rcr[DECODER_GEMMA] ?? 0;
                  const mi = m.per_decoder_rcr[DECODER_MISTRAL] ?? 0;
                  return (
                    <tr key={m.model_id} style={{ borderBottom: '1px solid var(--rule)' }}>
                      <td style={{ padding: '0.32rem 0.35rem', ...serifStyle }}>{shortModelName(m.display_name)}</td>
                      <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem', fontWeight: 600 }}>
                        {m.metrics.rcr_mean.toFixed(3)}
                      </td>
                      <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem' }}>{q.toFixed(3)}</td>
                      <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem' }}>{g.toFixed(3)}</td>
                      <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem' }}>{mi.toFixed(3)}</td>
                      <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem', color: m.metrics.lofo_rcr !== null ? 'var(--ink)' : 'var(--muted)' }}>
                        {m.metrics.lofo_rcr !== null ? m.metrics.lofo_rcr.toFixed(3) : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {isV1 && panel2Rows.length > 0 && (
            <>
              <div style={{ ...monoStyle, fontSize: '0.74rem', color: 'var(--ink-soft)', marginBottom: '0.4rem', textTransform: 'uppercase' }}>
                C. Secondary Panel Transfer (24B–35B: Qwen4-35B-A3B, Gemma-4-31B-IT, Mistral-Small-3.2-24B)
              </div>
              <div style={{ overflowX: 'auto', marginBottom: '1.25rem' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.78rem', ...monoStyle }}>
                  <thead>
                    <tr style={{ borderTop: '1px solid var(--ink)', borderBottom: '1px solid var(--ink)' }}>
                      <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>P2 Rk</th>
                      <th style={{ textAlign: 'left', padding: '0.36rem 0.35rem' }}>Model</th>
                      <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>P1 Rk</th>
                      <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>P1 RCR</th>
                      <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>P2 RCR</th>
                      <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>Δ RCR</th>
                      <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>P1 → P2 Full-Rec</th>
                    </tr>
                  </thead>
                  <tbody>
                    {panel2Rows
                      .filter((r) => provider === 'All' || r.provider === provider)
                      .map((r) => {
                        const isOpus = r.model_id === 'anthropic/claude-opus-5.5';
                        return (
                          <tr
                            key={r.model_id}
                            style={{
                              borderBottom: '1px solid var(--rule)',
                              background: isOpus ? 'var(--accent-wash)' : 'transparent',
                            }}
                          >
                            <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem', fontWeight: 600 }}>{r.p2Rank}</td>
                            <td style={{ padding: '0.32rem 0.35rem', ...serifStyle, color: isOpus ? 'var(--accent)' : 'var(--ink)', fontWeight: isOpus ? 600 : 400 }}>
                              {r.name}
                            </td>
                            <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem', color: 'var(--muted)' }}>#{r.p1Rank}</td>
                            <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem' }}>{r.primary_rcr.toFixed(3)}</td>
                            <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem', fontWeight: 600 }}>{r.secondary_rcr.toFixed(3)}</td>
                            <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem', color: r.delta_rcr >= 0.15 ? 'var(--accent)' : 'var(--ink-soft)' }}>
                              {r.delta_rcr >= 0 ? '+' : ''}{r.delta_rcr.toFixed(3)}
                            </td>
                            <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem' }}>
                              {(r.primary_full_rec * 100).toFixed(1)}% → {(r.secondary_full_rec * 100).toFixed(1)}%
                            </td>
                          </tr>
                        );
                      })}
                  </tbody>
                </table>
              </div>
            </>
          )}

          {isV1 && specCapRows.length > 0 && (
            <>
              <div style={{ ...monoStyle, fontSize: '0.74rem', color: 'var(--ink-soft)', marginBottom: '0.4rem', textTransform: 'uppercase' }}>
                D. Design K Ablation: 3,000-Char vs. 1,000-Char Rulebook Cap (4 Labs × 3 Runs)
              </div>
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.78rem', ...monoStyle }}>
                  <thead>
                    <tr style={{ borderTop: '1px solid var(--ink)', borderBottom: '1px solid var(--ink)' }}>
                      <th style={{ textAlign: 'left', padding: '0.36rem 0.35rem' }}>Model</th>
                      <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>3k RCR</th>
                      <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>1k RCR</th>
                      <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>Δ RCR</th>
                      <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>3k → 1k Full-Rec</th>
                      <th style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>Mean 1k Chars</th>
                    </tr>
                  </thead>
                  <tbody>
                    {specCapRows.map((r) => (
                      <tr key={r.model_id} style={{ borderBottom: '1px solid var(--rule)' }}>
                        <td style={{ padding: '0.32rem 0.35rem', ...serifStyle }}>{r.name}</td>
                        <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem' }}>{r.rcr_3000.toFixed(3)}</td>
                        <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem', fontWeight: 600 }}>{r.rcr_1000.toFixed(3)}</td>
                        <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem', color: r.delta_rcr <= -0.10 ? 'var(--accent)' : 'var(--ink-soft)' }}>
                          {r.delta_rcr.toFixed(3)}
                        </td>
                        <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem' }}>
                          {(r.full_rec_3000 * 100).toFixed(1)}% → {(r.full_rec_1000 * 100).toFixed(1)}%
                        </td>
                        <td style={{ textAlign: 'right', padding: '0.32rem 0.35rem', color: 'var(--muted)' }}>{r.mean_spec_chars_1000}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}

      {/* VIEW 4: v0.1.0 -> v1.0.0 Comparison & Explanation */}
      {tab === 'diff' && (
        <div>
          <p style={{ fontSize: '0.9rem', color: 'var(--ink-soft)', marginTop: 0, marginBottom: '0.9rem', lineHeight: 1.5 }}>
            <strong>AI Language Bench: Codebook Relay v1.0.0</strong> (100 items, 15 models across 9 labs) is a hardened benchmark split—not an in-place extension of the retired <strong>v0.1.0 pilot</strong> (60 items, 6 models). Direct RCR values are therefore not interchangeable across versions.
          </p>

          <div style={{ ...monoStyle, fontSize: '0.74rem', color: 'var(--ink-soft)', marginBottom: '0.4rem', textTransform: 'uppercase' }}>
            A. Overlapping Models &amp; Shared Baselines (v0.1.0 Pilot → v1.0.0 Frozen)
          </div>
          <div style={{ overflowX: 'auto', marginBottom: '1.15rem' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.8rem', ...monoStyle }}>
              <thead>
                <tr style={{ borderTop: '1px solid var(--ink)', borderBottom: '1px solid var(--ink)' }}>
                  <th style={{ textAlign: 'left', padding: '0.4rem 0.35rem' }}>Model / Baseline</th>
                  <th style={{ textAlign: 'right', padding: '0.4rem 0.35rem' }}>v0.1.0 RCR</th>
                  <th style={{ textAlign: 'right', padding: '0.4rem 0.35rem' }}>v1.0.0 RCR</th>
                  <th style={{ textAlign: 'right', padding: '0.4rem 0.35rem' }}>Δ RCR</th>
                  <th style={{ textAlign: 'right', padding: '0.4rem 0.35rem' }}>Full-Rec (v0.1 → v1.0)</th>
                  <th style={{ textAlign: 'right', padding: '0.4rem 0.35rem' }}>L/O (v0.1 → v1.0)</th>
                </tr>
              </thead>
              <tbody>
                {overlapRows.map((row) => (
                  <tr key={row.model_id} style={{ borderBottom: '1px solid var(--rule)' }}>
                    <td style={{ padding: '0.36rem 0.35rem', ...serifStyle, fontWeight: 500 }}>{row.name}</td>
                    <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>
                      {row.v01_rcr.toFixed(3)} <span style={{ color: 'var(--muted)', fontSize: '0.72rem' }}>(#{row.v01_rank})</span>
                    </td>
                    <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem', fontWeight: 600 }}>
                      {row.v1_rcr.toFixed(3)} <span style={{ color: 'var(--muted)', fontSize: '0.72rem' }}>(#{row.v1_rank})</span>
                    </td>
                    <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem', color: row.delta_rcr < -0.15 ? 'var(--accent)' : 'var(--ink-soft)' }}>
                      {row.delta_rcr >= 0 ? '+' : ''}{row.delta_rcr.toFixed(3)}
                    </td>
                    <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>
                      {(row.v01_full * 100).toFixed(1)}% → {(row.v1_full * 100).toFixed(1)}%
                    </td>
                    <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem', color: 'var(--ink-soft)' }}>
                      {row.v01_lo.toFixed(2)} → {row.v1_lo.toFixed(2)}
                    </td>
                  </tr>
                ))}
                <tr style={{ borderBottom: '1px solid var(--rule)', color: 'var(--ink-soft)' }}>
                  <td style={{ padding: '0.36rem 0.35rem', ...serifStyle, fontStyle: 'italic' }}>3-Line Shorthand Baseline</td>
                  <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>{SUMMARY_V01.baselines.shorthand_3line.rcr.toFixed(3)}</td>
                  <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>{SUMMARY_V1.baselines.shorthand_3line.rcr.toFixed(3)}</td>
                  <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>
                    {(SUMMARY_V1.baselines.shorthand_3line.rcr - SUMMARY_V01.baselines.shorthand_3line.rcr) >= 0 ? '+' : ''}
                    {(SUMMARY_V1.baselines.shorthand_3line.rcr - SUMMARY_V01.baselines.shorthand_3line.rcr).toFixed(3)}
                  </td>
                  <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>
                    {((SUMMARY_V01.baselines.shorthand_3line.full_rec ?? 0) * 100).toFixed(1)}% → {((SUMMARY_V1.baselines.shorthand_3line.full_rec ?? 0) * 100).toFixed(1)}%
                  </td>
                  <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>— → {(SUMMARY_V1.baselines.shorthand_3line.mean_raw_ratio ?? 0).toFixed(2)}</td>
                </tr>
                <tr style={{ borderBottom: '1px solid var(--ink)', color: 'var(--ink-soft)' }}>
                  <td style={{ padding: '0.36rem 0.35rem', ...serifStyle, fontStyle: 'italic' }}>Plain English Ceiling</td>
                  <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>{SUMMARY_V01.baselines.plain_english.rcr.toFixed(3)}</td>
                  <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>{SUMMARY_V1.baselines.plain_english.rcr.toFixed(3)}</td>
                  <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>
                    {(SUMMARY_V1.baselines.plain_english.rcr - SUMMARY_V01.baselines.plain_english.rcr).toFixed(3)}
                  </td>
                  <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>
                    {((SUMMARY_V01.baselines.plain_english.full_rec ?? 0) * 100).toFixed(1)}% → {((SUMMARY_V1.baselines.plain_english.full_rec ?? 0) * 100).toFixed(1)}%
                  </td>
                  <td style={{ textAlign: 'right', padding: '0.36rem 0.35rem' }}>1.00 → 1.00</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div style={{ ...monoStyle, fontSize: '0.74rem', color: 'var(--ink-soft)', marginBottom: '0.45rem', textTransform: 'uppercase' }}>
            B. Four Structural Reasons Scores Shifted Between v0.1.0 and v1.0.0
          </div>
          <ol style={{ margin: 0, paddingLeft: '1.25rem', fontSize: '0.88rem', lineHeight: 1.55, color: 'var(--ink)' }}>
            <li style={{ marginBottom: '0.45rem' }}>
              <strong>18 diverse &amp; passive templates replace 6 repetitive framing templates:</strong> v0.1.0 sentences shared formulaic English framing that aggressive compressors could strip for free (L/O down to 0.56). v1.0.0 mixes zero-boilerplate, journalistic, and passive-voice constructions—stripping English boilerplate alone scores only <code>1.079x</code> (L/O <code>0.93</code>).
            </li>
            <li style={{ marginBottom: '0.45rem' }}>
              <strong>Decoupled, balanced priors (<code>modality</code> 25/25/25/25 &amp; <code>relation</code> 20×5):</strong> In v0.1.0, 67% of sentences were <code>factual</code> (coupled to tense), letting rulebooks leave modality unmarked on two-thirds of items. Decoupling modality and tightening chance bounds (<code>SLOT_P_MAX_V1</code>) forces every rulebook to express orthogonal tense × modality × polarity combinations cleanly—hitting denser rulebooks like Claude Opus 5.5 hardest on 8B–9B decoders (before Opus surges back +0.195 on 24B–35B Panel 2).
            </li>
            <li style={{ marginBottom: '0.45rem' }}>
              <strong>20 hand-authored naturalistic non-template holdouts (N = 100 vs. 60):</strong> Alongside 50 core and 30 hidden-domain items (6/domain vs. 4/domain), v1.0.0 adds 20 idiomatic operational dispatches with fronted clauses and passive voice, where top models consistently score lower (e.g., Gemini 4 Neon <code>1.49</code> Core / <code>1.59</code> Hidden vs. <code>1.33</code> Naturalistic; Claude Opus 5.5 <code>1.20</code> / <code>1.32</code> vs. <code>1.04</code>).
            </li>
            <li style={{ marginBottom: '0.65rem' }}>
              <strong>All-5-run Spec Lift &amp; pre-frozen normalizer:</strong> v1.0.0 evaluates Spec Lift across all 5 runs (closing the Run-1-only escape-hatch artifact seen in v0.1.0 GPT-6.2 Sol, whose Spec Lift rose <code>+0.053 → +0.296</code>) and freezes the deterministic normalizer before any model runs (<code>0 / 1,441</code> shared failures ≥ 50%).
            </li>
          </ol>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem', marginTop: '0.75rem' }}>
            <button type="button" style={btnStyle(false)} onClick={() => handleVersionSwitch('v1.0.0')}>
              Inspect full v1.0.0 leaderboard (15 models) →
            </button>
            <button type="button" style={btnStyle(false)} onClick={() => handleVersionSwitch('v0.1.0')}>
              Inspect archived v0.1.0 pilot (6 models) →
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
