import { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Check, GitCompareArrows } from 'lucide-react';
import { api, MODEL_LABELS, type LeaderboardRow } from '../lib/api';
import {
  Card,
  DecodeText,
  Icon,
  MaskedScroller,
  MaskReveal,
  PillGroup,
  RiskHeatBadge,
  Skeleton,
  SwapIcon,
} from '../components/ui';
import { EmptyState } from '../components/ui/EmptyState';
import { useReducedMotion } from '../hooks/useReducedMotion';

type ArenaMetric = 'pr_auc' | 'illicit_f1' | 'mcc' | 'ece' | 'post43';

function getMetricValue(row: LeaderboardRow, metric: ArenaMetric): number {
  if (metric === 'pr_auc') return row.pr_auc_point;
  if (metric === 'illicit_f1') return row.illicit_f1_point;
  if (metric === 'mcc') return row.mcc_point;
  if (metric === 'ece') return row.ece;
  return row.post_shutdown_pr_auc_mean;
}

export function ModelArenaPage() {
  const reduced = useReducedMotion();
  const [metric, setMetric] = useState<ArenaMetric>('pr_auc');
  const [comparePair, setComparePair] = useState<[string, string]>(['catboost', 'scratch_gcn']);

  const modelsQ = useQuery({
    queryKey: ['models'],
    queryFn: api.models,
  });

  const curveAQ = useQuery({
    queryKey: ['model-curves', comparePair[0]],
    queryFn: () => api.modelCurves(comparePair[0]),
  });

  const curveBQ = useQuery({
    queryKey: ['model-curves', comparePair[1]],
    queryFn: () => api.modelCurves(comparePair[1]),
  });

  const sortedRows = useMemo(() => {
    if (!modelsQ.data) return [];
    const list = [...modelsQ.data.leaderboard];
    list.sort((a, b) => {
      const va = getMetricValue(a, metric);
      const vb = getMetricValue(b, metric);
      return metric === 'ece' ? va - vb : vb - va;
    });
    return list;
  }, [modelsQ.data, metric]);

  const toggleCompare = (modelName: string) => {
    setComparePair(([a, b]) => {
      if (modelName === a || modelName === b) return [a, b];
      return [b, modelName];
    });
  };

  if (modelsQ.isLoading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-14 w-2/3 rounded-2xl" />
        <Skeleton className="h-80 w-full rounded-2xl" />
      </div>
    );
  }

  if (modelsQ.isError || !modelsQ.data) {
    return (
      <EmptyState
        title="Model leaderboard unavailable"
        description="Unable to load Phase 6 benchmark results from `/models`."
        actionLabel="Retry"
        onAction={() => modelsQ.refetch()}
      />
    );
  }

  const rowA = modelsQ.data.leaderboard.find((r) => r.model === comparePair[0]);
  const rowB = modelsQ.data.leaderboard.find((r) => r.model === comparePair[1]);

  // Merge per-step series for side-by-side comparison chart
  const perStepMerged =
    curveAQ.data && curveBQ.data
      ? curveAQ.data.per_step.map((pt, i) => ({
          time_step: pt.time_step,
          modelA: Number(pt.pr_auc.toFixed(4)),
          modelB: Number((curveBQ.data?.per_step[i]?.pr_auc ?? 0).toFixed(4)),
        }))
      : [];

  // Merge calibration reliability bins
  const calMerged =
    curveAQ.data && curveBQ.data
      ? curveAQ.data.reliability_bins
          .map((b, i) => ({
            bin: Number(((b.bin_lower + b.bin_upper) / 2).toFixed(2)),
            perfect: Number(((b.bin_lower + b.bin_upper) / 2).toFixed(2)),
            modelA: b.count > 0 ? Number(b.empirical_positive_rate.toFixed(4)) : null,
            modelB:
              (curveBQ.data?.reliability_bins[i]?.count ?? 0) > 0
                ? Number((curveBQ.data?.reliability_bins[i]?.empirical_positive_rate ?? 0).toFixed(4))
                : null,
          }))
      : [];

  // Merge PR curves onto recall grid for crisp dual-line plot
  const prMerged =
    curveAQ.data && curveBQ.data
      ? [
          ...curveAQ.data.pr_curve.map((p) => ({
            recall: p.recall,
            precA: p.precision,
            precB: null as number | null,
          })),
          ...curveBQ.data.pr_curve.map((p) => ({
            recall: p.recall,
            precA: null as number | null,
            precB: p.precision,
          })),
        ].sort((x, y) => x.recall - y.recall)
      : [];

  const statMatch = modelsQ.data.paired_bootstrap_tests_top3.find(
    (t) =>
      t.metric === 'pr_auc' &&
      ((t.model_a === comparePair[0] && t.model_b === comparePair[1]) ||
        (t.model_a === comparePair[1] && t.model_b === comparePair[0])),
  );

  return (
    <div className="space-y-6">
      <MaskReveal>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1.5">
            <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
              <DecodeText text="Model" />{' '}
              <span className="font-serif-italic text-4xl font-normal text-[var(--heat-hot)] sm:text-5xl">
                Arena
              </span>
            </h1>
            <p className="text-sm text-[var(--ink-secondary)]">
              11 tuned models ({modelsQ.data.n_trials_per_model} equal Optuna trials each, 5 seeds
              on steps 1–34 → test 35–49). Select any two models below to compare curves head-to-head.
            </p>
          </div>

          <PillGroup
            layoutId="arena-metric-pills"
            ariaLabel="Sort leaderboard metric"
            value={metric}
            onChange={setMetric}
            options={[
              { value: 'pr_auc', label: 'PR-AUC' },
              { value: 'illicit_f1', label: 'Illicit F1' },
              { value: 'mcc', label: 'MCC' },
              { value: 'ece', label: 'Calibration ECE' },
              { value: 'post43', label: 'Post-43 PR-AUC' },
            ]}
          />
        </div>
      </MaskReveal>

      {/* Expanding Side-by-Side 2-Model Comparison Card */}
      {rowA && rowB && (
        <motion.div
          layout={!reduced}
          transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
        >
          <Card elevated className="space-y-5 p-5 sm:p-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <Icon icon={GitCompareArrows} size={20} className="text-[var(--heat-hot)]" />
                <h2 className="text-base font-semibold">
                  Head-to-Head:{' '}
                  <span className="text-[var(--heat-hot)]">
                    {MODEL_LABELS[rowA.model] ?? rowA.model}
                  </span>{' '}
                  vs{' '}
                  <span className="text-[var(--heat-cool)]">
                    {MODEL_LABELS[rowB.model] ?? rowB.model}
                  </span>
                </h2>
              </div>
              {statMatch && (
                <span className="tabular-nums rounded-full border border-[var(--border-strong)] bg-[var(--bg-surface-2)] px-3 py-1 text-xs font-medium text-[var(--ink-secondary)]">
                  Paired bootstrap ΔPR-AUC ={' '}
                  <strong className="text-[var(--ink-primary)]">
                    {statMatch.diff_a_minus_b >= 0 ? '+' : ''}
                    {statMatch.diff_a_minus_b.toFixed(4)}
                  </strong>{' '}
                  (p = {statMatch.p_value < 0.001 ? '<0.001' : statMatch.p_value.toFixed(3)})
                </span>
              )}
            </div>

            {/* Side-by-side metric comparison strip */}
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 tabular-nums">
              {[
                { label: 'PR-AUC', a: rowA.pr_auc_point, b: rowB.pr_auc_point, lowerBetter: false },
                {
                  label: 'Illicit F1',
                  a: rowA.illicit_f1_point,
                  b: rowB.illicit_f1_point,
                  lowerBetter: false,
                },
                { label: 'ECE (Calib.)', a: rowA.ece, b: rowB.ece, lowerBetter: true },
                {
                  label: 'Post-43 PR-AUC',
                  a: rowA.post_shutdown_pr_auc_mean,
                  b: rowB.post_shutdown_pr_auc_mean,
                  lowerBetter: false,
                },
              ].map((item) => {
                const delta = item.a - item.b;
                const aWins = item.lowerBetter ? delta < 0 : delta > 0;
                return (
                  <div
                    key={item.label}
                    className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/60 p-3"
                  >
                    <div className="text-[11px] text-[var(--ink-muted)]">{item.label}</div>
                    <div className="mt-1 flex items-baseline justify-between text-xs">
                      <span className="font-semibold text-[var(--heat-hot)]">
                        {item.a.toFixed(4)}
                      </span>
                      <span className="text-[10px] text-[var(--ink-muted)]">vs</span>
                      <span className="font-semibold text-[var(--heat-cool)]">
                        {item.b.toFixed(4)}
                      </span>
                    </div>
                    <div className="mt-1 text-[10px] text-[var(--ink-secondary)]">
                      Δ {delta >= 0 ? '+' : ''}
                      {delta.toFixed(4)} ({aWins ? MODEL_LABELS[rowA.model] : MODEL_LABELS[rowB.model]})
                    </div>
                  </div>
                );
              })}
            </div>

            {/* 3-Panel Interactive Recharts Comparisons */}
            <div className="grid gap-5 lg:grid-cols-3">
              {/* Per-step PR-AUC */}
              <div className="space-y-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/60 p-3.5">
                <div className="text-xs font-semibold text-[var(--ink-primary)]">
                  Per-Step PR-AUC (Steps 35–49)
                </div>
                <div className="h-52 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={perStepMerged} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                      <XAxis dataKey="time_step" tick={{ fontSize: 11, fill: 'var(--ink-muted)' }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: 'var(--ink-muted)' }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: 'var(--bg-elevated)',
                          borderColor: 'var(--border-strong)',
                          borderRadius: '12px',
                          fontSize: '12px',
                        }}
                      />
                      <ReferenceArea x1={43} x2={49} fill="var(--heat-hot)" fillOpacity={0.08} />
                      <Legend wrapperStyle={{ fontSize: '11px' }} />
                      <Line
                        type="monotone"
                        dataKey="modelA"
                        name={MODEL_LABELS[rowA.model] ?? rowA.model}
                        stroke="var(--heat-hot)"
                        strokeWidth={2.2}
                        dot={{ r: 2.5 }}
                      />
                      <Line
                        type="monotone"
                        dataKey="modelB"
                        name={MODEL_LABELS[rowB.model] ?? rowB.model}
                        stroke="var(--heat-cool)"
                        strokeWidth={2.2}
                        dot={{ r: 2.5 }}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Precision-Recall Curves */}
              <div className="space-y-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/60 p-3.5">
                <div className="text-xs font-semibold text-[var(--ink-primary)]">
                  Precision–Recall Curve
                </div>
                <div className="h-52 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={prMerged} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                      <XAxis
                        dataKey="recall"
                        type="number"
                        domain={[0, 1]}
                        tick={{ fontSize: 11, fill: 'var(--ink-muted)' }}
                      />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: 'var(--ink-muted)' }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: 'var(--bg-elevated)',
                          borderColor: 'var(--border-strong)',
                          borderRadius: '12px',
                          fontSize: '12px',
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: '11px' }} />
                      <Line
                        type="monotone"
                        dataKey="precA"
                        name={MODEL_LABELS[rowA.model] ?? rowA.model}
                        stroke="var(--heat-hot)"
                        strokeWidth={2.2}
                        dot={false}
                        connectNulls
                      />
                      <Line
                        type="monotone"
                        dataKey="precB"
                        name={MODEL_LABELS[rowB.model] ?? rowB.model}
                        stroke="var(--heat-cool)"
                        strokeWidth={2.2}
                        dot={false}
                        connectNulls
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Calibration Reliability Diagram */}
              <div className="space-y-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/60 p-3.5">
                <div className="text-xs font-semibold text-[var(--ink-primary)]">
                  Calibration Reliability Diagram
                </div>
                <div className="h-52 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={calMerged} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                      <XAxis dataKey="bin" tick={{ fontSize: 11, fill: 'var(--ink-muted)' }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: 'var(--ink-muted)' }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: 'var(--bg-elevated)',
                          borderColor: 'var(--border-strong)',
                          borderRadius: '12px',
                          fontSize: '12px',
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: '11px' }} />
                      <Line
                        type="linear"
                        dataKey="perfect"
                        name="Ideal"
                        stroke="var(--ink-muted)"
                        strokeDasharray="4 4"
                        strokeWidth={1.2}
                        dot={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="modelA"
                        name={MODEL_LABELS[rowA.model] ?? rowA.model}
                        stroke="var(--heat-hot)"
                        strokeWidth={2}
                        dot={{ r: 3 }}
                        connectNulls
                      />
                      <Line
                        type="monotone"
                        dataKey="modelB"
                        name={MODEL_LABELS[rowB.model] ?? rowB.model}
                        stroke="var(--heat-cool)"
                        strokeWidth={2}
                        dot={{ r: 3 }}
                        connectNulls
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </Card>
        </motion.div>
      )}

      {/* Full Leaderboard Table with Masked Scroller */}
      <Card className="p-5">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold">All 11 Tuned Models — Click Any Row to Compare</h2>
          <span className="text-xs text-[var(--ink-muted)]">
            Showing 95% bootstrap CIs (1,500 resamples)
          </span>
        </div>

        <MaskedScroller maxHeightClass="max-h-[460px]" ariaLabel="Model leaderboard table">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[760px] text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[var(--ink-muted)]">
                  <th className="py-2.5 pr-3 font-medium">Compare</th>
                  <th className="py-2.5 pr-3 font-medium">Model</th>
                  <th className="py-2.5 pr-3 font-medium">Family</th>
                  <th className="py-2.5 pr-3 font-medium">Test PR-AUC (95% CI)</th>
                  <th className="py-2.5 pr-3 font-medium">Illicit F1 (95% CI)</th>
                  <th className="py-2.5 pr-3 font-medium">MCC</th>
                  <th className="py-2.5 pr-3 font-medium">ECE</th>
                  <th className="py-2.5 pr-3 font-medium">Post-43</th>
                  <th className="py-2.5 font-medium">Infer ms/10k</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {sortedRows.map((row) => {
                  const isA = row.model === comparePair[0];
                  const isB = row.model === comparePair[1];
                  const selected = isA || isB;
                  return (
                    <tr
                      key={row.model}
                      onClick={() => toggleCompare(row.model)}
                      className={`cursor-pointer transition-colors ${
                        selected
                          ? 'bg-[var(--bg-surface-2)]/90'
                          : 'hover:bg-[var(--bg-surface-2)]/45'
                      }`}
                    >
                      <td className="py-3 pr-3">
                        <span
                          className="inline-flex h-7 w-7 items-center justify-center rounded-lg border text-[11px] font-bold"
                          style={{
                            borderColor: isA
                              ? 'var(--heat-hot)'
                              : isB
                                ? 'var(--heat-cool)'
                                : 'var(--border-strong)',
                            color: isA
                              ? 'var(--heat-hot)'
                              : isB
                                ? 'var(--heat-cool)'
                                : 'var(--ink-muted)',
                            backgroundColor: isA
                              ? 'var(--heat-hot-bg)'
                              : isB
                                ? 'var(--heat-cool-bg)'
                                : 'transparent',
                          }}
                        >
                          <SwapIcon
                            icon={selected ? Check : GitCompareArrows}
                            iconKey={selected ? `sel-${row.model}` : `unsel-${row.model}`}
                            size={16}
                          />
                        </span>
                      </td>
                      <td className="py-3 pr-3 font-semibold text-[var(--ink-primary)]">
                        {MODEL_LABELS[row.model] ?? row.model}
                      </td>
                      <td className="py-3 pr-3 text-[var(--ink-secondary)]">{row.family}</td>
                      <td className="py-3 pr-3">
                        <span className="font-semibold text-[var(--ink-primary)]">
                          {row.pr_auc_point.toFixed(4)}
                        </span>{' '}
                        <span className="text-[var(--ink-muted)]">
                          [{row.pr_auc_ci_low.toFixed(3)}, {row.pr_auc_ci_high.toFixed(3)}]
                        </span>
                      </td>
                      <td className="py-3 pr-3">
                        <RiskHeatBadge score={row.illicit_f1_point} />
                      </td>
                      <td className="py-3 pr-3">{row.mcc_point.toFixed(4)}</td>
                      <td className="py-3 pr-3">{row.ece.toFixed(4)}</td>
                      <td className="py-3 pr-3">{row.post_shutdown_pr_auc_mean.toFixed(4)}</td>
                      <td className="py-3">{row.infer_ms_per_10k.toFixed(1)} ms</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </MaskedScroller>
      </Card>
    </div>
  );
}
