import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Bar,
  BarChart,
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
import { Pause, Play, RotateCcw } from 'lucide-react';
import { api } from '../lib/api';
import { useAppStore } from '../store/useAppStore';
import {
  Button,
  Card,
  DecodeText,
  Icon,
  MaskReveal,
  Skeleton,
  SwapIcon,
} from '../components/ui';
import { EmptyState } from '../components/ui/EmptyState';

const STRATEGY_LABELS: Record<string, string> = {
  static_1_34: 'Static (1–34)',
  expanding_periodic: 'Expanding Periodic (every 3)',
  expanding_every_step: 'Expanding Every Step',
  sliding_window: 'Sliding Window (k=24)',
  recency_weighted: 'Recency Weighted',
  drift_triggered_psi: 'PSI Drift-Triggered',
};

export function DriftLabPage() {
  const pushToast = useAppStore((s) => s.pushToast);
  const driftQ = useQuery({
    queryKey: ['drift'],
    queryFn: api.drift,
  });

  // Button-to-progress timeline replay state (steps 35 -> 49)
  const [replayStep, setReplayStep] = useState<number>(49);
  const [replaying, setReplaying] = useState<boolean>(false);
  const [replayPulse, setReplayPulse] = useState<number>(0);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
    };
  }, []);

  const stopReplay = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    setReplaying(false);
  };

  const toggleReplay = () => {
    if (replaying) {
      stopReplay();
      return;
    }
    setReplayStep(35);
    setReplaying(true);
    let curr = 35;
    timerRef.current = window.setInterval(() => {
      curr += 1;
      if (curr >= 49) {
        setReplayStep(49);
        stopReplay();
        setReplayPulse((k) => k + 1);
        pushToast('Drift timeline replay complete (steps 35–49)', 'cool');
      } else {
        setReplayStep(curr);
      }
    }, 320);
  };

  if (driftQ.isLoading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-14 w-2/3 rounded-2xl" />
        <Skeleton className="h-72 w-full rounded-2xl" />
      </div>
    );
  }

  if (driftQ.isError || !driftQ.data) {
    return (
      <EmptyState
        title="Drift study data unavailable"
        description="Unable to fetch `/drift` diagnostics from the FastAPI service."
        actionLabel="Retry"
        onAction={() => driftQ.refetch()}
      />
    );
  }

  const data = driftQ.data;
  const replayProgress = replaying ? (replayStep - 35) / 14 : null;

  // Build progressive chart arrays filtered to <= replayStep
  const adaptChart = data.per_step_diagnostics
    .filter((d) => d.time_step <= replayStep)
    .map((d, idx) => ({
      time_step: d.time_step,
      static: Number((data.adaptation_per_step.static_1_34[idx]?.pr_auc ?? 0).toFixed(4)),
      periodic: Number((data.adaptation_per_step.expanding_periodic[idx]?.pr_auc ?? 0).toFixed(4)),
      sliding: Number((data.adaptation_per_step.sliding_window[idx]?.pr_auc ?? 0).toFixed(4)),
      recency: Number((data.adaptation_per_step.recency_weighted[idx]?.pr_auc ?? 0).toFixed(4)),
    }));

  const psiChart = data.per_step_diagnostics
    .filter((d) => d.time_step <= replayStep)
    .map((d) => ({
      time_step: d.time_step,
      local_psi: Number(d.local_mean_psi.toFixed(3)),
      agg_psi: Number(d.agg_mean_psi.toFixed(3)),
      emb_ks: Number(d.embedding_mean_ks.toFixed(3)),
      illicit_pct: Number((d.illicit_rate_labelled * 100).toFixed(2)),
    }));

  const currentDiag =
    data.per_step_diagnostics.find((d) => d.time_step === replayStep) ??
    data.per_step_diagnostics[data.per_step_diagnostics.length - 1];

  return (
    <div className="space-y-6">
      <MaskReveal>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1.5">
            <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
              <DecodeText text="Concept Drift" />{' '}
              <span className="font-serif-italic text-4xl font-normal text-[var(--heat-hot)] sm:text-5xl">
                Lab
              </span>
            </h1>
            <p className="max-w-2xl text-sm text-[var(--ink-secondary)]">
              Diagnosing the step-43 dark-market shutdown shock and benchmarking causal adaptation
              strategies (strict <code>label_delay = {data.label_delay_steps}</code> step).
            </p>
          </div>

          {/* Mandatory Button-to-Progress + Pulse-to-Confirm Replay */}
          <div className="flex items-center gap-2">
            <Button
              variant="primary"
              progress={replayProgress}
              pulseKey={replayPulse}
              onClick={toggleReplay}
              data-testid="replay-drift-btn"
            >
              <SwapIcon
                icon={replaying ? Pause : Play}
                iconKey={replaying ? 'pause' : 'play'}
                size={16}
              />
              <span className="tabular-nums">
                {replaying ? `Replaying step ${replayStep}/49` : 'Replay drift timeline'}
              </span>
            </Button>
            {replayStep < 49 && !replaying && (
              <Button variant="secondary" onClick={() => setReplayStep(49)}>
                <Icon icon={RotateCcw} size={16} />
                <span>Full</span>
              </Button>
            )}
          </div>
        </div>
      </MaskReveal>

      {/* Live Replay Step Telemetry Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 tabular-nums">
        <Card className="p-4">
          <div className="text-[11px] text-[var(--ink-muted)]">Active Timeline Step</div>
          <div className="mt-1 text-xl font-semibold">
            Step {currentDiag.time_step}
            {currentDiag.time_step >= 43 && (
              <span className="ml-2 rounded-full bg-[var(--heat-hot-bg)] px-2 py-0.5 text-[10px] font-semibold text-[var(--heat-hot)]">
                Shutdown
              </span>
            )}
          </div>
        </Card>
        <Card className="p-4">
          <div className="text-[11px] text-[var(--ink-muted)]">Labelled Illicit Prior</div>
          <div className="mt-1 text-xl font-semibold text-[var(--heat-hot)]">
            {(currentDiag.illicit_rate_labelled * 100).toFixed(2)}%
          </div>
        </Card>
        <Card className="p-4">
          <div className="text-[11px] text-[var(--ink-muted)]">Local vs Agg PSI</div>
          <div className="mt-1 text-xl font-semibold">
            <span className="text-[var(--heat-cool)]">{currentDiag.local_mean_psi.toFixed(3)}</span>
            <span className="mx-1 text-xs text-[var(--ink-muted)]">/</span>
            <span className="text-[var(--heat-warm)]">{currentDiag.agg_mean_psi.toFixed(3)}</span>
          </div>
        </Card>
        <Card className="p-4">
          <div className="text-[11px] text-[var(--ink-muted)]">ScratchGCN Embedding KS</div>
          <div className="mt-1 text-xl font-semibold">{currentDiag.embedding_mean_ks.toFixed(3)}</div>
        </Card>
      </div>

      {/* Main 2-Chart Row */}
      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="space-y-3 p-5">
          <div>
            <h2 className="text-sm font-semibold">
              Static vs Causal Adaptation (Per-Step PR-AUC)
            </h2>
            <p className="text-xs text-[var(--ink-muted)]">
              Shaded zone marks the step 43–49 dark-market shutdown collapse &amp; online recovery
            </p>
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={adaptChart} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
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
                <ReferenceArea x1={43} x2={49} fill="var(--heat-hot)" fillOpacity={0.1} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Line
                  type="monotone"
                  dataKey="static"
                  name="Static (1–34)"
                  stroke="var(--ink-muted)"
                  strokeDasharray="4 4"
                  strokeWidth={2}
                  dot={{ r: 2.5 }}
                />
                <Line
                  type="monotone"
                  dataKey="periodic"
                  name="Periodic (4 retrains)"
                  stroke="var(--heat-cool)"
                  strokeWidth={2}
                  dot={{ r: 2.5 }}
                />
                <Line
                  type="monotone"
                  dataKey="sliding"
                  name="Sliding (k=24)"
                  stroke="var(--heat-warm)"
                  strokeWidth={2.2}
                  dot={{ r: 3 }}
                />
                <Line
                  type="monotone"
                  dataKey="recency"
                  name="Recency Weighted"
                  stroke="var(--heat-hot)"
                  strokeWidth={2.3}
                  dot={{ r: 3 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="space-y-3 p-5">
          <div>
            <h2 className="text-sm font-semibold">
              Covariate Shift: Aggregated (~1.2) vs Local (~0.15) PSI
            </h2>
            <p className="text-xs text-[var(--ink-muted)]">
              Aggregated neighbour features drift ~10× harder than local features across 35–49
            </p>
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={psiChart} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="time_step" tick={{ fontSize: 11, fill: 'var(--ink-muted)' }} />
                <YAxis tick={{ fontSize: 11, fill: 'var(--ink-muted)' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'var(--bg-elevated)',
                    borderColor: 'var(--border-strong)',
                    borderRadius: '12px',
                    fontSize: '12px',
                  }}
                />
                <ReferenceArea x1={43} x2={49} fill="var(--heat-hot)" fillOpacity={0.1} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Line
                  type="monotone"
                  dataKey="agg_psi"
                  name="Aggregated PSI (72)"
                  stroke="var(--heat-hot)"
                  strokeWidth={2.2}
                  dot={{ r: 3 }}
                />
                <Line
                  type="monotone"
                  dataKey="local_psi"
                  name="Local PSI (93)"
                  stroke="var(--heat-cool)"
                  strokeWidth={2}
                  dot={{ r: 2.5 }}
                />
                <Line
                  type="monotone"
                  dataKey="emb_ks"
                  name="ScratchGCN Emb KS"
                  stroke="var(--heat-warm)"
                  strokeWidth={2}
                  dot={{ r: 2.5 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Cost vs Recovery Summary Table + Top Drifted Features */}
      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="space-y-3 p-5 lg:col-span-7">
          <h2 className="text-sm font-semibold">Compute Cost vs Post-Shutdown Recovery</h2>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[540px] text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[var(--ink-muted)]">
                  <th className="py-2 pr-3 font-medium">Strategy</th>
                  <th className="py-2 pr-3 font-medium">Retrains</th>
                  <th className="py-2 pr-3 font-medium">Compute</th>
                  <th className="py-2 pr-3 font-medium">Overall PR-AUC</th>
                  <th className="py-2 pr-3 font-medium">Post-43 PR-AUC</th>
                  <th className="py-2 font-medium">Post-43 F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {data.adaptation_summary.map((row) => (
                  <tr key={row.strategy}>
                    <td className="py-2.5 pr-3 font-semibold text-[var(--ink-primary)]">
                      {STRATEGY_LABELS[row.strategy] ?? row.strategy}
                    </td>
                    <td className="py-2.5 pr-3">{row.n_retrains}</td>
                    <td className="py-2.5 pr-3">{row.total_train_seconds.toFixed(0)}s</td>
                    <td className="py-2.5 pr-3 font-semibold">{row.overall_pr_auc.toFixed(4)}</td>
                    <td className="py-2.5 pr-3 font-semibold text-[var(--heat-hot)]">
                      {row.post_shutdown_pr_auc_mean.toFixed(4)}
                    </td>
                    <td className="py-2.5">{row.post_shutdown_f1_mean.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card className="space-y-3 p-5 lg:col-span-5">
          <h2 className="text-sm font-semibold">Top Drifted Features Post-43 (Mean PSI)</h2>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={data.top_drifted_features_post43.slice(0, 8)}
                layout="vertical"
                margin={{ top: 4, right: 16, left: 10, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis type="number" tick={{ fontSize: 11, fill: 'var(--ink-muted)' }} />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={72}
                  tick={{ fontSize: 11, fill: 'var(--ink-secondary)' }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'var(--bg-elevated)',
                    borderColor: 'var(--border-strong)',
                    borderRadius: '12px',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="post43_mean_psi" name="Post-43 Mean PSI" fill="var(--heat-hot)" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
    </div>
  );
}
