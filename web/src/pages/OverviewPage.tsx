import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  ArrowRight,
  BarChart3,
  Compass,
  Play,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { api, MODEL_LABELS, type PredictResponse } from '../lib/api';
import { useAppStore } from '../store/useAppStore';
import {
  Button,
  Card,
  DecodeText,
  Icon,
  Input,
  MaskReveal,
  RiskHeatBadge,
  Skeleton,
} from '../components/ui';
import { EmptyState } from '../components/ui/EmptyState';

export function OverviewPage() {
  const setActiveTab = useAppStore((s) => s.setActiveTab);
  const setSelectedStep = useAppStore((s) => s.setSelectedStep);
  const setSelectedTxId = useAppStore((s) => s.setSelectedTxId);
  const pushToast = useAppStore((s) => s.pushToast);

  const { data, isLoading, isError, refetch } = useQuery({
    queryKey: ['overview'],
    queryFn: api.overview,
  });

  // Button-to-progress live inference widget
  const [liveTxInput, setLiveTxInput] = useState('72004593');
  const [inferProgress, setInferProgress] = useState<number | null>(null);
  const [inferPulse, setInferPulse] = useState(0);
  const [liveResult, setLiveResult] = useState<PredictResponse | null>(null);

  const runLiveInference = async () => {
    const txId = Number(liveTxInput.trim());
    if (!Number.isFinite(txId) || txId <= 0) {
      pushToast('Enter a valid numeric Bitcoin txId', 'warm');
      return;
    }
    setInferProgress(0.2);
    const t1 = window.setTimeout(() => setInferProgress(0.65), 90);
    try {
      const res = await api.predict(txId);
      window.clearTimeout(t1);
      setInferProgress(1);
      setLiveResult(res);
      setInferPulse((k) => k + 1);
      pushToast(
        res.live_inference_available
          ? `Live CatBoost scored tx ${txId} in ${res.latency_ms?.toFixed(2)} ms`
          : `Demo-pack score loaded for tx ${txId}`,
        res.flagged ? 'hot' : 'cool',
      );
    } catch (err) {
      window.clearTimeout(t1);
      pushToast(err instanceof Error ? err.message : 'Inference failed', 'warm');
    } finally {
      window.setTimeout(() => setInferProgress(null), 420);
    }
  };

  if (isLoading) {
    return (
      <div className="space-y-6">
        <Skeleton className="h-24 w-3/4 rounded-2xl" />
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          <Skeleton className="h-28 rounded-2xl" />
          <Skeleton className="h-28 rounded-2xl" />
          <Skeleton className="h-28 rounded-2xl" />
          <Skeleton className="h-28 rounded-2xl" />
        </div>
        <Skeleton className="h-64 rounded-2xl" />
      </div>
    );
  }

  if (isError || !data) {
    return (
      <EmptyState
        title="Backend API unreachable"
        description="Start the FastAPI service with `scripts/dev.ps1` (port 8000) to stream real Elliptic benchmarks and precomputed artefacts."
        actionLabel="Retry connection"
        onAction={() => refetch()}
      />
    );
  }

  const best = data.headline_models.overall_best;
  const bestGnn = data.headline_models.best_pure_gnn;
  const bestHybrid = data.headline_models.best_hybrid;

  const stats = [
    {
      label: 'Bitcoin Transactions',
      value: data.dataset.n_nodes.toLocaleString(),
      sub: `${data.dataset.n_edges.toLocaleString()} directed payment edges`,
    },
    {
      label: 'Illicit Prevalence',
      value: `${(data.dataset.illicit_rate_all * 100).toFixed(2)}%`,
      sub: `${data.dataset.n_illicit.toLocaleString()} illicit · ${(data.dataset.illicit_rate_labelled * 100).toFixed(1)}% of labelled`,
    },
    {
      label: `Best Test PR-AUC (${MODEL_LABELS[best.model] ?? best.model})`,
      value: best.pr_auc_point.toFixed(4),
      sub: `Illicit F1 ${best.illicit_f1_point.toFixed(4)} · ECE ${best.ece.toFixed(4)}`,
    },
    {
      label: 'Drift Adaptation Recovery',
      value: `${data.drift_highlight.adaptive_pr_auc.toFixed(4)}`,
      sub: `Post-shutdown PR-AUC ${data.drift_highlight.static_post43_pr_auc.toFixed(3)} → ${data.drift_highlight.adaptive_post43_pr_auc.toFixed(3)}`,
    },
  ];

  return (
    <div className="space-y-8">
      {/* Hero Section with Single Italic Headline Word + Text Decode + Hick's Law (Max 3 Primary Actions) */}
      <section
        className="relative overflow-hidden rounded-3xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6 shadow-[var(--shadow-md)] sm:p-9"
        style={{ backgroundImage: 'var(--gradient-hero-glow)' }}
      >
        <div className="max-w-3xl space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)]/80 px-3 py-1 text-xs font-medium text-[var(--ink-secondary)]">
              <Icon icon={Sparkles} size={16} className="text-[var(--heat-hot)]" />
              Real Elliptic Bitcoin Graph · Steps 35–49 Held-Out Test
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)]/80 px-3 py-1 text-xs font-medium text-[var(--heat-cool)]">
              Mode: {data.api_mode === 'full_live' ? 'Live Inference Ready' : 'Demo Pack Mode'}
            </span>
          </div>

          <h1 className="text-3xl leading-[1.12] font-semibold tracking-tight text-[var(--ink-primary)] sm:text-5xl">
            <DecodeText text="Which transactions deserve your" durationMs={780} />{' '}
            <span className="font-serif-italic text-4xl font-normal text-[var(--heat-hot)] sm:text-6xl">
              scrutiny
            </span>{' '}
            <DecodeText text="today?" durationMs={860} />
          </h1>

          <p className="max-w-2xl text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
            ChainWatch benchmarks classical tree ensembles against from-scratch PyTorch GNNs
            (GCN, GAT, GraphSAGE), hybrids, and temporal models on 203,769 Bitcoin transactions —
            mapping predicted illicit risk as continuous OKLCH heat across pre- and post-shutdown
            regimes.
          </p>

          {/* Hick's Law: Exactly 3 Primary Actions */}
          <div className="flex flex-wrap items-center gap-3 pt-2">
            <Button variant="primary" size="lg" onClick={() => setActiveTab('explorer')}>
              <Icon icon={Compass} size={20} />
              <span>Explore Time Steps</span>
              <Icon icon={ArrowRight} size={16} />
            </Button>
            <Button variant="secondary" size="lg" onClick={() => setActiveTab('arena')}>
              <Icon icon={BarChart3} size={20} />
              <span>Compare 11 Models</span>
            </Button>
            <Button variant="secondary" size="lg" onClick={() => setActiveTab('drift')}>
              <Icon icon={Activity} size={20} />
              <span>Inspect Drift Lab</span>
            </Button>
          </div>
        </div>
      </section>

      {/* Key Metrics Strip (Decoded Tabular Numbers + Reveal with Masks) */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {stats.map((st, idx) => (
          <MaskReveal key={st.label} delay={idx * 0.05}>
            <Card className="h-full space-y-2 p-5">
              <div className="text-xs font-medium text-[var(--ink-muted)]">{st.label}</div>
              <div className="tabular-nums text-2xl font-semibold tracking-tight text-[var(--ink-primary)] sm:text-3xl">
                <DecodeText text={st.value} durationMs={740 + idx * 50} />
              </div>
              <div className="tabular-nums text-xs text-[var(--ink-secondary)]">{st.sub}</div>
            </Card>
          </MaskReveal>
        ))}
      </div>

      {/* Leaderboard Preview + Live Inference Card */}
      <div className="grid gap-6 lg:grid-cols-3">
        <MaskReveal delay={0.12} className="lg:col-span-2">
          <Card className="h-full space-y-4 p-6">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-semibold">Held-Out Test Leaderboard Preview</h2>
                <p className="text-xs text-[var(--ink-secondary)]">
                  5-seed mean predictions on steps 35–49 · Optuna 30-trial equal budget
                </p>
              </div>
              <Button variant="ghost" onClick={() => setActiveTab('arena')}>
                Full Arena
                <Icon icon={ArrowRight} size={16} />
              </Button>
            </div>

            <div className="space-y-2.5">
              {data.leaderboard_preview.map((row, idx) => (
                <div
                  key={row.model}
                  className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/65 px-4 py-3"
                >
                  <div className="flex items-center gap-3">
                    <span className="tabular-nums flex h-6 w-6 items-center justify-center rounded-lg bg-[var(--bg-surface)] text-xs font-semibold text-[var(--ink-secondary)]">
                      {idx + 1}
                    </span>
                    <div>
                      <div className="text-sm font-semibold text-[var(--ink-primary)]">
                        {MODEL_LABELS[row.model] ?? row.model}
                      </div>
                      <div className="text-[11px] text-[var(--ink-muted)]">
                        {row.family} · ECE {row.ece.toFixed(4)} · {row.infer_ms_per_10k.toFixed(1)}{' '}
                        ms/10k
                      </div>
                    </div>
                  </div>

                  <div className="flex items-center gap-4 tabular-nums text-xs">
                    <div className="text-right">
                      <div className="font-semibold text-[var(--ink-primary)]">
                        PR-AUC {row.pr_auc_point.toFixed(4)}
                      </div>
                      <div className="text-[11px] text-[var(--ink-muted)]">
                        95% CI [{row.pr_auc_ci_low.toFixed(3)}, {row.pr_auc_ci_high.toFixed(3)}]
                      </div>
                    </div>
                    <RiskHeatBadge score={row.illicit_f1_point} />
                  </div>
                </div>
              ))}
            </div>

            {/* Honest Graph vs Classical Synthesis Banner */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3 text-xs text-[var(--ink-secondary)]">
              <span>
                <strong className="text-[var(--ink-primary)]">Honest finding:</strong>{' '}
                {MODEL_LABELS[best.model]} ({best.pr_auc_point.toFixed(4)}) leads{' '}
                {MODEL_LABELS[bestHybrid.model]} ({bestHybrid.pr_auc_point.toFixed(4)}) and pure
                from-scratch {MODEL_LABELS[bestGnn.model]} ({bestGnn.pr_auc_point.toFixed(4)})
                because Elliptic&apos;s 72 aggregated features drift 10× harder post-shutdown.
              </span>
            </div>
          </Card>
        </MaskReveal>

        {/* Quick Live Inference (Button-to-Progress) */}
        <MaskReveal delay={0.18}>
          <Card className="flex h-full flex-col justify-between space-y-5 p-6">
            <div className="space-y-3">
              <div className="flex items-center gap-2">
                <Icon icon={ShieldAlert} size={20} className="text-[var(--heat-hot)]" />
                <h2 className="text-base font-semibold">Run Live Inference</h2>
              </div>
              <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">
                Score any test-period transaction on demand via{' '}
                <code className="rounded bg-[var(--bg-surface-2)] px-1 py-0.5 text-[11px]">
                  POST /predict
                </code>
                . Try <strong className="tabular-nums">72004593</strong> (illicit TP) or{' '}
                <strong className="tabular-nums">97004022</strong> (GNN FP / CatBoost TN).
              </p>

              <Input
                value={liveTxInput}
                onChange={setLiveTxInput}
                placeholder="Enter txId…"
                ariaLabel="Transaction ID for live inference"
              />

              <Button
                variant="primary"
                progress={inferProgress}
                pulseKey={inferPulse}
                onClick={runLiveInference}
                className="w-full"
              >
                <Icon icon={Play} size={16} />
                <span>
                  {inferProgress !== null
                    ? `Scoring ${Math.round(inferProgress * 100)}%`
                    : 'Run Live Inference'}
                </span>
              </Button>
            </div>

            {liveResult ? (
              <div className="space-y-3 rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-surface-2)]/70 p-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="tabular-nums text-xs font-semibold text-[var(--ink-primary)]">
                    tx #{liveResult.txId}
                  </span>
                  {liveResult.risk_score !== null && (
                    <RiskHeatBadge score={liveResult.risk_score} showBar />
                  )}
                </div>
                <p className="text-xs text-[var(--ink-secondary)]">{liveResult.message}</p>
                {liveResult.latency_ms !== null && (
                  <div className="tabular-nums text-[11px] text-[var(--ink-muted)]">
                    Live inference latency: {liveResult.latency_ms.toFixed(2)} ms · Threshold{' '}
                    {liveResult.threshold}
                  </div>
                )}
                {liveResult.txId !== null && (
                  <Button
                    variant="secondary"
                    onClick={() => {
                      setSelectedStep(42);
                      setSelectedTxId(liveResult.txId);
                      setActiveTab('explorer');
                    }}
                    className="w-full"
                  >
                    Open in Investigator
                    <Icon icon={ArrowRight} size={16} />
                  </Button>
                )}
              </div>
            ) : (
              <div className="space-y-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/50 p-4 text-xs text-[var(--ink-secondary)]">
                <div className="font-medium text-[var(--ink-primary)]">
                  Top Global TreeSHAP Share
                </div>
                <div className="flex justify-between tabular-nums">
                  <span>Local transaction features (93)</span>
                  <span className="font-semibold text-[var(--heat-hot)]">
                    {(data.shap_highlight.local_share * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex justify-between tabular-nums">
                  <span>Aggregated neighbour features (72)</span>
                  <span className="font-semibold text-[var(--heat-cool)]">
                    {(data.shap_highlight.agg_share * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            )}
          </Card>
        </MaskReveal>
      </div>
    </div>
  );
}
