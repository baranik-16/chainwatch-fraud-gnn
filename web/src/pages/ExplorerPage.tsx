import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useVirtualizer } from '@tanstack/react-virtual';
import { AnimatePresence, motion } from 'framer-motion';
import { AlertTriangle, ChevronLeft, ChevronRight, RotateCcw } from 'lucide-react';
import { api, MODEL_LABELS, type TxFilterMode } from '../lib/api';
import { useAppStore } from '../store/useAppStore';
import {
  Button,
  Card,
  DecodeText,
  Icon,
  Input,
  MaskReveal,
  PillGroup,
  Slider,
  TransactionListSkeleton,
} from '../components/ui';
import { EmptyState } from '../components/ui/EmptyState';
import { SwipeableTxRow } from '../components/explorer/SwipeableTxRow';
import { useReducedMotion } from '../hooks/useReducedMotion';

const FILTER_OPTIONS: Array<{ value: TxFilterMode; label: string }> = [
  { value: 'all', label: 'All' },
  { value: 'flagged', label: 'Flagged' },
  { value: 'illicit', label: 'Labelled illicit' },
  { value: 'missed', label: 'Missed (FN)' },
  { value: 'false_alarm', label: 'False alarms (FP)' },
];

export function ExplorerPage() {
  const reduced = useReducedMotion();
  const selectedStep = useAppStore((s) => s.selectedStep);
  const setSelectedStep = useAppStore((s) => s.setSelectedStep);
  const selectedTxId = useAppStore((s) => s.selectedTxId);
  const setSelectedTxId = useAppStore((s) => s.setSelectedTxId);
  const dismissedTxIds = useAppStore((s) => s.dismissedTxIds);
  const resetTriageFlags = useAppStore((s) => s.resetTriageFlags);

  const [model, setModel] = useState<string>('catboost');
  const [threshold, setThreshold] = useState<number>(0.64);
  const [filter, setFilter] = useState<TxFilterMode>('flagged');
  const [search, setSearch] = useState<string>('');
  const [page, setPage] = useState<number>(1);
  // Tap pill -> skeleton -> blurred handoff (<400ms total)
  const [pillHandoff, setPillHandoff] = useState(false);

  const [scrollEl, setScrollEl] = useState<HTMLDivElement | null>(null);
  const [elasticY, setElasticY] = useState(0);
  const elasticTimerRef = useRef<number | null>(null);

  const timestepsQ = useQuery({
    queryKey: ['timesteps'],
    queryFn: api.timesteps,
  });

  const txQ = useQuery({
    queryKey: ['timestep-tx', selectedStep, model, threshold, filter, search, page],
    queryFn: () =>
      api.timestepTransactions({
        step: selectedStep,
        model,
        threshold,
        filter,
        search: search.trim() || undefined,
        page,
        pageSize: 150,
      }),
    placeholderData: (prev) => prev,
  });

  const handleFilterChange = (next: TxFilterMode) => {
    setFilter(next);
    setPage(1);
    setSelectedTxId(null);
    if (!reduced) {
      setPillHandoff(true);
      window.setTimeout(() => setPillHandoff(false), 165);
    }
  };

  useEffect(() => {
    setPage(1);
  }, [selectedStep, model, threshold, search]);

  const currentStepMeta = timestepsQ.data?.find((s) => s.time_step === selectedStep);
  const stats = txQ.data?.stats;
  const visibleItems = (txQ.data?.items ?? []).filter((r) => !dismissedTxIds.includes(r.txId));

  // Virtualize transaction list for smooth 60fps scrolling on large pages (100k+ dataset scale)
  const rowVirtualizer = useVirtualizer({
    count: visibleItems.length,
    getScrollElement: () => scrollEl,
    estimateSize: (index) => (visibleItems[index]?.txId === selectedTxId ? 540 : 96),
    overscan: 6,
  });

  useEffect(() => {
    rowVirtualizer.measure();
  }, [selectedTxId, visibleItems.length, scrollEl, rowVirtualizer]);

  const handleBoundaryWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (reduced || !scrollEl) return;
    const el = scrollEl;
    const atTop = el.scrollTop <= 0 && e.deltaY < 0;
    const atBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - 1 && e.deltaY > 0;
    if (atTop || atBottom) {
      const nudge = atTop ? Math.min(14, -e.deltaY * 0.14) : Math.max(-14, -e.deltaY * 0.14);
      setElasticY(nudge);
      if (elasticTimerRef.current) window.clearTimeout(elasticTimerRef.current);
      elasticTimerRef.current = window.setTimeout(() => setElasticY(0), 140);
    }
  };

  return (
    <div className="space-y-6">
      <MaskReveal>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1.5">
            <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
              <DecodeText text="Time-Step" />{' '}
              <span className="font-serif-italic text-4xl font-normal text-[var(--heat-hot)] sm:text-5xl">
                Explorer
              </span>
            </h1>
            <p className="text-sm text-[var(--ink-secondary)]">
              Rank 67,504 held-out test transactions by risk heat, adjust operating thresholds live,
              and expand any row to investigate its 1–2 hop graph &amp; SHAP drivers.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <label htmlFor="explorer-model-select" className="text-xs text-[var(--ink-muted)]">
              Scoring model
            </label>
            <select
              id="explorer-model-select"
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="min-h-[44px] rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 text-xs font-medium text-[var(--ink-primary)] cursor-pointer"
            >
              {Object.entries(MODEL_LABELS).map(([key, label]) => (
                <option key={key} value={key}>
                  {label}
                </option>
              ))}
            </select>
          </div>
        </div>
      </MaskReveal>

      {/* Sliders & Live Threshold Operating Readout */}
      <Card className="space-y-5 p-5">
        <div className="grid gap-6 md:grid-cols-2">
          <div className="space-y-1">
            <Slider
              label="Bitcoin Snapshot Time Step (35–49)"
              value={selectedStep}
              min={35}
              max={49}
              step={1}
              valueLabel={`Step ${selectedStep}${selectedStep >= 43 ? ' · Shutdown' : ''}`}
              onChange={setSelectedStep}
            />
            {currentStepMeta && (
              <div className="flex flex-wrap items-center gap-2 text-[11px] tabular-nums text-[var(--ink-muted)]">
                <span>{currentStepMeta.n_nodes.toLocaleString()} nodes</span>
                <span>·</span>
                <span>
                  {currentStepMeta.n_illicit} illicit (
                  {(currentStepMeta.illicit_rate_labelled * 100).toFixed(2)}%)
                </span>
                <span>·</span>
                <span>Local PSI {currentStepMeta.local_mean_psi.toFixed(3)}</span>
                {currentStepMeta.is_shutdown_regime && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-[var(--heat-hot-bg)] px-2 py-0.5 font-medium text-[var(--heat-hot)]">
                    <Icon icon={AlertTriangle} size={16} />
                    Post-shutdown regime
                  </span>
                )}
              </div>
            )}
          </div>

          <div className="space-y-1">
            <Slider
              label="Decision Risk Threshold (Live Precision / Recall)"
              value={threshold}
              min={0.05}
              max={0.95}
              step={0.01}
              heatGradient
              valueLabel={`${Math.round(threshold * 100)}% (${threshold.toFixed(2)})`}
              onChange={setThreshold}
            />
            {stats && (
              <div className="flex flex-wrap items-center gap-3 text-[11px] tabular-nums text-[var(--ink-secondary)]">
                <span>
                  Precision{' '}
                  <strong className="text-[var(--ink-primary)]">
                    {(stats.precision * 100).toFixed(1)}%
                  </strong>
                </span>
                <span>
                  Recall{' '}
                  <strong className="text-[var(--ink-primary)]">
                    {(stats.recall * 100).toFixed(1)}%
                  </strong>
                </span>
                <span>
                  Illicit F1{' '}
                  <strong className="text-[var(--heat-hot)]">{stats.illicit_f1.toFixed(3)}</strong>
                </span>
                <span>
                  Flagged{' '}
                  <strong className="text-[var(--ink-primary)]">
                    {stats.n_flagged_total.toLocaleString()}
                  </strong>
                </span>
                <span className="text-[var(--ink-muted)]">
                  (TP {stats.tp} · FP {stats.fp} · FN {stats.fn})
                </span>
              </div>
            )}
          </div>
        </div>

        {/* Filter Pills (Tap pill -> skeleton -> blurred handoff) + Search */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--border-subtle)] pt-4">
          <PillGroup
            layoutId="explorer-filter-pills"
            ariaLabel="Filter transactions"
            value={filter}
            onChange={handleFilterChange}
            options={FILTER_OPTIONS}
          />

          <div className="flex items-center gap-2">
            <Input
              value={search}
              onChange={setSearch}
              showSearchIcon
              placeholder="Filter txId…"
              ariaLabel="Search transactions by txId"
              className="w-48 sm:w-56"
            />
            {dismissedTxIds.length > 0 && (
              <Button variant="ghost" onClick={resetTriageFlags}>
                <Icon icon={RotateCcw} size={16} />
                <span>Restore ({dismissedTxIds.length})</span>
              </Button>
            )}
          </div>
        </div>
      </Card>

      {/* Virtualized Transaction List with Tap-Pill -> Skeleton -> Blurred Crossfade + Masked Edges */}
      <AnimatePresence mode="wait">
        {pillHandoff || (txQ.isLoading && !txQ.data) ? (
          <motion.div
            key="skeleton"
            initial={{ opacity: 0.4 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.14 }}
          >
            <TransactionListSkeleton rows={6} />
          </motion.div>
        ) : visibleItems.length === 0 ? (
          <motion.div
            key="empty"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.2 }}
          >
            <EmptyState
              title="No transactions match this slice"
              description={`Step ${selectedStep} has 0 transactions matching "${filter}" at threshold ${threshold.toFixed(2)}. Try lowering the threshold or switching filter pills.`}
              actionLabel="Show all transactions"
              onAction={() => {
                setFilter('all');
                setSearch('');
              }}
            />
          </motion.div>
        ) : (
          <motion.div
            key={`${filter}-${selectedStep}-${page}`}
            initial={reduced ? { opacity: 1 } : { opacity: 0, filter: 'blur(5px)' }}
            animate={{ opacity: 1, filter: 'blur(0px)' }}
            transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
            className="space-y-3"
          >
            <div
              ref={setScrollEl}
              onWheel={handleBoundaryWheel}
              aria-label="Virtualized ranked transaction list"
              className="masked-scroll-y max-h-[680px] overflow-y-auto py-3 pr-1"
            >
              <motion.div
                animate={{ y: elasticY }}
                transition={{ type: 'spring', stiffness: 420, damping: 28 }}
                style={{
                  height: `${rowVirtualizer.getTotalSize()}px`,
                  width: '100%',
                  position: 'relative',
                }}
              >
                {rowVirtualizer.getVirtualItems().map((vRow) => {
                  const row = visibleItems[vRow.index];
                  if (!row) return null;
                  return (
                    <div
                      key={row.txId}
                      data-index={vRow.index}
                      ref={rowVirtualizer.measureElement}
                      style={{
                        position: 'absolute',
                        top: 0,
                        left: 0,
                        width: '100%',
                        transform: `translateY(${vRow.start}px)`,
                        paddingBottom: '10px',
                      }}
                    >
                      <SwipeableTxRow
                        row={row}
                        model={model}
                        expanded={selectedTxId === row.txId}
                        onToggleExpand={() =>
                          setSelectedTxId(selectedTxId === row.txId ? null : row.txId)
                        }
                        onJumpToTx={(nextId) => {
                          setSearch(String(nextId));
                          setFilter('all');
                          setSelectedTxId(nextId);
                        }}
                      />
                    </div>
                  );
                })}
              </motion.div>
            </div>

            {txQ.data && txQ.data.total_pages > 1 && (
              <div className="flex items-center justify-between pt-1 text-xs text-[var(--ink-secondary)] tabular-nums">
                <span>
                  Page {txQ.data.page} of {txQ.data.total_pages} (
                  {txQ.data.total_matching.toLocaleString()} matching · virtualized)
                </span>
                <div className="flex items-center gap-2">
                  <Button
                    variant="secondary"
                    disabled={page <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                  >
                    <Icon icon={ChevronLeft} size={16} />
                    <span>Prev</span>
                  </Button>
                  <Button
                    variant="secondary"
                    disabled={page >= txQ.data.total_pages}
                    onClick={() => setPage((p) => Math.min(txQ.data.total_pages, p + 1))}
                  >
                    <span>Next</span>
                    <Icon icon={ChevronRight} size={16} />
                  </Button>
                </div>
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
