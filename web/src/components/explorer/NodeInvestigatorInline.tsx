import { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Bookmark,
  BookmarkCheck,
  Copy,
  Download,
  Maximize2,
  Minimize2,
  MoreHorizontal,
  X,
} from 'lucide-react';
import { api, MODEL_LABELS } from '../../lib/api';
import { useAppStore } from '../../store/useAppStore';
import {
  Button,
  Icon,
  IconButton,
  PillGroup,
  Popover,
  RiskHeatBadge,
  Skeleton,
  SwapIcon,
} from '../ui';
import { SubgraphCanvas } from './SubgraphCanvas';

export interface NodeInvestigatorInlineProps {
  txId: number;
  model: string;
  onClose: () => void;
  onJumpToTx: (txId: number) => void;
}

/**
 * Node Investigator rendered INSIDE the expanded transaction row (expand-the-same-element).
 * Supports Stage-the-Focus mode (dim & blur surrounding UI while centering the subgraph)
 * and an Origin-Aware action menu.
 */
export function NodeInvestigatorInline({
  txId,
  model,
  onClose,
  onJumpToTx,
}: NodeInvestigatorInlineProps) {
  const [hops, setHops] = useState<'1' | '2'>('2');
  const [pulseKey, setPulseKey] = useState(0);

  const focusMode = useAppStore((s) => s.investigateFocusMode);
  const setFocusMode = useAppStore((s) => s.setInvestigateFocusMode);
  const watchlist = useAppStore((s) => s.watchlist);
  const addToWatchlist = useAppStore((s) => s.addToWatchlist);
  const removeFromWatchlist = useAppStore((s) => s.removeFromWatchlist);
  const pushToast = useAppStore((s) => s.pushToast);

  const isSaved = watchlist.some((w) => w.txId === txId);

  const detailQ = useQuery({
    queryKey: ['tx-detail', txId, model],
    queryFn: () => api.transactionDetail(txId, model),
  });

  const neighborsQ = useQuery({
    queryKey: ['tx-neighbors', txId, hops, model],
    queryFn: () => api.transactionNeighbors(txId, Number(hops), 55, model),
  });

  // Escape key exits Stage-the-Focus cleanly
  useEffect(() => {
    if (!focusMode) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setFocusMode(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [focusMode, setFocusMode]);

  const handleToggleWatchlist = () => {
    if (!detailQ.data) return;
    if (isSaved) {
      removeFromWatchlist(txId);
    } else {
      addToWatchlist({
        txId: detailQ.data.txId,
        time_step: detailQ.data.time_step,
        risk_score: detailQ.data.risk_score,
        label_text: detailQ.data.label_text,
      });
      setPulseKey((k) => k + 1);
    }
  };

  const handleCopyId = async () => {
    try {
      await navigator.clipboard.writeText(String(txId));
      pushToast(`Copied txId ${txId}`, 'cool');
    } catch {
      pushToast(`txId: ${txId}`, 'cool');
    }
  };

  const handleExportJson = () => {
    if (!detailQ.data) return;
    const blob = new Blob(
      [JSON.stringify({ detail: detailQ.data, neighbors: neighborsQ.data ?? null }, null, 2)],
      { type: 'application/json' },
    );
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `chainwatch-tx-${txId}.json`;
    a.click();
    URL.revokeObjectURL(url);
    pushToast(`Exported tx ${txId} JSON`, 'neutral');
  };

  const detail = detailQ.data;
  const maxShap = detail
    ? Math.max(0.01, ...detail.shap_contributors.map((s) => Math.abs(s.shap_value)))
    : 1;

  const investigatorContent = (
    <div
      className={
        focusMode
          ? 'surface-elevated fixed inset-4 z-[60] mx-auto my-auto flex max-h-[90dvh] max-w-5xl flex-col overflow-y-auto rounded-3xl p-5 sm:p-6'
          : 'mt-4 border-t border-[var(--border-subtle)] pt-4'
      }
    >
        {/* Action bar */}
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="tabular-nums text-sm font-semibold text-[var(--ink-primary)]">
              Node Investigator · tx #{txId}
            </span>
            {detail && <RiskHeatBadge score={detail.risk_score} showBar />}
            {focusMode && (
              <span className="rounded-full border border-[var(--border-accent)] bg-[var(--heat-hot-bg)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--heat-hot)]">
                Focus Stage · Esc to exit
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <Button
              variant={focusMode ? 'primary' : 'secondary'}
              onClick={() => setFocusMode(!focusMode)}
              data-testid="stage-focus-btn"
            >
              <SwapIcon
                icon={focusMode ? Minimize2 : Maximize2}
                iconKey={focusMode ? 'exit-focus' : 'enter-focus'}
                size={16}
              />
              <span>{focusMode ? 'Exit Focus' : 'Investigate'}</span>
            </Button>

            <Button variant="secondary" pulseKey={pulseKey} onClick={handleToggleWatchlist}>
              <SwapIcon
                icon={isSaved ? BookmarkCheck : Bookmark}
                iconKey={isSaved ? 'saved' : 'unsaved'}
                size={16}
              />
              <span className="hidden sm:inline">{isSaved ? 'Saved' : 'Watchlist'}</span>
            </Button>

            {/* Origin-aware Action Menu */}
            <Popover
              align="right"
              trigger={(props) => (
                <IconButton {...props} label="Transaction actions menu">
                  <Icon icon={MoreHorizontal} size={20} />
                </IconButton>
              )}
            >
              {(close) => (
                <div className="space-y-1">
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      void handleCopyId();
                      close();
                    }}
                    className="flex min-h-[40px] w-full items-center gap-2.5 rounded-xl px-3 text-left text-sm hover:bg-[var(--bg-surface-2)] cursor-pointer"
                  >
                    <Icon icon={Copy} size={16} />
                    <span>Copy txId</span>
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      handleExportJson();
                      close();
                    }}
                    className="flex min-h-[40px] w-full items-center gap-2.5 rounded-xl px-3 text-left text-sm hover:bg-[var(--bg-surface-2)] cursor-pointer"
                  >
                    <Icon icon={Download} size={16} />
                    <span>Export JSON</span>
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      handleToggleWatchlist();
                      close();
                    }}
                    className="flex min-h-[40px] w-full items-center gap-2.5 rounded-xl px-3 text-left text-sm hover:bg-[var(--bg-surface-2)] cursor-pointer"
                  >
                    <Icon icon={isSaved ? BookmarkCheck : Bookmark} size={16} />
                    <span>{isSaved ? 'Remove from watchlist' : 'Add to watchlist'}</span>
                  </button>
                </div>
              )}
            </Popover>

            <IconButton
              label="Collapse investigator"
              onClick={() => {
                setFocusMode(false);
                onClose();
              }}
            >
              <Icon icon={X} size={20} />
            </IconButton>
          </div>
        </div>

        {/* Main Content Grid: Subgraph Canvas + SHAP & Model Votes */}
        <div className="grid gap-5 lg:grid-cols-12">
          {/* Ego-Subgraph Canvas */}
          <div className="space-y-3 lg:col-span-7">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-[var(--ink-secondary)]">
                Ego-Subgraph Neighbourhood (Payment Flow)
              </span>
              <PillGroup
                layoutId={`hops-${txId}`}
                ariaLabel="Neighborhood hops"
                value={hops}
                onChange={setHops}
                options={[
                  { value: '1', label: '1-hop' },
                  { value: '2', label: '2-hop' },
                ]}
              />
            </div>

            {neighborsQ.isLoading ? (
              <Skeleton className="h-[320px] w-full rounded-2xl" />
            ) : neighborsQ.data ? (
              <SubgraphCanvas
                data={neighborsQ.data}
                height={focusMode ? 420 : 320}
                onSelectTx={onJumpToTx}
              />
            ) : (
              <div className="rounded-2xl border border-[var(--border-subtle)] p-6 text-xs text-[var(--ink-muted)]">
                Unable to load subgraph for tx #{txId}.
              </div>
            )}

            {/* 11-Model Consensus Votes */}
            {detail && (
              <div className="space-y-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/50 p-3.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-[var(--ink-primary)]">
                    Model Ensemble Consensus (11 Tuned Models)
                  </span>
                  <span className="tabular-nums text-[var(--ink-muted)]">
                    {detail.model_votes.filter((v) => v.flagged).length}/{detail.model_votes.length}{' '}
                    flagged
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                  {detail.model_votes.map((v) => (
                    <div
                      key={v.model}
                      className="flex items-center justify-between gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1.5 text-[11px] tabular-nums"
                    >
                      <span className="truncate font-medium text-[var(--ink-secondary)]">
                        {MODEL_LABELS[v.model] ?? v.model}
                      </span>
                      <span
                        className="font-semibold"
                        style={{
                          color: v.flagged ? 'var(--heat-hot)' : 'var(--heat-cool)',
                        }}
                      >
                        {(v.risk_score * 100).toFixed(0)}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Right Panel: Top-8 TreeSHAP Contributors & Structural Context */}
          <div className="space-y-4 lg:col-span-5">
            {detailQ.isLoading || !detail ? (
              <Skeleton className="h-72 w-full rounded-2xl" />
            ) : (
              <>
                <div className="grid grid-cols-3 gap-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/60 p-3 text-center tabular-nums">
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">In / Out Deg</div>
                    <div className="text-sm font-semibold">
                      {detail.in_degree} / {detail.out_degree}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">Illicit Nbrs</div>
                    <div className="text-sm font-semibold text-[var(--heat-hot)]">
                      {detail.nbr_illicit_count}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">Licit Nbrs</div>
                    <div className="text-sm font-semibold text-[var(--heat-cool)]">
                      {detail.nbr_licit_count}
                    </div>
                  </div>
                </div>

                <div className="space-y-2.5 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/40 p-4">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-[var(--ink-primary)]">
                      Top Contributing Features (TreeSHAP)
                    </span>
                    <span className="rounded-md bg-[var(--bg-surface)] px-1.5 py-0.5 text-[10px] text-[var(--ink-muted)]">
                      {detail.shap_source === 'node_exact' ? 'Exact per-node' : 'Global fallback'}
                    </span>
                  </div>

                  <div className="space-y-2">
                    {detail.shap_contributors.map((s) => {
                      const pos = s.shap_value >= 0;
                      const widthPct = Math.max(6, (Math.abs(s.shap_value) / maxShap) * 100);
                      return (
                        <div key={s.feature} className="space-y-1 text-xs">
                          <div className="flex items-center justify-between tabular-nums">
                            <span className="flex items-center gap-1.5 font-medium text-[var(--ink-primary)]">
                              <span>{s.feature}</span>
                              <span className="rounded bg-[var(--bg-surface)] px-1 py-0.2 text-[10px] text-[var(--ink-muted)]">
                                {s.group}
                              </span>
                            </span>
                            <span
                              className="font-semibold"
                              style={{ color: pos ? 'var(--heat-hot)' : 'var(--heat-cool)' }}
                            >
                              {pos ? '+' : ''}
                              {s.shap_value.toFixed(3)}
                            </span>
                          </div>
                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-surface-3)]">
                            <div
                              className="h-full rounded-full"
                              style={{
                                width: `${widthPct}%`,
                                backgroundColor: pos ? 'var(--heat-hot)' : 'var(--heat-cool)',
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      </div>
  );

  if (focusMode && typeof document !== 'undefined') {
    return createPortal(
      <>
        <div
          aria-hidden="true"
          onClick={() => setFocusMode(false)}
          className="fixed inset-0 z-50 bg-[var(--backdrop-stage)] backdrop-blur-md transition-opacity duration-300"
        />
        {investigatorContent}
      </>,
      document.body,
    );
  }

  return investigatorContent;
}
