import { motion } from 'framer-motion';
import { ArrowRight, Download, Trash2 } from 'lucide-react';
import { useAppStore } from '../store/useAppStore';
import {
  Button,
  Card,
  DecodeText,
  HoldToConfirmButton,
  Icon,
  IconButton,
  MaskedScroller,
  MaskReveal,
  RiskHeatBadge,
} from '../components/ui';
import { EmptyState } from '../components/ui/EmptyState';
import { useReducedMotion } from '../hooks/useReducedMotion';

export function WatchlistPage() {
  const reduced = useReducedMotion();
  const watchlist = useAppStore((s) => s.watchlist);
  const removeFromWatchlist = useAppStore((s) => s.removeFromWatchlist);
  const updateNote = useAppStore((s) => s.updateWatchlistNote);
  const clearWatchlist = useAppStore((s) => s.clearWatchlist);
  const setActiveTab = useAppStore((s) => s.setActiveTab);
  const setSelectedStep = useAppStore((s) => s.setSelectedStep);
  const setSelectedTxId = useAppStore((s) => s.setSelectedTxId);
  const pushToast = useAppStore((s) => s.pushToast);

  const exportWatchlist = () => {
    const blob = new Blob([JSON.stringify(watchlist, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `chainwatch-watchlist-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    pushToast(`Exported ${watchlist.length} watchlist items`, 'cool');
  };

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <MaskReveal>
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1.5">
            <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
              <DecodeText text="Analyst" />{' '}
              <span className="font-serif-italic text-4xl font-normal text-[var(--heat-hot)] sm:text-5xl">
                Watchlist
              </span>
            </h1>
            <p className="text-sm text-[var(--ink-secondary)]">
              Saved transactions and triage notes persisted locally in your browser. Swipe left to
              remove an entry, or hold to clear the list safely.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Button variant="secondary" disabled={watchlist.length === 0} onClick={exportWatchlist}>
              <Icon icon={Download} size={16} />
              <span>Export JSON</span>
            </Button>

            {/* Mandatory Hold-to-Confirm Clear Watchlist */}
            <HoldToConfirmButton
              label="Hold to Clear All"
              holdingLabel="Keep holding to clear…"
              confirmedLabel="Watchlist Cleared"
              disabled={watchlist.length === 0}
              onConfirm={clearWatchlist}
            />
          </div>
        </div>
      </MaskReveal>

      {watchlist.length === 0 ? (
        <EmptyState
          title="Your watchlist is clear"
          description="Swipe right on any transaction in the Time-Step Explorer or click Watchlist inside the Node Investigator to bookmark transactions for deeper review."
          actionLabel="Explore flagged transactions"
          onAction={() => setActiveTab('explorer')}
        />
      ) : (
        <MaskedScroller maxHeightClass="max-h-[620px]" ariaLabel="Saved watchlist transactions">
          <div className="space-y-3 pr-1">
            {watchlist.map((entry) => (
              <motion.div
                key={entry.txId}
                layout={!reduced}
                drag={reduced ? false : 'x'}
                dragConstraints={{ left: -110, right: 0 }}
                dragElastic={0.25}
                onDragEnd={(_e, info) => {
                  if (info.offset.x < -84) {
                    removeFromWatchlist(entry.txId);
                  }
                }}
              >
                <Card className="space-y-3 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-2.5">
                      <span className="tabular-nums text-sm font-semibold text-[var(--ink-primary)]">
                        tx #{entry.txId}
                      </span>
                      <span className="tabular-nums rounded-full bg-[var(--bg-surface-2)] px-2.5 py-0.5 text-xs text-[var(--ink-secondary)]">
                        Step {entry.time_step}
                      </span>
                      <span className="rounded-full border border-[var(--border-subtle)] px-2.5 py-0.5 text-xs text-[var(--ink-muted)]">
                        Label: {entry.label_text}
                      </span>
                      <RiskHeatBadge score={entry.risk_score} showBar />
                    </div>

                    <div className="flex items-center gap-2">
                      <Button
                        variant="secondary"
                        onClick={() => {
                          setSelectedStep(entry.time_step);
                          setSelectedTxId(entry.txId);
                          setActiveTab('explorer');
                        }}
                      >
                        <span>Investigate</span>
                        <Icon icon={ArrowRight} size={16} />
                      </Button>
                      <IconButton
                        label={`Remove tx ${entry.txId} from watchlist`}
                        onClick={() => removeFromWatchlist(entry.txId)}
                      >
                        <Icon icon={Trash2} size={16} />
                      </IconButton>
                    </div>
                  </div>

                  <textarea
                    rows={2}
                    value={entry.note}
                    onChange={(e) => updateNote(entry.txId, e.target.value)}
                    placeholder="Add investigation notes (e.g., high illicit 1-hop neighbour ratio, peeling chain suspect)…"
                    aria-label={`Notes for transaction ${entry.txId}`}
                    className="w-full resize-none rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-3 py-2 text-xs text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:border-[var(--border-accent)] focus:outline-none"
                  />
                </Card>
              </motion.div>
            ))}
          </div>
        </MaskedScroller>
      )}
    </div>
  );
}
