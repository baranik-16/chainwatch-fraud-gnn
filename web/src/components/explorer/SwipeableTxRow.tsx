import { useState } from 'react';
import { motion, type PanInfo } from 'framer-motion';
import {
  Bookmark,
  BookmarkCheck,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  EyeOff,
} from 'lucide-react';
import type { TransactionRow } from '../../lib/api';
import { useAppStore } from '../../store/useAppStore';
import { Icon, RiskHeatBadge, SwapIcon } from '../ui';
import { useReducedMotion } from '../../hooks/useReducedMotion';
import { NodeInvestigatorInline } from './NodeInvestigatorInline';

export interface SwipeableTxRowProps {
  row: TransactionRow;
  model: string;
  expanded: boolean;
  onToggleExpand: () => void;
  onJumpToTx: (txId: number) => void;
}

const OUTCOME_BADGE: Record<
  TransactionRow['outcome'],
  { label: string; fg: string; bg: string }
> = {
  tp: { label: 'TP · Caught', fg: 'var(--heat-hot)', bg: 'var(--heat-hot-bg)' },
  fp: { label: 'FP · False Alarm', fg: 'var(--heat-warm)', bg: 'var(--heat-warm-bg)' },
  fn: { label: 'FN · Missed', fg: 'var(--heat-hot)', bg: 'var(--heat-hot-bg)' },
  tn: { label: 'TN · Licit', fg: 'var(--heat-cool)', bg: 'var(--heat-cool-bg)' },
  unknown: { label: 'Unlabelled', fg: 'var(--ink-muted)', bg: 'var(--bg-surface-2)' },
};

/**
 * Transaction row implementing:
 * - Swipe right (>72px): add to Watchlist + pulse-to-confirm
 * - Swipe left (<-72px): reveal "Mark reviewed" & "Dismiss" action drawer with rubber-band spring
 * - Expand the same element: clicking expands THIS exact row into NodeInvestigatorInline
 */
export function SwipeableTxRow({
  row,
  model,
  expanded,
  onToggleExpand,
  onJumpToTx,
}: SwipeableTxRowProps) {
  const reduced = useReducedMotion();
  const [revealLeftActions, setRevealLeftActions] = useState(false);
  const [pulseCount, setPulseCount] = useState(0);

  const watchlist = useAppStore((s) => s.watchlist);
  const addToWatchlist = useAppStore((s) => s.addToWatchlist);
  const dismissTx = useAppStore((s) => s.dismissTx);
  const markReviewedTx = useAppStore((s) => s.markReviewedTx);
  const reviewedTxIds = useAppStore((s) => s.reviewedTxIds);

  const isSaved = watchlist.some((w) => w.txId === row.txId);
  const isReviewed = reviewedTxIds.includes(row.txId);
  const badge = OUTCOME_BADGE[row.outcome];

  const handleDragEnd = (_event: MouseEvent | TouchEvent | PointerEvent, info: PanInfo) => {
    if (expanded) return;
    if (info.offset.x > 72) {
      addToWatchlist({
        txId: row.txId,
        time_step: row.time_step,
        risk_score: row.risk_score,
        label_text: row.label_text,
      });
      setPulseCount((c) => c + 1);
      setRevealLeftActions(false);
    } else if (info.offset.x < -72) {
      setRevealLeftActions(true);
    } else {
      setRevealLeftActions(false);
    }
  };

  return (
    <motion.div
      layout={!reduced}
      transition={{ duration: 0.26, ease: [0.22, 1, 0.36, 1] }}
      className="relative overflow-hidden rounded-2xl"
    >
      {/* Background swipe hints */}
      {!expanded && (
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 flex items-center justify-between rounded-2xl px-4 text-xs font-medium"
        >
          <span className="inline-flex items-center gap-1.5 text-[var(--heat-hot)]">
            <Icon icon={Bookmark} size={16} />
            Watchlist
          </span>
          <span className="inline-flex items-center gap-1.5 text-[var(--ink-secondary)]">
            Review / Dismiss
            <Icon icon={EyeOff} size={16} />
          </span>
        </div>
      )}

      {/* Draggable foreground row (expands in place when selected) */}
      <motion.div
        drag={expanded || reduced ? false : 'x'}
        dragConstraints={{ left: -148, right: 96 }}
        dragElastic={0.32}
        animate={{ x: !expanded && revealLeftActions ? -144 : 0 }}
        onDragEnd={handleDragEnd}
        transition={{ type: 'spring', stiffness: 460, damping: 32 }}
        className={`surface-card relative rounded-2xl p-4 ${
          expanded ? 'border-[var(--border-accent)]' : 'hover:border-[var(--border-strong)]'
        }`}
      >
        {/* Pulse-to-confirm overlay when saved via swipe or quick button */}
        {pulseCount > 0 && !reduced && (
          <motion.span
            key={pulseCount}
            aria-hidden="true"
            initial={{ opacity: 0.85, scale: 0.98 }}
            animate={{ opacity: 0, scale: 1.03 }}
            transition={{ duration: 0.45, ease: 'easeOut' }}
            className="pointer-events-none absolute inset-0 rounded-2xl border-2 border-[var(--heat-hot)]"
          />
        )}

        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Primary expandable button */}
          <button
            type="button"
            data-testid="tx-row-expand"
            onClick={() => {
              setRevealLeftActions(false);
              onToggleExpand();
            }}
            aria-expanded={expanded}
            className="flex min-h-[44px] flex-1 items-center gap-3 text-left cursor-pointer"
          >
            <div className="min-w-0 flex-1 space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <span className="tabular-nums text-sm font-semibold text-[var(--ink-primary)]">
                  tx #{row.txId}
                </span>
                <span
                  className="rounded-full px-2 py-0.5 text-[11px] font-medium"
                  style={{ color: badge.fg, backgroundColor: badge.bg }}
                >
                  {badge.label}
                </span>
                {isReviewed && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-[var(--heat-cool-bg)] px-2 py-0.5 text-[11px] font-medium text-[var(--heat-cool)]">
                    <Icon icon={CheckCircle2} size={16} />
                    Reviewed
                  </span>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5 text-xs text-[var(--ink-secondary)] tabular-nums">
                <span>
                  deg {row.total_degree} ({row.in_degree} in · {row.out_degree} out)
                </span>
                <span>
                  1-hop: <strong className="text-[var(--heat-hot)]">{row.nbr_illicit_count}</strong>{' '}
                  illicit ·{' '}
                  <strong className="text-[var(--heat-cool)]">{row.nbr_licit_count}</strong> licit
                </span>
                <span>
                  votes {row.model_votes_flagged}/{row.total_models}
                </span>
              </div>
            </div>
          </button>

          {/* Right metrics + quick watchlist + expand chevron */}
          <div className="flex items-center gap-2">
            <RiskHeatBadge score={row.risk_score} showBar />

            <button
              type="button"
              aria-label={isSaved ? `Saved tx ${row.txId}` : `Add tx ${row.txId} to watchlist`}
              onClick={() => {
                addToWatchlist({
                  txId: row.txId,
                  time_step: row.time_step,
                  risk_score: row.risk_score,
                  label_text: row.label_text,
                });
                setPulseCount((c) => c + 1);
              }}
              className={`inline-flex h-11 w-11 items-center justify-center rounded-xl border transition-colors cursor-pointer ${
                isSaved
                  ? 'border-[var(--border-accent)] bg-[var(--heat-hot-bg)] text-[var(--heat-hot)]'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-surface-2)]/60 text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
              }`}
            >
              <SwapIcon
                icon={isSaved ? BookmarkCheck : Bookmark}
                iconKey={isSaved ? 'saved' : 'unsaved'}
                size={16}
              />
            </button>

            <button
              type="button"
              aria-label={expanded ? 'Collapse transaction details' : 'Expand transaction details'}
              onClick={onToggleExpand}
              className="inline-flex h-11 w-11 items-center justify-center rounded-xl border border-[var(--border-subtle)] text-[var(--ink-secondary)] hover:bg-[var(--bg-surface-2)] cursor-pointer"
            >
              <SwapIcon
                icon={expanded ? ChevronUp : ChevronDown}
                iconKey={expanded ? 'open' : 'closed'}
                size={16}
              />
            </button>
          </div>
        </div>

        {/* Inline Expanded Node Investigator (SAME element!) */}
        {expanded && (
          <NodeInvestigatorInline
            txId={row.txId}
            model={model}
            onClose={onToggleExpand}
            onJumpToTx={onJumpToTx}
          />
        )}
      </motion.div>

      {/* Revealed swipe-left action buttons */}
      {!expanded && revealLeftActions && (
        <div className="absolute inset-y-0 right-1 flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              markReviewedTx(row.txId);
              setRevealLeftActions(false);
            }}
            className="flex h-11 items-center rounded-xl bg-[var(--heat-cool-bg)] px-2.5 text-xs font-semibold text-[var(--heat-cool)] cursor-pointer"
          >
            Reviewed
          </button>
          <button
            type="button"
            onClick={() => {
              dismissTx(row.txId);
              setRevealLeftActions(false);
            }}
            className="flex h-11 items-center rounded-xl bg-[var(--heat-hot-bg)] px-2.5 text-xs font-semibold text-[var(--heat-hot)] cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}
    </motion.div>
  );
}
