import { useCallback, useEffect, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import { Check, Trash2 } from 'lucide-react';
import { SwapIcon } from './SwapIcon';
import { useReducedMotion } from '../../hooks/useReducedMotion';

export interface HoldToConfirmButtonProps {
  label: string;
  holdingLabel?: string;
  confirmedLabel?: string;
  holdDurationMs?: number;
  disabled?: boolean;
  onConfirm: () => void;
  className?: string;
}

/**
 * Hold-to-confirm destructive action button: press & hold (mouse, touch, or Space/Enter)
 * fills the button left-to-right; releasing early springs back safely without firing.
 */
export function HoldToConfirmButton({
  label,
  holdingLabel = 'Keep holding…',
  confirmedLabel = 'Cleared',
  holdDurationMs = 950,
  disabled = false,
  onConfirm,
  className = '',
}: HoldToConfirmButtonProps) {
  const reduced = useReducedMotion();
  const [holding, setHolding] = useState(false);
  const [progress, setProgress] = useState(0);
  const [confirmed, setConfirmed] = useState(false);
  const rafRef = useRef<number | null>(null);
  const startRef = useRef<number>(0);

  const cancelHold = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    setHolding(false);
    setProgress(0);
  }, []);

  const startHold = useCallback(() => {
    if (disabled || confirmed) return;
    setHolding(true);
    startRef.current = performance.now();

    const tick = (now: number) => {
      const elapsed = now - startRef.current;
      const pct = Math.min(1, elapsed / holdDurationMs);
      setProgress(pct);
      if (pct >= 1) {
        rafRef.current = null;
        setHolding(false);
        setConfirmed(true);
        onConfirm();
        window.setTimeout(() => {
          setConfirmed(false);
          setProgress(0);
        }, 1100);
        return;
      }
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
  }, [disabled, confirmed, holdDurationMs, onConfirm]);

  useEffect(() => cancelHold, [cancelHold]);

  return (
    <motion.button
      type="button"
      disabled={disabled}
      onPointerDown={startHold}
      onPointerUp={cancelHold}
      onPointerLeave={cancelHold}
      onPointerCancel={cancelHold}
      onKeyDown={(e) => {
        if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) {
          e.preventDefault();
          startHold();
        }
      }}
      onKeyUp={(e) => {
        if (e.key === ' ' || e.key === 'Enter') {
          cancelHold();
        }
      }}
      whileTap={reduced || disabled ? undefined : { scale: 0.97 }}
      aria-label={`${label} (hold to confirm)`}
      className={`relative inline-flex min-h-[44px] items-center justify-center gap-2 overflow-hidden rounded-xl border border-[var(--border-accent)] bg-[var(--heat-hot-bg)] px-4 text-sm font-medium text-[var(--heat-hot)] select-none cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${className}`}
    >
      <span
        aria-hidden="true"
        className="pointer-events-none absolute inset-y-0 left-0 transition-none"
        style={{
          width: `${Math.round((confirmed ? 1 : progress) * 100)}%`,
          background: 'oklch(0.55 0.20 26 / 0.25)',
        }}
      />
      <span className="relative z-10 inline-flex items-center gap-2">
        <SwapIcon
          icon={confirmed ? Check : Trash2}
          iconKey={confirmed ? 'confirmed' : 'trash'}
          size={16}
        />
        <span>{confirmed ? confirmedLabel : holding ? holdingLabel : label}</span>
      </span>
    </motion.button>
  );
}
