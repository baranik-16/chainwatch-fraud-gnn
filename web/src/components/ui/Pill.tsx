import { motion } from 'framer-motion';
import { useReducedMotion } from '../../hooks/useReducedMotion';

export interface PillOption<T extends string> {
  value: T;
  label: string;
  count?: number;
}

export interface PillGroupProps<T extends string> {
  options: PillOption<T>[];
  value: T;
  onChange: (next: T) => void;
  layoutId: string;
  ariaLabel: string;
  className?: string;
}

/**
 * Sliding-indicator filter pills (instant <100ms Doherty feedback via shared layoutId).
 */
export function PillGroup<T extends string>({
  options,
  value,
  onChange,
  layoutId,
  ariaLabel,
  className = '',
}: PillGroupProps<T>) {
  const reduced = useReducedMotion();

  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className={`inline-flex flex-wrap items-center gap-1 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] p-1 ${className}`}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(opt.value)}
            className={`relative inline-flex min-h-[38px] items-center gap-1.5 rounded-xl px-3.5 text-xs font-medium transition-colors duration-150 cursor-pointer ${
              active
                ? 'text-[var(--ink-primary)]'
                : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
            }`}
          >
            {active && (
              <motion.span
                layoutId={layoutId}
                transition={
                  reduced
                    ? { duration: 0.08 }
                    : { type: 'spring', stiffness: 560, damping: 38 }
                }
                className="absolute inset-0 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] shadow-[var(--shadow-sm)]"
              />
            )}
            <span className="relative z-10">{opt.label}</span>
            {opt.count !== undefined && (
              <span className="relative z-10 tabular-nums rounded-md bg-[var(--bg-surface-2)] px-1.5 py-0.5 text-[11px] text-[var(--ink-muted)]">
                {opt.count.toLocaleString()}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}
