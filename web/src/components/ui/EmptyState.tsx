import { Button } from './Button';

export interface EmptyStateProps {
  title: string;
  description: string;
  actionLabel?: string;
  onAction?: () => void;
}

/**
 * Warm empty/error state with bespoke inline SVG illustration and one clear action (Hick's Law).
 */
export function EmptyState({ title, description, actionLabel, onAction }: EmptyStateProps) {
  return (
    <div className="surface-card flex flex-col items-center justify-center rounded-2xl px-6 py-12 text-center">
      <svg
        width="88"
        height="64"
        viewBox="0 0 88 64"
        fill="none"
        aria-hidden="true"
        className="mb-4"
      >
        <circle
          cx="22"
          cy="34"
          r="9"
          stroke="var(--heat-cool)"
          strokeWidth="1.75"
          fill="var(--heat-cool-bg)"
        />
        <circle
          cx="46"
          cy="18"
          r="7"
          stroke="var(--heat-warm)"
          strokeWidth="1.75"
          fill="var(--heat-warm-bg)"
        />
        <circle
          cx="66"
          cy="40"
          r="10"
          stroke="var(--heat-hot)"
          strokeWidth="1.75"
          fill="var(--heat-hot-bg)"
        />
        <path
          d="M30 29L39.5 22.5M52 22.5L59 32M31 36L56 39"
          stroke="var(--border-strong)"
          strokeWidth="1.5"
          strokeDasharray="3 3"
          strokeLinecap="round"
        />
      </svg>
      <h3 className="text-base font-semibold text-[var(--ink-primary)]">{title}</h3>
      <p className="mt-1.5 max-w-md text-sm text-[var(--ink-secondary)]">{description}</p>
      {actionLabel && onAction && (
        <Button variant="primary" onClick={onAction} className="mt-5">
          {actionLabel}
        </Button>
      )}
    </div>
  );
}
