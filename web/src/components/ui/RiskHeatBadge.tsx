import { getRiskCssVars } from '../../lib/riskHeat';

export interface RiskHeatBadgeProps {
  score: number;
  showBar?: boolean;
  className?: string;
}

export function RiskHeatBadge({ score, showBar = false, className = '' }: RiskHeatBadgeProps) {
  const { fg, bg } = getRiskCssVars(score);
  const pct = Math.round(score * 1000) / 10;

  return (
    <div className={`inline-flex items-center gap-2 ${className}`}>
      <span
        className="tabular-nums inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold"
        style={{
          color: fg,
          backgroundColor: bg,
          borderColor: 'var(--border-subtle)',
        }}
      >
        <span
          className="h-1.5 w-1.5 rounded-full"
          style={{ backgroundColor: fg }}
          aria-hidden="true"
        />
        {pct.toFixed(1)}%
      </span>
      {showBar && (
        <span className="relative h-1.5 w-16 overflow-hidden rounded-full bg-[var(--bg-surface-2)]">
          <span
            className="absolute inset-y-0 left-0 rounded-full"
            style={{ width: `${Math.max(4, pct)}%`, backgroundColor: fg }}
          />
        </span>
      )}
    </div>
  );
}
