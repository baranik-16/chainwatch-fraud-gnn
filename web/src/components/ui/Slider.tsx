import { useRef, useState } from 'react';
import { motion } from 'framer-motion';
import { useReducedMotion } from '../../hooks/useReducedMotion';

export interface SliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  valueLabel?: string;
  heatGradient?: boolean;
  onChange: (value: number) => void;
  className?: string;
}

/**
 * Accessible range slider with rubber-band past-the-edge elastic feedback:
 * dragging past min or max softly stretches the track/thumb horizontally and springs back on release.
 */
export function Slider({
  label,
  value,
  min,
  max,
  step = 1,
  valueLabel,
  heatGradient = false,
  onChange,
  className = '',
}: SliderProps) {
  const reduced = useReducedMotion();
  const trackRef = useRef<HTMLDivElement>(null);
  const [overshootX, setOvershootX] = useState(0);
  const draggingRef = useRef(false);

  const pct = max > min ? ((value - min) / (max - min)) * 100 : 0;

  const updateFromClientX = (clientX: number) => {
    const el = trackRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const rawRatio = (clientX - rect.left) / Math.max(1, rect.width);

    if (rawRatio < 0) {
      const pull = Math.max(-18, rawRatio * 42);
      setOvershootX(reduced ? 0 : pull);
      onChange(min);
      return;
    }
    if (rawRatio > 1) {
      const pull = Math.min(18, (rawRatio - 1) * 42);
      setOvershootX(reduced ? 0 : pull);
      onChange(max);
      return;
    }

    setOvershootX(0);
    const rawVal = min + rawRatio * (max - min);
    const snapped = Math.round(rawVal / step) * step;
    const clamped = Math.max(min, Math.min(max, Number(snapped.toFixed(6))));
    onChange(clamped);
  };

  return (
    <div className={`space-y-2 ${className}`}>
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="font-medium text-[var(--ink-secondary)]">{label}</span>
        <span className="tabular-nums font-semibold text-[var(--ink-primary)]">
          {valueLabel ?? value}
        </span>
      </div>

      <motion.div
        ref={trackRef}
        animate={{ x: overshootX }}
        transition={{ type: 'spring', stiffness: 460, damping: 24 }}
        onPointerDown={(e) => {
          draggingRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          updateFromClientX(e.clientX);
        }}
        onPointerMove={(e) => {
          if (!draggingRef.current) return;
          updateFromClientX(e.clientX);
        }}
        onPointerUp={() => {
          draggingRef.current = false;
          setOvershootX(0);
        }}
        onPointerCancel={() => {
          draggingRef.current = false;
          setOvershootX(0);
        }}
        className="relative flex h-11 touch-none items-center select-none cursor-pointer"
      >
        <div
          className="relative h-2 w-full overflow-hidden rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface-2)]"
          style={heatGradient ? { background: 'var(--gradient-heat)' } : undefined}
        >
          {!heatGradient && (
            <div
              className="absolute inset-y-0 left-0 rounded-full bg-[var(--accent-primary)]"
              style={{ width: `${pct}%` }}
            />
          )}
        </div>

        {/* Accessible native range overlay for full keyboard (Arrow/Home/End) support */}
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          aria-label={label}
          onChange={(e) => onChange(Number(e.target.value))}
          className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
        />

        {/* Visual tactile thumb */}
        <span
          aria-hidden="true"
          className="pointer-events-none absolute top-1/2 h-5 w-5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[var(--bg-surface)] bg-[var(--ink-primary)] shadow-[var(--shadow-md)]"
          style={{ left: `${pct}%` }}
        />
      </motion.div>
    </div>
  );
}
