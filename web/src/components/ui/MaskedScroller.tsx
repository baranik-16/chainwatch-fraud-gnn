import { useRef, useState, type ReactNode } from 'react';
import { motion } from 'framer-motion';
import { useReducedMotion } from '../../hooks/useReducedMotion';

export interface MaskedScrollerProps {
  children: ReactNode;
  className?: string;
  maxHeightClass?: string;
  ariaLabel?: string;
}

/**
 * Scrollable container with CSS `mask-image` soft fades at top & bottom edges plus subtle
 * wheel rubber-band resistance at scroll boundaries.
 */
export function MaskedScroller({
  children,
  className = '',
  maxHeightClass = 'max-h-[540px]',
  ariaLabel,
}: MaskedScrollerProps) {
  const reduced = useReducedMotion();
  const scrollRef = useRef<HTMLDivElement>(null);
  const [elasticY, setElasticY] = useState(0);
  const timerRef = useRef<number | null>(null);

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (reduced || !scrollRef.current) return;
    const el = scrollRef.current;
    const atTop = el.scrollTop <= 0 && e.deltaY < 0;
    const atBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - 1 && e.deltaY > 0;
    if (atTop || atBottom) {
      const nudge = atTop ? Math.min(14, -e.deltaY * 0.14) : Math.max(-14, -e.deltaY * 0.14);
      setElasticY(nudge);
      if (timerRef.current) window.clearTimeout(timerRef.current);
      timerRef.current = window.setTimeout(() => setElasticY(0), 140);
    }
  };

  return (
    <div
      ref={scrollRef}
      onWheel={handleWheel}
      aria-label={ariaLabel}
      className={`masked-scroll-y overflow-y-auto py-3 ${maxHeightClass} ${className}`}
    >
      <motion.div
        animate={{ y: elasticY }}
        transition={{ type: 'spring', stiffness: 420, damping: 28 }}
      >
        {children}
      </motion.div>
    </div>
  );
}
