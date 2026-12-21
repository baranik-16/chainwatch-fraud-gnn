import { useEffect, useState } from 'react';
import { useReducedMotion } from '../../hooks/useReducedMotion';

const GLYPHS = '0123456789ABCDEF#%';

export interface DecodeTextProps {
  text: string;
  durationMs?: number;
  className?: string;
  as?: 'span' | 'h1' | 'h2' | 'h3' | 'p';
}

/**
 * RequestAnimationFrame left-to-right text decode effect (~780ms).
 * Preserves exact final text in `aria-label`, uses inline-block fixed width to avoid jitter,
 * and resolves immediately under `prefers-reduced-motion`.
 */
export function DecodeText({
  text,
  durationMs = 780,
  className = '',
  as: Tag = 'span',
}: DecodeTextProps) {
  const reduced = useReducedMotion();
  const [display, setDisplay] = useState(text);

  useEffect(() => {
    if (reduced || !text) {
      setDisplay(text);
      return;
    }

    let rafId = 0;
    const start = performance.now();
    const chars = Array.from(text);

    const step = (now: number) => {
      const progress = Math.min(1, (now - start) / durationMs);
      const locked = Math.floor(progress * chars.length);
      const next = chars
        .map((ch, idx) => {
          if (ch === ' ' || ch === '\n' || idx < locked) return ch;
          const glyphIdx = Math.floor((idx * 17 + now * 0.04) % GLYPHS.length);
          return GLYPHS[glyphIdx];
        })
        .join('');
      setDisplay(next);
      if (progress < 1) {
        rafId = requestAnimationFrame(step);
      } else {
        setDisplay(text);
      }
    };

    rafId = requestAnimationFrame(step);
    return () => cancelAnimationFrame(rafId);
  }, [text, durationMs, reduced]);

  return (
    <Tag aria-label={text} className={`inline-block ${className}`}>
      <span aria-hidden="true">{display}</span>
    </Tag>
  );
}
