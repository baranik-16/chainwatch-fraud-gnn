import type { ReactNode } from 'react';
import { motion } from 'framer-motion';
import { useReducedMotion } from '../../hooks/useReducedMotion';

export interface MaskRevealProps {
  children: ReactNode;
  delay?: number;
  className?: string;
}

/**
 * Reveal with clip-path masks for headings, cards, lists, and charts.
 */
export function MaskReveal({ children, delay = 0, className = '' }: MaskRevealProps) {
  const reduced = useReducedMotion();

  if (reduced) {
    return <div className={className}>{children}</div>;
  }

  return (
    <motion.div
      initial={{ clipPath: 'inset(0% 0% 100% 0% round 12px)', opacity: 0.25, y: 8 }}
      animate={{ clipPath: 'inset(0% 0% 0% 0% round 0px)', opacity: 1, y: 0 }}
      transition={{ duration: 0.36, delay, ease: [0.22, 1, 0.36, 1] }}
      className={className}
    >
      {children}
    </motion.div>
  );
}
