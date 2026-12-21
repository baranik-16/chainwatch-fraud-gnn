import { AnimatePresence, motion } from 'framer-motion';
import type { LucideIcon } from 'lucide-react';
import { Icon, type IconSize } from './Icon';
import { useReducedMotion } from '../../hooks/useReducedMotion';

export interface SwapIconProps {
  icon: LucideIcon;
  iconKey: string;
  size?: IconSize;
  className?: string;
}

/**
 * Crossfade icons with blur: opacity 0->1, scale 0.85->1, blur(6px)->0 over ~220ms.
 * Instant swap under prefers-reduced-motion.
 */
export function SwapIcon({ icon, iconKey, size = 20, className = '' }: SwapIconProps) {
  const reduced = useReducedMotion();

  if (reduced) {
    return (
      <span className="inline-flex items-center justify-center">
        <Icon icon={icon} size={size} className={className} />
      </span>
    );
  }

  return (
    <span
      className="relative inline-flex items-center justify-center"
      style={{ width: size, height: size }}
    >
      <AnimatePresence mode="wait" initial={false}>
        <motion.span
          key={iconKey}
          initial={{ opacity: 0, scale: 0.85, filter: 'blur(6px)' }}
          animate={{ opacity: 1, scale: 1, filter: 'blur(0px)' }}
          exit={{ opacity: 0, scale: 0.85, filter: 'blur(6px)' }}
          transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
          className="inline-flex items-center justify-center"
        >
          <Icon icon={icon} size={size} className={className} />
        </motion.span>
      </AnimatePresence>
    </span>
  );
}
