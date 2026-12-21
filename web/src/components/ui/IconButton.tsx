import { forwardRef, type ReactNode } from 'react';
import { motion, type HTMLMotionProps } from 'framer-motion';
import { useReducedMotion } from '../../hooks/useReducedMotion';

export interface IconButtonProps extends Omit<HTMLMotionProps<'button'>, 'children'> {
  label: string;
  active?: boolean;
  children: ReactNode;
}

/**
 * Fitts's Law compliant 44x44px minimum touch-target icon button with alpha borders.
 */
export const IconButton = forwardRef<HTMLButtonElement, IconButtonProps>(function IconButton(
  { label, active = false, className = '', disabled, children, ...rest },
  ref,
) {
  const reduced = useReducedMotion();

  return (
    <motion.button
      ref={ref}
      type={rest.type ?? 'button'}
      aria-label={label}
      title={label}
      disabled={disabled}
      whileHover={reduced || disabled ? undefined : { y: -1 }}
      whileTap={reduced || disabled ? undefined : { scale: 0.94 }}
      transition={{ type: 'spring', stiffness: 520, damping: 32 }}
      className={`inline-flex h-11 w-11 items-center justify-center rounded-xl border transition-colors duration-150 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${
        active
          ? 'border-[var(--border-accent)] bg-[var(--heat-hot-bg)] text-[var(--heat-hot)]'
          : 'border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-surface-2)] hover:text-[var(--ink-primary)]'
      } ${className}`}
      {...rest}
    >
      {children}
    </motion.button>
  );
});
