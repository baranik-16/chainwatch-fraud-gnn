import { forwardRef, type ReactNode } from 'react';
import { motion, type HTMLMotionProps } from 'framer-motion';
import { useReducedMotion } from '../../hooks/useReducedMotion';

export type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger';
export type ButtonSize = 'md' | 'lg';

export interface ButtonProps extends Omit<HTMLMotionProps<'button'>, 'children'> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  /**
   * Button-to-progress mode: pass 0..1 to animate an OKLCH fill left-to-right inside the button.
   */
  progress?: number | null;
  /**
   * Pulse-to-confirm trigger key: increment/change to emit a brief confirmation pulse ring.
   */
  pulseKey?: number;
  children: ReactNode;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  {
    variant = 'secondary',
    size = 'md',
    progress = null,
    pulseKey = 0,
    className = '',
    disabled,
    children,
    ...rest
  },
  ref,
) {
  const reduced = useReducedMotion();
  const isProgress = progress !== null && progress !== undefined;
  const clamped = isProgress ? Math.max(0, Math.min(1, progress)) : 0;

  const variantStyles: Record<ButtonVariant, string> = {
    primary:
      'text-[var(--ink-inverse)] bg-[var(--accent-primary)] hover:bg-[var(--accent-primary-hover)] border border-transparent shadow-[var(--shadow-sm)]',
    secondary:
      'text-[var(--ink-primary)] bg-[var(--bg-surface)] hover:bg-[var(--bg-surface-2)] border border-[var(--border-strong)] shadow-[var(--shadow-sm)]',
    ghost:
      'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-surface-2)] border border-transparent',
    danger:
      'text-[var(--heat-hot)] bg-[var(--heat-hot-bg)] hover:brightness-95 border border-[var(--border-accent)]',
  };

  // Fitts's Law: >= 44px minimum touch target height
  const sizeStyles: Record<ButtonSize, string> = {
    md: 'min-h-[44px] px-4 text-sm font-medium rounded-xl gap-2',
    lg: 'min-h-[48px] px-5 text-sm font-semibold rounded-xl gap-2.5',
  };

  return (
    <motion.button
      ref={ref}
      type={rest.type ?? 'button'}
      disabled={disabled}
      whileHover={reduced || disabled ? undefined : { y: -1 }}
      whileTap={reduced || disabled ? undefined : { scale: 0.97 }}
      transition={{ type: 'spring', stiffness: 520, damping: 32 }}
      className={`relative inline-flex items-center justify-center overflow-hidden select-none cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed transition-colors duration-150 ${variantStyles[variant]} ${sizeStyles[size]} ${className}`}
      {...rest}
    >
      {/* Button-to-progress fill layer */}
      {isProgress && (
        <motion.span
          aria-hidden="true"
          className="pointer-events-none absolute inset-y-0 left-0"
          style={{
            background:
              variant === 'primary'
                ? 'oklch(1 0 0 / 0.22)'
                : 'linear-gradient(90deg in oklch, var(--heat-cool-bg), var(--heat-warm-bg), var(--heat-hot-bg))',
          }}
          initial={false}
          animate={{ width: `${Math.round(clamped * 100)}%` }}
          transition={reduced ? { duration: 0 } : { duration: 0.18, ease: 'easeOut' }}
        />
      )}

      {/* Pulse-to-confirm expanding ring */}
      {pulseKey > 0 && !reduced && (
        <motion.span
          key={pulseKey}
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 rounded-xl border-2 border-[var(--accent-primary)]"
          initial={{ opacity: 0.85, scale: 0.94 }}
          animate={{ opacity: 0, scale: 1.12 }}
          transition={{ duration: 0.42, ease: 'easeOut' }}
        />
      )}

      <span className="relative z-10 inline-flex items-center gap-2">{children}</span>
    </motion.button>
  );
});
