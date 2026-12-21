import type { HTMLAttributes, ReactNode } from 'react';

export interface CardProps extends HTMLAttributes<HTMLDivElement> {
  elevated?: boolean;
  interactive?: boolean;
  children: ReactNode;
}

export function Card({
  elevated = false,
  interactive = false,
  className = '',
  children,
  ...rest
}: CardProps) {
  return (
    <div
      className={`rounded-2xl ${elevated ? 'surface-elevated' : 'surface-card'} ${
        interactive
          ? 'transition-transform duration-200 hover:-translate-y-0.5 hover:border-[var(--border-strong)]'
          : ''
      } ${className}`}
      {...rest}
    >
      {children}
    </div>
  );
}
