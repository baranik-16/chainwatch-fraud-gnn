import type { LucideIcon } from 'lucide-react';

export type IconSize = 16 | 20 | 24;

export interface IconProps {
  icon: LucideIcon;
  size?: IconSize;
  className?: string;
  'aria-hidden'?: boolean;
}

/**
 * Single matched-weight icon wrapper enforcing strokeWidth=1.75 and sizes 16/20/24 only.
 */
export function Icon({
  icon: Lucide,
  size = 20,
  className = '',
  'aria-hidden': ariaHidden = true,
}: IconProps) {
  return (
    <Lucide
      size={size}
      strokeWidth={1.75}
      className={`shrink-0 ${className}`}
      aria-hidden={ariaHidden}
    />
  );
}
