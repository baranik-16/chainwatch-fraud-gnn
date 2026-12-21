import { Search, X } from 'lucide-react';
import { Icon } from './Icon';

export interface InputProps {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  ariaLabel: string;
  showSearchIcon?: boolean;
  className?: string;
}

export function Input({
  value,
  onChange,
  placeholder,
  ariaLabel,
  showSearchIcon = false,
  className = '',
}: InputProps) {
  return (
    <div
      className={`relative flex min-h-[44px] items-center rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3 shadow-[var(--shadow-sm)] focus-within:border-[var(--border-accent)] focus-within:ring-2 focus-within:ring-[var(--ring-focus)] ${className}`}
    >
      {showSearchIcon && <Icon icon={Search} size={16} className="mr-2 text-[var(--ink-muted)]" />}
      <input
        type="text"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        aria-label={ariaLabel}
        className="w-full bg-transparent text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none tabular-nums"
      />
      {value && (
        <button
          type="button"
          onClick={() => onChange('')}
          aria-label="Clear input"
          className="ml-1 inline-flex h-7 w-7 items-center justify-center rounded-lg text-[var(--ink-muted)] hover:bg-[var(--bg-surface-2)] hover:text-[var(--ink-primary)] cursor-pointer"
        >
          <Icon icon={X} size={16} />
        </button>
      )}
    </div>
  );
}
