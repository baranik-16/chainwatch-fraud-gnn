import { useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { useReducedMotion } from '../../hooks/useReducedMotion';

export interface PopoverProps {
  trigger: (props: {
    ref: React.RefObject<HTMLButtonElement | null>;
    onClick: () => void;
    'aria-expanded': boolean;
    'aria-controls': string;
  }) => ReactNode;
  children: (close: () => void) => ReactNode;
  align?: 'left' | 'right';
  className?: string;
}

/**
 * Origin-aware Popover / Menu:
 * Computes exact `transform-origin` relative to the trigger button's viewport centre so
 * the popover expands directly out of the clicked trigger.
 */
export function Popover({ trigger, children, align = 'right', className = '' }: PopoverProps) {
  const reduced = useReducedMotion();
  const [open, setOpen] = useState(false);
  const [origin, setOrigin] = useState<string>(align === 'right' ? 'top right' : 'top left');
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);
  const panelId = useId();

  useLayoutEffect(() => {
    if (!open || !triggerRef.current || !panelRef.current) return;
    const tRect = triggerRef.current.getBoundingClientRect();
    const pRect = panelRef.current.getBoundingClientRect();
    const ox = Math.max(8, Math.min(pRect.width - 8, tRect.left + tRect.width / 2 - pRect.left));
    const oy = tRect.bottom <= pRect.top + 12 ? 0 : pRect.height;
    setOrigin(`${Math.round(ox)}px ${Math.round(oy)}px`);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (
        panelRef.current?.contains(target) ||
        triggerRef.current?.contains(target)
      ) {
        return;
      }
      setOpen(false);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    document.addEventListener('mousedown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  return (
    <div className="relative inline-flex">
      {trigger({
        ref: triggerRef,
        onClick: () => setOpen((o) => !o),
        'aria-expanded': open,
        'aria-controls': panelId,
      })}

      <AnimatePresence>
        {open && (
          <motion.div
            ref={panelRef}
            id={panelId}
            role="menu"
            style={{ transformOrigin: origin }}
            initial={
              reduced
                ? { opacity: 0 }
                : { opacity: 0, scale: 0.88, y: -4, filter: 'blur(4px)' }
            }
            animate={{ opacity: 1, scale: 1, y: 0, filter: 'blur(0px)' }}
            exit={
              reduced
                ? { opacity: 0 }
                : { opacity: 0, scale: 0.9, y: -4, filter: 'blur(4px)' }
            }
            transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
            className={`surface-elevated absolute top-full z-50 mt-2 min-w-[230px] rounded-2xl p-2 ${
              align === 'right' ? 'right-0' : 'left-0'
            } ${className}`}
          >
            {children(() => setOpen(false))}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
