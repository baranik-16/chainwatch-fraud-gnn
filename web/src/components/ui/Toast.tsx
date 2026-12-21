import { AnimatePresence, motion } from 'framer-motion';
import { CheckCircle2, Flame, Info, X } from 'lucide-react';
import { useAppStore, type ToastMessage } from '../../store/useAppStore';
import { Icon } from './Icon';
import { useReducedMotion } from '../../hooks/useReducedMotion';

function toneIcon(tone: ToastMessage['tone']) {
  if (tone === 'hot') return Flame;
  if (tone === 'cool') return CheckCircle2;
  return Info;
}

function toneColor(tone: ToastMessage['tone']) {
  if (tone === 'hot') return 'text-[var(--heat-hot)]';
  if (tone === 'warm') return 'text-[var(--heat-warm)]';
  if (tone === 'cool') return 'text-[var(--heat-cool)]';
  return 'text-[var(--ink-secondary)]';
}

export function ToastViewport() {
  const toasts = useAppStore((s) => s.toasts);
  const dismiss = useAppStore((s) => s.dismissToast);
  const reduced = useReducedMotion();

  return (
    <div
      aria-live="polite"
      className="pointer-events-none fixed right-4 bottom-20 z-[70] flex flex-col gap-2 md:bottom-6"
    >
      <AnimatePresence>
        {toasts.map((t) => (
          <motion.div
            key={t.id}
            initial={reduced ? { opacity: 0 } : { opacity: 0, y: 12, scale: 0.95 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={reduced ? { opacity: 0 } : { opacity: 0, y: 8, scale: 0.95 }}
            transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
            className="surface-elevated pointer-events-auto flex items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-sm text-[var(--ink-primary)]"
          >
            <Icon icon={toneIcon(t.tone)} size={16} className={toneColor(t.tone)} />
            <span className="font-medium">{t.title}</span>
            <button
              type="button"
              onClick={() => dismiss(t.id)}
              aria-label="Dismiss notification"
              className="ml-1 rounded-md p-1 text-[var(--ink-muted)] hover:bg-[var(--bg-surface-2)] hover:text-[var(--ink-primary)] cursor-pointer"
            >
              <Icon icon={X} size={16} />
            </button>
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  );
}
