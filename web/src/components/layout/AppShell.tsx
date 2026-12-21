import { type ReactNode } from 'react';
import { motion } from 'framer-motion';
import {
  Activity,
  BarChart3,
  Bookmark,
  Compass,
  Flame,
  HelpCircle,
  Info,
  Layers,
  Sparkles,
} from 'lucide-react';
import { useAppStore, type AppTab } from '../../store/useAppStore';
import { Icon, IconButton, Popover } from '../ui';
import { ThemeToggleButton } from './ThemeToggleButton';
import { useReducedMotion } from '../../hooks/useReducedMotion';

const NAV_ITEMS: Array<{ id: AppTab; label: string; shortLabel: string; icon: typeof Flame }> = [
  { id: 'overview', label: 'Overview', shortLabel: 'Home', icon: Flame },
  { id: 'explorer', label: 'Explorer', shortLabel: 'Explore', icon: Compass },
  { id: 'arena', label: 'Model Arena', shortLabel: 'Models', icon: BarChart3 },
  { id: 'drift', label: 'Drift Lab', shortLabel: 'Drift', icon: Activity },
  { id: 'watchlist', label: 'Watchlist', shortLabel: 'Saved', icon: Bookmark },
  { id: 'about', label: 'Method', shortLabel: 'About', icon: Info },
];

export function AppShell({ children }: { children: ReactNode }) {
  const activeTab = useAppStore((s) => s.activeTab);
  const setActiveTab = useAppStore((s) => s.setActiveTab);
  const watchlistCount = useAppStore((s) => s.watchlist.length);
  const focusMode = useAppStore((s) => s.investigateFocusMode);
  const reduced = useReducedMotion();

  return (
    <div className="min-h-dvh overflow-x-clip bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-[80] focus:rounded-xl focus:bg-[var(--bg-elevated)] focus:px-4 focus:py-2 focus:text-sm focus:font-semibold focus:text-[var(--ink-primary)] focus:shadow-[var(--shadow-md)]"
      >
        Skip to main content
      </a>

      {/* Top Navigation Bar */}
      <header
        className={`sticky top-0 z-40 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)]/85 backdrop-blur-md transition-all duration-300 ${
          focusMode ? 'opacity-25 blur-[4px] pointer-events-none select-none' : ''
        }`}
      >
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-3 px-4 sm:px-6">
          {/* Brand Logo */}
          <button
            type="button"
            onClick={() => setActiveTab('overview')}
            className="flex min-h-[44px] items-center gap-2.5 rounded-xl px-1.5 text-left cursor-pointer"
          >
            <span className="flex h-9 w-9 items-center justify-center rounded-xl border border-[var(--border-accent)] bg-[var(--heat-hot-bg)] text-[var(--heat-hot)] shadow-[var(--shadow-sm)]">
              <Icon icon={Flame} size={20} />
            </span>
            <span className="flex flex-col leading-tight">
              <span className="text-sm font-semibold tracking-tight text-[var(--ink-primary)]">
                ChainWatch
              </span>
              <span className="hidden text-[11px] text-[var(--ink-muted)] lg:block">
                Elliptic Graph Forensics
              </span>
            </span>
          </button>

          {/* Desktop Section Tabs */}
          <nav
            aria-label="Primary sections"
            className="hidden items-center gap-0.5 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-1 md:flex lg:gap-1"
          >
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  aria-current={active ? 'page' : undefined}
                  className={`relative inline-flex min-h-[38px] items-center gap-1.5 rounded-xl px-2 text-xs font-medium transition-colors duration-150 cursor-pointer lg:px-3 ${
                    active
                      ? 'text-[var(--ink-primary)]'
                      : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="top-nav-pill"
                      transition={
                        reduced
                          ? { duration: 0.08 }
                          : { type: 'spring', stiffness: 540, damping: 36 }
                      }
                      className="absolute inset-0 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface-2)]"
                    />
                  )}
                  <Icon icon={item.icon} size={16} className="relative z-10" />
                  <span className="relative z-10">{item.label}</span>
                  {item.id === 'watchlist' && watchlistCount > 0 && (
                    <span className="tabular-nums relative z-10 rounded-full bg-[var(--heat-hot-bg)] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--heat-hot)]">
                      {watchlistCount}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          {/* Right Global Controls: Origin-Aware Help Menu + Mandatory Dark Mode Wipe */}
          <div className="flex items-center gap-2">
            <Popover
              align="right"
              trigger={(props) => (
                <IconButton {...props} label="Open ChainWatch guide and shortcuts">
                  <Icon icon={HelpCircle} size={20} />
                </IconButton>
              )}
            >
              {(close) => (
                <div className="w-72 space-y-3 p-2">
                  <div className="space-y-1">
                    <div className="flex items-center gap-2 text-xs font-semibold text-[var(--ink-primary)]">
                      <Icon icon={Sparkles} size={16} className="text-[var(--heat-hot)]" />
                      Risk as Heat Scale
                    </div>
                    <div
                      className="h-2 w-full rounded-full"
                      style={{ background: 'var(--gradient-heat)' }}
                    />
                    <div className="flex justify-between text-[11px] text-[var(--ink-muted)]">
                      <span>Cool · Low risk</span>
                      <span>Warm · Elevated</span>
                      <span>Coral · Critical</span>
                    </div>
                  </div>

                  <div className="space-y-1.5 border-t border-[var(--border-subtle)] pt-2.5 text-xs text-[var(--ink-secondary)]">
                    <p>
                      <strong className="text-[var(--ink-primary)]">Swipe right</strong> on any
                      transaction row to save to Watchlist;{' '}
                      <strong className="text-[var(--ink-primary)]">swipe left</strong> to review or
                      dismiss.
                    </p>
                    <p>
                      Tap a transaction to expand the{' '}
                      <strong className="text-[var(--ink-primary)]">Node Investigator</strong> in
                      place, then press{' '}
                      <strong className="text-[var(--ink-primary)]">Investigate</strong> to stage
                      focus.
                    </p>
                  </div>

                  <div className="flex items-center justify-between border-t border-[var(--border-subtle)] pt-2">
                    <button
                      type="button"
                      onClick={() => {
                        setActiveTab('design');
                        close();
                      }}
                      className="inline-flex min-h-[36px] items-center gap-1.5 rounded-xl px-2.5 text-xs font-medium text-[var(--ink-secondary)] hover:bg-[var(--bg-surface-2)] hover:text-[var(--ink-primary)] cursor-pointer"
                    >
                      <Icon icon={Layers} size={16} />
                      <span>Design Tokens (/design)</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setActiveTab('about');
                        close();
                      }}
                      className="inline-flex min-h-[36px] items-center rounded-xl px-2.5 text-xs font-medium text-[var(--heat-cool)] hover:bg-[var(--heat-cool-bg)] cursor-pointer"
                    >
                      Methodology →
                    </button>
                  </div>
                </div>
              )}
            </Popover>

            <ThemeToggleButton />
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main id="main-content" className="mx-auto max-w-6xl px-4 pt-6 pb-24 sm:px-6 md:pb-12">
        {children}
      </main>

      {/* Mobile Bottom Tab Bar within thumb reach (Fitts's Law: >= 44px targets) */}
      <nav
        aria-label="Mobile navigation"
        className={`fixed inset-x-0 bottom-0 z-40 border-t border-[var(--border-subtle)] bg-[var(--bg-surface)]/95 px-2 py-1.5 backdrop-blur-md md:hidden transition-all duration-300 ${
          focusMode ? 'opacity-20 blur-[4px] pointer-events-none' : ''
        }`}
      >
        <div className="mx-auto grid max-w-md grid-cols-5 gap-1">
          {NAV_ITEMS.slice(0, 5).map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                aria-current={active ? 'page' : undefined}
                className={`relative flex min-h-[48px] flex-col items-center justify-center gap-0.5 rounded-xl text-[11px] font-medium cursor-pointer ${
                  active
                    ? 'bg-[var(--bg-surface-2)] text-[var(--heat-hot)]'
                    : 'text-[var(--ink-secondary)]'
                }`}
              >
                <Icon icon={item.icon} size={20} />
                <span>{item.shortLabel}</span>
                {item.id === 'watchlist' && watchlistCount > 0 && (
                  <span className="tabular-nums absolute top-1 right-2.5 rounded-full bg-[var(--heat-hot)] px-1 text-[9px] font-bold text-[var(--ink-inverse)]">
                    {watchlistCount}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      </nav>
    </div>
  );
}
