import { Flame } from 'lucide-react';
import { ThemeToggleButton } from './components/layout/ThemeToggleButton';
import { Icon, ToastViewport } from './components/ui';
import { DesignSystemPage } from './pages/DesignSystemPage';
import { useAppStore } from './store/useAppStore';

export function App() {
  const activeTab = useAppStore((s) => s.activeTab);
  const setActiveTab = useAppStore((s) => s.setActiveTab);

  return (
    <div className="min-h-dvh bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
      <header className="sticky top-0 z-40 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)]/85 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4 sm:px-6">
          <button
            type="button"
            onClick={() => setActiveTab('overview')}
            className="flex items-center gap-2.5 rounded-xl px-2 py-1 text-left cursor-pointer"
          >
            <span className="flex h-9 w-9 items-center justify-center rounded-xl border border-[var(--border-accent)] bg-[var(--heat-hot-bg)] text-[var(--heat-hot)]">
              <Icon icon={Flame} size={20} />
            </span>
            <span className="text-base font-semibold tracking-tight">ChainWatch</span>
          </button>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setActiveTab(activeTab === 'design' ? 'overview' : 'design')}
              className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] cursor-pointer"
            >
              {activeTab === 'design' ? 'Exit /design' : '/design tokens'}
            </button>
            <ThemeToggleButton />
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
        <DesignSystemPage />
      </main>

      <ToastViewport />
    </div>
  );
}

export default App;
