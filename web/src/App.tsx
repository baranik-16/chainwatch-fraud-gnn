import { lazy, Suspense, useEffect } from 'react';
import { AppShell } from './components/layout/AppShell';
import { Skeleton, ToastViewport } from './components/ui';
import { OverviewPage } from './pages/OverviewPage';
import { useAppStore, type AppTab } from './store/useAppStore';

const ExplorerPage = lazy(() =>
  import('./pages/ExplorerPage').then((m) => ({ default: m.ExplorerPage })),
);
const ModelArenaPage = lazy(() =>
  import('./pages/ModelArenaPage').then((m) => ({ default: m.ModelArenaPage })),
);
const DriftLabPage = lazy(() =>
  import('./pages/DriftLabPage').then((m) => ({ default: m.DriftLabPage })),
);
const WatchlistPage = lazy(() =>
  import('./pages/WatchlistPage').then((m) => ({ default: m.WatchlistPage })),
);
const AboutPage = lazy(() => import('./pages/AboutPage').then((m) => ({ default: m.AboutPage })));
const DesignSystemPage = lazy(() =>
  import('./pages/DesignSystemPage').then((m) => ({ default: m.DesignSystemPage })),
);

const TAB_TITLES: Record<AppTab, string> = {
  overview: 'ChainWatch — Illicit Bitcoin Transaction Forensics',
  explorer: 'Time-Step Explorer · ChainWatch',
  arena: 'Model Arena · ChainWatch',
  drift: 'Concept Drift Lab · ChainWatch',
  watchlist: 'Analyst Watchlist · ChainWatch',
  about: 'Methodology & Ethics · ChainWatch',
  design: 'Design System (/design) · ChainWatch',
};

function routeFromPath(pathname: string): AppTab {
  const clean = pathname.replace(/^\/+/, '').toLowerCase();
  if (
    clean === 'explorer' ||
    clean === 'arena' ||
    clean === 'drift' ||
    clean === 'watchlist' ||
    clean === 'about' ||
    clean === 'design'
  ) {
    return clean;
  }
  return 'overview';
}

function RouteFallback() {
  return (
    <div className="space-y-4" aria-busy="true" aria-label="Loading screen">
      <Skeleton className="h-14 w-2/3 rounded-2xl" />
      <Skeleton className="h-64 w-full rounded-2xl" />
    </div>
  );
}

export function App() {
  const activeTab = useAppStore((s) => s.activeTab);
  const setActiveTab = useAppStore((s) => s.setActiveTab);

  useEffect(() => {
    document.title = TAB_TITLES[activeTab];
  }, [activeTab]);

  useEffect(() => {
    const onPop = () => {
      setActiveTab(routeFromPath(window.location.pathname));
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, [setActiveTab]);

  return (
    <>
      <AppShell>
        <Suspense fallback={<RouteFallback />}>
          {activeTab === 'overview' && <OverviewPage />}
          {activeTab === 'explorer' && <ExplorerPage />}
          {activeTab === 'arena' && <ModelArenaPage />}
          {activeTab === 'drift' && <DriftLabPage />}
          {activeTab === 'watchlist' && <WatchlistPage />}
          {activeTab === 'about' && <AboutPage />}
          {activeTab === 'design' && <DesignSystemPage />}
        </Suspense>
      </AppShell>
      <ToastViewport />
    </>
  );
}

export default App;
