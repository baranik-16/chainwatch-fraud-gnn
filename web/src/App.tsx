import { useEffect } from 'react';
import { AppShell } from './components/layout/AppShell';
import { ToastViewport } from './components/ui';
import { AboutPage } from './pages/AboutPage';
import { DesignSystemPage } from './pages/DesignSystemPage';
import { DriftLabPage } from './pages/DriftLabPage';
import { ExplorerPage } from './pages/ExplorerPage';
import { ModelArenaPage } from './pages/ModelArenaPage';
import { OverviewPage } from './pages/OverviewPage';
import { WatchlistPage } from './pages/WatchlistPage';
import { useAppStore, type AppTab } from './store/useAppStore';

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

export function App() {
  const activeTab = useAppStore((s) => s.activeTab);
  const setActiveTab = useAppStore((s) => s.setActiveTab);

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
        {activeTab === 'overview' && <OverviewPage />}
        {activeTab === 'explorer' && <ExplorerPage />}
        {activeTab === 'arena' && <ModelArenaPage />}
        {activeTab === 'drift' && <DriftLabPage />}
        {activeTab === 'watchlist' && <WatchlistPage />}
        {activeTab === 'about' && <AboutPage />}
        {activeTab === 'design' && <DesignSystemPage />}
      </AppShell>
      <ToastViewport />
    </>
  );
}

export default App;
