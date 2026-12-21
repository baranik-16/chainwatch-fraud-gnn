import { create } from 'zustand';

export type ThemeMode = 'light' | 'dark';
export type AppTab =
  | 'overview'
  | 'explorer'
  | 'arena'
  | 'drift'
  | 'watchlist'
  | 'about'
  | 'design';

export interface WatchlistEntry {
  txId: number;
  time_step: number;
  risk_score: number;
  label_text: 'illicit' | 'licit' | 'unknown';
  note: string;
  addedAt: string;
}

export interface ToastMessage {
  id: string;
  title: string;
  tone: 'neutral' | 'cool' | 'warm' | 'hot';
}

interface AppState {
  theme: ThemeMode;
  setTheme: (theme: ThemeMode) => void;

  activeTab: AppTab;
  setActiveTab: (tab: AppTab) => void;

  // Deep-link / investigator selection
  selectedStep: number;
  setSelectedStep: (step: number) => void;
  selectedTxId: number | null;
  setSelectedTxId: (txId: number | null) => void;
  investigateFocusMode: boolean;
  setInvestigateFocusMode: (on: boolean) => void;

  // Watchlist persisted in localStorage
  watchlist: WatchlistEntry[];
  addToWatchlist: (entry: Omit<WatchlistEntry, 'note' | 'addedAt'>) => void;
  removeFromWatchlist: (txId: number) => void;
  updateWatchlistNote: (txId: number, note: string) => void;
  clearWatchlist: () => void;

  // Local review / dismiss flags (for swipe actions)
  dismissedTxIds: number[];
  reviewedTxIds: number[];
  dismissTx: (txId: number) => void;
  markReviewedTx: (txId: number) => void;
  resetTriageFlags: () => void;

  // Toasts
  toasts: ToastMessage[];
  pushToast: (title: string, tone?: ToastMessage['tone']) => void;
  dismissToast: (id: string) => void;
}

const WATCHLIST_KEY = 'chainwatch-watchlist-v1';

function loadInitialTheme(): ThemeMode {
  if (typeof window === 'undefined') return 'light';
  const attr = document.documentElement.dataset.theme;
  if (attr === 'dark' || attr === 'light') return attr;
  const stored = localStorage.getItem('chainwatch-theme');
  if (stored === 'dark' || stored === 'light') return stored;
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function loadInitialWatchlist(): WatchlistEntry[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = localStorage.getItem(WATCHLIST_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveWatchlist(list: WatchlistEntry[]): void {
  try {
    localStorage.setItem(WATCHLIST_KEY, JSON.stringify(list));
  } catch {
    // Ignore storage errors
  }
}

function loadInitialTab(): AppTab {
  if (typeof window === 'undefined') return 'overview';
  const path = window.location.pathname.replace(/^\/+/, '').toLowerCase();
  if (path === 'design') return 'design';
  if (path === 'explorer') return 'explorer';
  if (path === 'arena') return 'arena';
  if (path === 'drift') return 'drift';
  if (path === 'watchlist') return 'watchlist';
  if (path === 'about') return 'about';
  return 'overview';
}

export const useAppStore = create<AppState>((set, get) => ({
  theme: loadInitialTheme(),
  setTheme: (theme) => set({ theme }),

  activeTab: loadInitialTab(),
  setActiveTab: (activeTab) => {
    set({ activeTab, investigateFocusMode: false });
    if (typeof window !== 'undefined') {
      const nextUrl = activeTab === 'overview' ? '/' : `/${activeTab}`;
      if (window.location.pathname !== nextUrl) {
        window.history.pushState({}, '', nextUrl);
      }
    }
  },

  selectedStep: 42,
  setSelectedStep: (selectedStep) => set({ selectedStep, selectedTxId: null, investigateFocusMode: false }),
  selectedTxId: null,
  setSelectedTxId: (selectedTxId) => set({ selectedTxId, investigateFocusMode: false }),
  investigateFocusMode: false,
  setInvestigateFocusMode: (investigateFocusMode) => set({ investigateFocusMode }),

  watchlist: loadInitialWatchlist(),
  addToWatchlist: (entry) => {
    const existing = get().watchlist;
    if (existing.some((w) => w.txId === entry.txId)) {
      get().pushToast(`tx ${entry.txId} is already on your watchlist`, 'cool');
      return;
    }
    const next: WatchlistEntry[] = [
      { ...entry, note: '', addedAt: new Date().toISOString() },
      ...existing,
    ];
    saveWatchlist(next);
    set({ watchlist: next });
    get().pushToast(`Added tx ${entry.txId} to watchlist`, 'hot');
  },
  removeFromWatchlist: (txId) => {
    const next = get().watchlist.filter((w) => w.txId !== txId);
    saveWatchlist(next);
    set({ watchlist: next });
    get().pushToast(`Removed tx ${txId} from watchlist`, 'neutral');
  },
  updateWatchlistNote: (txId, note) => {
    const next = get().watchlist.map((w) => (w.txId === txId ? { ...w, note } : w));
    saveWatchlist(next);
    set({ watchlist: next });
  },
  clearWatchlist: () => {
    saveWatchlist([]);
    set({ watchlist: [] });
    get().pushToast('Watchlist cleared', 'warm');
  },

  dismissedTxIds: [],
  reviewedTxIds: [],
  dismissTx: (txId) => {
    const prev = get().dismissedTxIds;
    if (!prev.includes(txId)) {
      set({ dismissedTxIds: [...prev, txId] });
      get().pushToast(`Dismissed tx ${txId}`, 'neutral');
    }
  },
  markReviewedTx: (txId) => {
    const prev = get().reviewedTxIds;
    if (!prev.includes(txId)) {
      set({ reviewedTxIds: [...prev, txId] });
      get().pushToast(`Marked tx ${txId} reviewed`, 'cool');
    }
  },
  resetTriageFlags: () => set({ dismissedTxIds: [], reviewedTxIds: [] }),

  toasts: [],
  pushToast: (title, tone = 'neutral') => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    set((s) => ({ toasts: [...s.toasts.slice(-2), { id, title, tone }] }));
    window.setTimeout(() => {
      set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }));
    }, 3200);
  },
  dismissToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
}));
