import { useCallback } from 'react';
import { flushSync } from 'react-dom';
import { useAppStore, type ThemeMode } from '../store/useAppStore';

interface ViewTransitionLike {
  ready: Promise<void>;
  finished: Promise<void>;
}

type DocWithViewTransition = Document & {
  startViewTransition?: (updateCallback: () => void) => ViewTransitionLike;
};

function applyThemeToDOM(theme: ThemeMode): void {
  document.documentElement.dataset.theme = theme;
  document.documentElement.classList.toggle('dark', theme === 'dark');
  document.documentElement.style.colorScheme = theme;
  try {
    localStorage.setItem('chainwatch-theme', theme);
  } catch {
    // Ignore storage quota errors in private browsing
  }
}

/**
 * Mandatory Dark Mode Wipe:
 * Uses `document.startViewTransition` with a circular `clip-path` expanding from the exact
 * centre of the clicked toggle button to the farthest viewport corner (~650ms ease-in-out).
 * Gracefully falls back to a 150ms opacity/color fade if unsupported or prefers-reduced-motion.
 */
export function useThemeWipe() {
  const theme = useAppStore((s) => s.theme);
  const setTheme = useAppStore((s) => s.setTheme);

  const toggleTheme = useCallback(
    (triggerEl?: HTMLElement | null) => {
      const next: ThemeMode = theme === 'dark' ? 'light' : 'dark';
      const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      const doc = document as DocWithViewTransition;

      if (!doc.startViewTransition || prefersReduced) {
        document.documentElement.classList.add('theme-fade-transition');
        applyThemeToDOM(next);
        setTheme(next);
        window.setTimeout(() => {
          document.documentElement.classList.remove('theme-fade-transition');
        }, 165);
        return;
      }

      const rect = triggerEl?.getBoundingClientRect();
      const x = rect ? rect.left + rect.width / 2 : window.innerWidth - 36;
      const y = rect ? rect.top + rect.height / 2 : 32;
      const endRadius = Math.hypot(
        Math.max(x, window.innerWidth - x),
        Math.max(y, window.innerHeight - y),
      );

      const transition = doc.startViewTransition(() => {
        flushSync(() => {
          applyThemeToDOM(next);
          setTheme(next);
        });
      });

      transition.ready
        .then(() => {
          document.documentElement.animate(
            {
              clipPath: [
                `circle(0px at ${x}px ${y}px)`,
                `circle(${endRadius}px at ${x}px ${y}px)`,
              ],
            },
            {
              duration: 650,
              easing: 'cubic-bezier(0.4, 0, 0.2, 1)',
              pseudoElement: '::view-transition-new(root)',
            },
          );
        })
        .catch(() => {
          applyThemeToDOM(next);
          setTheme(next);
        });
    },
    [theme, setTheme],
  );

  return { theme, toggleTheme };
}
