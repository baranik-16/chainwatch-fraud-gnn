import { useRef } from 'react';
import { Moon, Sun } from 'lucide-react';
import { useThemeWipe } from '../../hooks/useThemeWipe';
import { IconButton } from '../ui/IconButton';
import { SwapIcon } from '../ui/SwapIcon';

export function ThemeToggleButton() {
  const { theme, toggleTheme } = useThemeWipe();
  const btnRef = useRef<HTMLButtonElement | null>(null);

  return (
    <IconButton
      ref={btnRef}
      label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
      data-testid="theme-toggle"
      onClick={() => toggleTheme(btnRef.current)}
    >
      <SwapIcon
        icon={theme === 'dark' ? Sun : Moon}
        iconKey={theme}
        size={20}
      />
    </IconButton>
  );
}
