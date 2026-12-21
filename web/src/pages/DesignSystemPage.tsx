import { useState } from 'react';
import {
  Activity,
  Bookmark,
  BookmarkCheck,
  Copy,
  Download,
  Flame,
  MoreHorizontal,
  Play,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import {
  Button,
  Card,
  DecodeText,
  HoldToConfirmButton,
  Icon,
  IconButton,
  Input,
  MaskedScroller,
  MaskReveal,
  PillGroup,
  Popover,
  RiskHeatBadge,
  Skeleton,
  Slider,
  SwapIcon,
} from '../components/ui';
import { useAppStore } from '../store/useAppStore';

const SWATCHES = [
  { name: 'Canvas', css: 'var(--bg-canvas)' },
  { name: 'Surface', css: 'var(--bg-surface)' },
  { name: 'Surface 2', css: 'var(--bg-surface-2)' },
  { name: 'Cool Risk', css: 'var(--heat-cool)' },
  { name: 'Mild Risk', css: 'var(--heat-mild)' },
  { name: 'Warm Risk', css: 'var(--heat-warm)' },
  { name: 'Hot Risk', css: 'var(--heat-hot)' },
];

export function DesignSystemPage() {
  const pushToast = useAppStore((s) => s.pushToast);
  const [pill, setPill] = useState<'all' | 'flagged' | 'illicit'>('all');
  const [sliderVal, setSliderVal] = useState(42);
  const [search, setSearch] = useState('');
  const [saved, setSaved] = useState(false);
  const [pulseKey, setPulseKey] = useState(0);
  const [progress, setProgress] = useState<number | null>(null);
  const [decodeSeed, setDecodeSeed] = useState(0);

  const runDemoProgress = () => {
    if (progress !== null) return;
    let p = 0;
    setProgress(0.05);
    const id = window.setInterval(() => {
      p += 0.14;
      if (p >= 1) {
        window.clearInterval(id);
        setProgress(1);
        setPulseKey((k) => k + 1);
        pushToast('Replay progress finished', 'cool');
        window.setTimeout(() => setProgress(null), 500);
      } else {
        setProgress(p);
      }
    }, 120);
  };

  return (
    <div className="mx-auto max-w-5xl space-y-8 pb-16">
      <MaskReveal>
        <div className="space-y-3">
          <span className="inline-flex items-center gap-2 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-1 text-xs font-medium text-[var(--ink-secondary)]">
            <Icon icon={Sparkles} size={16} className="text-[var(--heat-hot)]" />
            Hidden Showcase Route · /design
          </span>
          <h1 className="text-3xl font-semibold tracking-tight text-[var(--ink-primary)] sm:text-4xl">
            <DecodeText key={decodeSeed} text="Risk as heat, engineered with" />{' '}
            <span className="font-serif-italic text-4xl font-normal text-[var(--heat-hot)] sm:text-5xl">
              precision.
            </span>
          </h1>
          <p className="max-w-2xl text-sm text-[var(--ink-secondary)]">
            Every ChainWatch primitive in both OKLCH themes. Click the theme toggle in the top bar
            to test the circular View Transition Dark Mode Wipe originating from the button centre.
          </p>
        </div>
      </MaskReveal>

      {/* OKLCH Tokens & Risk Gradient */}
      <Card className="space-y-5 p-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-semibold">OKLCH Surface &amp; Risk-as-Heat Ramp</h2>
          <Button size="md" onClick={() => setDecodeSeed((s) => s + 1)}>
            Replay Text Decode
          </Button>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
          {SWATCHES.map((sw) => (
            <div key={sw.name} className="space-y-1.5">
              <div
                className="h-14 rounded-xl border border-[var(--border-strong)]"
                style={{ backgroundColor: sw.css }}
              />
              <div className="text-xs font-medium text-[var(--ink-secondary)]">{sw.name}</div>
            </div>
          ))}
        </div>

        <div className="space-y-1.5">
          <div className="flex justify-between text-xs text-[var(--ink-muted)]">
            <span>Cool (0% risk)</span>
            <span>OKLCH-interpolated Heat Gradient</span>
            <span>Critical (100% risk)</span>
          </div>
          <div
            className="h-3.5 w-full rounded-full border border-[var(--border-subtle)]"
            style={{ background: 'var(--gradient-heat)' }}
          />
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <RiskHeatBadge score={0.08} showBar />
          <RiskHeatBadge score={0.34} showBar />
          <RiskHeatBadge score={0.62} showBar />
          <RiskHeatBadge score={0.94} showBar />
        </div>
      </Card>

      {/* Interactive Primitives */}
      <div className="grid gap-6 md:grid-cols-2">
        <Card className="space-y-5 p-6">
          <h2 className="text-base font-semibold">Buttons, Progress, Hold &amp; SwapIcon</h2>

          <div className="flex flex-wrap items-center gap-3">
            <Button
              variant="primary"
              pulseKey={pulseKey}
              onClick={() => {
                setSaved((s) => !s);
                setPulseKey((k) => k + 1);
                pushToast(saved ? 'Removed bookmark' : 'Pulse-to-confirm saved', 'hot');
              }}
            >
              <SwapIcon
                icon={saved ? BookmarkCheck : Bookmark}
                iconKey={saved ? 'saved' : 'unsaved'}
                size={16}
              />
              <span>{saved ? 'On Watchlist' : 'Watchlist (Pulse)'}</span>
            </Button>

            <Button progress={progress} onClick={runDemoProgress}>
              <Icon icon={Play} size={16} />
              <span>
                {progress !== null
                  ? `Replaying ${Math.round(progress * 100)}%`
                  : 'Button to Progress'}
              </span>
            </Button>

            <HoldToConfirmButton
              label="Hold to Clear"
              onConfirm={() => pushToast('Hold-to-confirm completed', 'warm')}
            />
          </div>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <span className="text-xs text-[var(--ink-muted)]">
              Matched 1.75 stroke weights (16 / 20 / 24):
            </span>
            <Icon icon={Flame} size={16} className="text-[var(--heat-hot)]" />
            <Icon icon={ShieldAlert} size={20} className="text-[var(--heat-warm)]" />
            <Icon icon={Activity} size={24} className="text-[var(--heat-cool)]" />
          </div>

          <PillGroup
            layoutId="design-pills"
            ariaLabel="Design filter pills"
            value={pill}
            onChange={setPill}
            options={[
              { value: 'all', label: 'All', count: 67504 },
              { value: 'flagged', label: 'Flagged', count: 837 },
              { value: 'illicit', label: 'Labelled illicit', count: 1083 },
            ]}
          />
        </Card>

        <Card className="space-y-5 p-6">
          <h2 className="text-base font-semibold">Rubber-Band Slider, Input &amp; Origin-Aware Menu</h2>

          <Slider
            label="Time Step (drag past 35 or 49 for rubber-band resistance)"
            value={sliderVal}
            min={35}
            max={49}
            step={1}
            heatGradient
            valueLabel={`Step ${sliderVal}`}
            onChange={setSliderVal}
          />

          <Input
            value={search}
            onChange={setSearch}
            showSearchIcon
            placeholder="Search txId (e.g. 72004593)…"
            ariaLabel="Search demo input"
          />

          <div className="flex items-center justify-between pt-1">
            <span className="text-xs text-[var(--ink-secondary)]">
              Origin-aware Popover scales from button centre:
            </span>
            <Popover
              trigger={(props) => (
                <IconButton {...props} label="Open origin-aware actions">
                  <Icon icon={MoreHorizontal} size={20} />
                </IconButton>
              )}
            >
              {(close) => (
                <div className="space-y-1">
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      pushToast('Copied txId to clipboard', 'cool');
                      close();
                    }}
                    className="flex min-h-[40px] w-full items-center gap-2.5 rounded-xl px-3 text-left text-sm hover:bg-[var(--bg-surface-2)] cursor-pointer"
                  >
                    <Icon icon={Copy} size={16} />
                    <span>Copy txId</span>
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      pushToast('Exported transaction JSON', 'neutral');
                      close();
                    }}
                    className="flex min-h-[40px] w-full items-center gap-2.5 rounded-xl px-3 text-left text-sm hover:bg-[var(--bg-surface-2)] cursor-pointer"
                  >
                    <Icon icon={Download} size={16} />
                    <span>Export JSON</span>
                  </button>
                </div>
              )}
            </Popover>
          </div>
        </Card>
      </div>

      {/* Masked Scroller & Skeletons */}
      <div className="grid gap-6 md:grid-cols-2">
        <Card className="p-6">
          <h2 className="mb-3 text-base font-semibold">Masked-Edge Scroller</h2>
          <MaskedScroller maxHeightClass="max-h-52" ariaLabel="Demo masked scroller">
            <div className="space-y-2 pr-1">
              {Array.from({ length: 10 }).map((_, idx) => (
                <div
                  key={idx}
                  className="flex items-center justify-between rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-2)] px-3.5 py-2.5 text-xs tabular-nums"
                >
                  <span className="font-medium">tx #{72004590 + idx}</span>
                  <RiskHeatBadge score={Math.max(0.05, 0.96 - idx * 0.09)} />
                </div>
              ))}
            </div>
          </MaskedScroller>
        </Card>

        <Card className="space-y-3 p-6">
          <h2 className="text-base font-semibold">Skeleton Primitives</h2>
          <Skeleton className="h-6 w-2/3" />
          <Skeleton className="h-4 w-full" />
          <Skeleton className="h-4 w-5/6" />
          <div className="grid grid-cols-3 gap-3 pt-2">
            <Skeleton className="h-16 w-full rounded-xl" />
            <Skeleton className="h-16 w-full rounded-xl" />
            <Skeleton className="h-16 w-full rounded-xl" />
          </div>
        </Card>
      </div>
    </div>
  );
}
