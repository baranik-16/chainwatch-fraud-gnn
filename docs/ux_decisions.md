# ChainWatch — UX & Motion Design Decisions

Every interaction technique in ChainWatch serves the **"Risk as Heat"** product model: continuous OKLCH temperature encodes predicted illicit risk while purposeful motion keeps investigators oriented across 67,504 transactions without separate jarring modals.

---

## 1. Interaction & Visual Technique Mapping

| Technique | Where Used | Why |
| --- | --- | --- |
| **DARK MODE WIPE (Mandatory)** | Top bar `ThemeToggleButton` (`useThemeWipe.ts` + inline anti-flash script in `index.html`) | Uses `document.startViewTransition` with a circular `clip-path` expanding from the toggle button's exact centre to the farthest viewport corner (`650ms cubic-bezier(0.4,0,0.2,1)`). Creates clear spatial continuity across light/dark shifts, persists in `localStorage`, prevents FOUC on reload, and degrades cleanly to a `150ms` fade under `prefers-reduced-motion` or unsupported browsers. |
| **OKLCH Colours & `in oklch` Gradients** | `web/src/styles/tokens.css`, `riskHeat.ts`, heat bars, sliders, canvas nodes | Perceptually uniform lightness across hues ensures cool low-risk teal, warm amber, and coral-red illicit tones maintain WCAG AA contrast in both warm parchment light mode and warm obsidian dark mode, without muddy grey midpoints in gradients. |
| **Alpha Borders** | All cards, inputs, focus rings (`--border-subtle`, `--border-strong`, `--ring-focus`), luminous dark inner border | Translucent OKLCH alpha borders adapt effortlessly to layered surfaces without harsh solid grey hairlines. |
| **One Italic Word in Headline** | Overview (*"Which transactions deserve your _scrutiny_ today?"*) and every screen heading (`Explorer`, `Arena`, `Lab`, `Watchlist`, `honest`) | Pairing `Inter` sans with a single italic `Instrument Serif` focal word creates editorial hierarchy and draws immediate eye fixation to the domain concept. |
| **Text Decode** | Overview headline, big KPI stats strip, and screen titles (`DecodeText.tsx`) | Left-to-right `requestAnimationFrame` hex/glyph resolution (`~780ms`) inside a fixed inline container signals forensic ledger analysis without layout shift, preserving exact `aria-label` text and resolving instantly under reduced motion. |
| **Pulse to Confirm** | Adding to Watchlist (row quick action, swipe right, Investigator button), completing Drift Lab replay, completing Live Inference (`Button.tsx`, `SwipeableTxRow.tsx`) | Lightweight `420ms` expanding OKLCH ring confirms state persistence in place without blocking workflow with modal alerts. |
| **Hold to Confirm** | "Hold to Clear All" on Watchlist (`HoldToConfirmButton.tsx`) | Prevents accidental deletion of an analyst's curated investigation queue; releasing early springs back safely. Works via pointer, touch, and keyboard (`Space`/`Enter`). |
| **Expand the Same Element** | Transaction row → inline `NodeInvestigatorInline` (`SwipeableTxRow.tsx`) and Model Arena 2-model head-to-head card | Shared Framer Motion `layout` expansion preserves list scroll context rather than hiding surrounding risk scores behind a detached modal. |
| **Stage the Focus** | "Investigate" toggle inside `NodeInvestigatorInline` (`investigateFocusMode`) | Dims and blurs the header, nav, and surrounding chrome (`backdrop-blur-md`) while elevating the force-directed 1–2 hop canvas subgraph & TreeSHAP panel to full cognitive focus; exits cleanly on `Escape` or backdrop click. |
| **Crossfade Icons with Blur (`<SwapIcon />`)** | Theme toggle (Sun/Moon), Watchlist toggle (Bookmark/BookmarkCheck), Expand chevron, Focus toggle, Drift Replay (Play/Pause), Hold-to-Confirm (Trash/Check), Arena compare toggle | Unified `220ms` crossfade (`opacity 0→1`, `scale 0.85→1`, `blur(6px)→0`) communicates state transitions crisply without harsh instant icon pops. |
| **Matched Icon Weights (`<Icon />`)** | Every icon app-wide (`strokeWidth={1.75}`, strict sizes `16 | 20 | 24`) | Enforces visual rhythm and consistent stroke density across dense tables, pills, and mobile navigation. |
| **Rubber Band Past the Edge** | Time-step & threshold `<Slider />`, `<SwipeableTxRow />` drag constraints, and `<MaskedScroller />` wheel overscroll boundaries | Tactile elastic resistance past min/max bounds with spring return communicates real boundary limits gracefully. |
| **Reveal with Masks (`<MaskReveal />`)** | Screen headings, Overview stat cards, Leaderboard preview | `clip-path: inset(...)` reveal (`360ms`) introduces structured blocks cleanly without bouncing layout geometry. |
| **Masked Edges (`<MaskedScroller />`)** | Explorer virtualized transaction list, Model Arena leaderboard table, Watchlist queue, `/design` preview | CSS `mask-image` top/bottom fades afford scrollability cleanly without visual scrollbar clutter. |
| **Tap Pill → Skeleton → Handoff** | Explorer filter pills (`All / Flagged / Labelled illicit / Missed / False alarms`) | Sliding `layoutId` indicator reacts immediately (`<100ms`), flashes a crisp `165ms` skeleton grid during query transition, and crossfades with `blur(5px)→0` into filtered rows (`<390ms` total). |
| **Button to Progress** | "Replay drift timeline" (Drift Lab) and "Run Live Inference" (Overview) | The button itself fills left-to-right with OKLCH progress, keeping visual attention anchored to the clicked control instead of spawning detached spinners. |
| **Origin-Aware Menu (`<Popover />`)** | Top bar `?` Help popover and Node Investigator `⋯` actions menu (Copy `txId`, Export JSON, Watchlist) | Computes exact `transform-origin` from the trigger's viewport rect so menus scale organically out of the clicked button. |
| **Swipe Actions** | Explorer transaction rows (swipe right = Watchlist; swipe left = Mark reviewed / Dismiss) and Watchlist cards (swipe left = Remove) | Fast mobile & trackpad triage gestures with spring reset and keyboard/click fallbacks for full desktop accessibility. |

---

## 2. UX Laws, Performance & Accessibility Audit

- **Fitts's Law:** All primary buttons, icon buttons (`44×44px`), inputs (`min-h-[44px]`), sliders (`h-11` hit area), and mobile bottom navigation tabs (`48px` height within thumb reach) meet or exceed the `44px` minimum touch target standard.
- **Hick's Law:** Overview restricts hero calls-to-action to **3 primary paths** (`Explore Time Steps`, `Compare 11 Models`, `Inspect Drift Lab`). Progressive disclosure keeps raw 11-model votes, TreeSHAP bars, and 2-hop ego-subgraphs tucked inside the expandable row until requested.
- **Doherty Threshold:** Immediate visual response `<100ms` (sliding pill indicators, press spring `scale: 0.97`, instant threshold sliders); full pill→skeleton→handoff transitions complete in `<390ms`; FastAPI serves pre-indexed Parquet slices in `<5ms`.
- **Virtualization & Bundle Splitting:** Explorer virtualizes 150-row pages via `@tanstack/react-virtual` (`measureElement`) over the 67,504-transaction dataset; routes are lazy-loaded via `React.lazy` and vendor bundles split into separate React, Motion, Recharts, and D3 chunks.
- **Accessibility & Reduced Motion:** Global `MotionConfig reducedMotion="user"` plus `useReducedMotion()` bypasses text-decode scrambling, blur swaps, rubber-band offsets, and circular view transitions (`150ms` fallback fade). Full keyboard navigation (`Tab`, `Escape` to exit popovers & Stage-the-Focus, `Space`/`Enter` on Hold-to-Confirm, `Arrow` keys on native range overlays), `Skip to main content` link, semantic landmarks, tabular numerals (`tabular-nums`), and WCAG AA contrast verified across both themes.
