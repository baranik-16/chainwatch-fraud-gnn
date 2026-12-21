# ChainWatch — Project Progress

> Read this file and [`docs/decisions.md`](decisions.md) at the start of every session to resume from the exact next step.

## Phase Checklist

- [x] **Phase 0** — Scaffold, tooling, utilities, and git setup (`36c4771`)
- [x] **Phase 1** — Real Elliptic data acquisition and EDA (`530898e`)
- [x] **Phase 2** — Data pipeline, temporal splits, and graph construction (`b86b8c7`)
- [x] **Phase 3** — Classical ML baselines across 3 feature groups (`ee64b47`)
- [x] **Phase 4** — From-scratch GCN/GAT/GraphSAGE layers + PyG parity tests (`45540bc`)
- [x] **Phase 5** — GNN model zoo, hybrid (GNN+XGB), and temporal model (`d73bc58`)
- [x] **Phase 6** — Optuna tuning, model selection, and ensemble (`ded4071`)
- [x] **Phase 7** — Concept drift diagnosis and adaptation strategies (`9a1b467`)
- [x] **Phase 8** — SHAP, GNN explainability, and error/cost analysis (`d9c6566`)
- [x] **Phase 9** — Demo pack export (<50 MB) and FastAPI backend (`cc6fcb4`)
- [x] **Phase 10** — Frontend design system (OKLCH) and dark mode wipe
- [ ] **Phase 11** — All 7 frontend screens wired to FastAPI *(next)*
- [ ] **Phase 12** — Motion polish, UX laws audit, accessibility, QA
- [ ] **Phase 13** — Playwright screenshots, README, report, model card, and `v1.0.0` release

## Latest Key Results

- **Phase 9 (`cc6fcb4`):** Self-contained **3.80 MB** demo pack in `artifacts/` + typed FastAPI service with all endpoints & demo-pack fallback; 62/62 tests passing.
- **Phase 10:** Scaffolded `/web` (Vite + React 19 + TypeScript + Tailwind CSS v4 + Framer Motion + Zustand + TanStack Query + D3 + Recharts). Built OKLCH "Risk as Heat" token ramp, `in oklch` gradients, alpha-only borders, `<Icon />` (stroke 1.75, 16/20/24), `<SwapIcon />` blurred swaps, `Button` (button-to-progress + pulse-to-confirm), `HoldToConfirmButton`, `IconButton`, sliding `PillGroup`, rubber-band `Slider`, origin-aware `Popover`, `DecodeText`, `MaskReveal`, `MaskedScroller`, `RiskHeatBadge`, mandatory circular View Transition **Dark Mode Wipe** (with inline anti-flash script), and hidden `/design` route.

## Open Issues / Blockers

- None.

## Exact Next Step

1. Execute Phase 11: build typed API client (`web/src/lib/api.ts`), global top navigation bar + origin-aware `?` help menu + mobile bottom tab bar (`>= 44px`), and all 7 screens wired to FastAPI via TanStack Query: Overview, Time-Step Explorer (rubber-band sliders, pill→skeleton→blur handoff, swipe actions, virtualized/masked list), Node Investigator (expand same element, SHAP waterfall, `d3-force` canvas subgraph, Stage the Focus, origin-aware menu), Model Arena (CIs, PR & calibration curves, expanding 2-model comparison), Drift Lab (PSI + shutdown overlay, Replay Timeline button-to-progress), Watchlist (notes, Hold-to-Confirm clear, export), and About/Method.
