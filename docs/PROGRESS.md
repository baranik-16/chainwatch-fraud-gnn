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
- [x] **Phase 10** — Frontend design system (OKLCH) and dark mode wipe (`c364550`)
- [x] **Phase 11** — All 7 frontend screens wired to FastAPI
- [ ] **Phase 12** — Motion polish, UX laws audit, accessibility, QA *(next)*
- [ ] **Phase 13** — Playwright screenshots, README, report, model card, and `v1.0.0` release

## Latest Key Results

- **Phase 10 (`c364550`):** OKLCH "Risk as Heat" design tokens, 16 UI primitives, mandatory circular Dark Mode Wipe, and `/design` showcase.
- **Phase 11:** All 7 screens implemented and wired to FastAPI via TanStack Query (`Overview`, `Time-Step Explorer`, inline expanding `Node Investigator` with HiDPI `d3-force` canvas subgraph + Stage-the-Focus, `Model Arena` with CIs/PR/calibration/2-model comparison, `Drift Lab` with button-to-progress timeline replay, `Watchlist` with `localStorage` persistence + Hold-to-Confirm clear + swipe actions, `About/Method`). `eslint` + `tsc` + `vite build` green.

## Open Issues / Blockers

- None.

## Exact Next Step

1. Execute Phase 12: motion polish & accessibility audit (keyboard navigation, ARIA, reduced motion, contrast, 360px/768px/1280px+ responsive QA against live FastAPI + Vite via Playwright), verify zero console errors, and write `docs/ux_decisions.md` mapping every required technique (`technique -> where used -> why`).
