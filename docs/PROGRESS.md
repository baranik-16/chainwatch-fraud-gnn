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
- [x] **Phase 11** — All 7 frontend screens wired to FastAPI (`37d5e5e`)
- [x] **Phase 12** — Motion polish, UX laws audit, accessibility, QA
- [ ] **Phase 13** — Playwright screenshots, README, report, model card, and `v1.0.0` release *(next)*

## Latest Key Results

- **Phase 11 (`37d5e5e`):** All 7 frontend screens wired live to FastAPI.
- **Phase 12:** Added Vite `manualChunks` + `React.lazy` code splitting (`index.js` 79 kB gzipped), `@tanstack/react-virtual` list virtualization in Explorer, self-hosted `@fontsource/inter` & `@fontsource/instrument-serif`, `Skip to main content` landmark, dynamic document titles, and full `docs/ux_decisions.md`. Automated Playwright E2E QA (`scripts/qa_e2e.mjs`) passed across all 7 screens + `/design` with **0 console errors**, **0 page errors**, **0px overflow** at `360px` & `768px`, and verified Dark Mode Wipe reload persistence, live `/predict`, Canvas subgraph, Stage-the-Focus, and Drift Replay.

## Open Issues / Blockers

- None.

## Exact Next Step

1. Execute Phase 13 (Final Release):
   - Write & run `scripts/capture_screenshots.mjs` (Playwright) capturing desktop (`1440×900`, light + dark) and mobile (`390×844`) PNGs for every screen & interactive state (Investigator with Stage-the-Focus subgraph, threshold explorer, model arena comparison, drift lab mid-replay, mid-transition Dark Mode Wipe) + two animated frame-sequence GIFs (`dark_mode_wipe.gif` and `node_investigation_flow.gif`) into `docs/screenshots/`.
   - Write professional recruiter-and-engineer `README.md` with badges, hero screenshot, generated results table from `results/`, side-by-side light/dark HTML tour, Mermaid architecture diagram, methodology, setup, ethics, and citations.
   - Write `reports/REPORT.md`, `reports/MODEL_CARD.md`, and `scripts/reproduce_all.ps1` (with `-Quick` option).
   - Run final `ruff`, `pytest`, `npm run lint`, `npm run build`, commit, push, and tag `v1.0.0`.
