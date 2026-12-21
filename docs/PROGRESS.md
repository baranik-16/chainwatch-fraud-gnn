# ChainWatch — Project Progress

> All 14 planned phases (Phases 0–13) are complete, verified, and released as `v1.0.0`.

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
- [x] **Phase 12** — Motion polish, UX laws audit, accessibility, QA (`b87da17`)
- [x] **Phase 13** — Playwright screenshots, GIFs, README, report, model card, and `v1.0.0` release

## Final Release Highlights (`v1.0.0`)

- **Real Elliptic Data:** 203,769 nodes, 234,355 directed edges, 49 disjoint snapshots (`0` cross-timestep edges).
- **Best Overall & Classical Model:** Tuned **CatBoost** — Test PR-AUC **`0.8161`** [0.795, 0.835], Illicit F1 **`0.8229`**, MCC `0.8199`, ECE `0.0189` (`p < 0.001` vs #2/#3).
- **Best Hybrid Model:** **Hybrid (`ScratchGraphSAGE + XGBoost`)** — PR-AUC **`0.7917`**, Precision **`96.2%`**, ECE `0.0185`.
- **Best Pure From-Scratch GNN:** **ScratchGCN** (zero PyG imports; 33/33 PyG parity + `gradcheck` tests) — PR-AUC **`0.7240`**, F1 **`0.7209`**.
- **Drift Adaptation (`label_delay = 1`):** `sliding_window (k=24)` reaches **`0.9155`** PR-AUC; `expanding_every_step` recovers **4.0×** post-43 PR-AUC (`0.1351 → 0.5415`); `recency_weighted` recovers **7.9×** post-43 F1 (`0.0410 → 0.3252`).
- **Product & Demo Pack:** 3.80 MB self-contained demo pack in `artifacts/`, typed FastAPI backend, React + Tailwind v4 OKLCH "Risk as Heat" web app with all required motion techniques, 21 desktop/mobile PNGs + 2 animated GIFs in `docs/screenshots/`, `README.md`, `reports/REPORT.md`, `reports/MODEL_CARD.md`, and `scripts/reproduce_all.ps1`.
- **Verification:** `ruff` clean, `pytest` 62/62 passing, `npm run lint` + `npm run build` clean, Playwright E2E QA green (`0` console errors, `0px` overflow at `360px`/`768px`/`1440px`).
- **Live Vercel Production Deployment:** https://chainwatch-fraud-gnn.vercel.app/ (Vercel Services Beta: `web/` Vite React SPA + `api/` FastAPI demo-pack backend; all endpoints verified HTTP 200).
