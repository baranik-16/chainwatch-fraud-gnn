# ChainWatch — Project Progress

> Read this file and [`docs/decisions.md`](decisions.md) at the start of every session to resume from the exact next step.

## Phase Checklist

- [x] **Phase 0** — Scaffold, tooling, utilities, and git setup (`36c4771`)
- [x] **Phase 1** — Real Elliptic data acquisition and EDA
- [ ] **Phase 2** — Data pipeline, temporal splits, and graph construction *(next)*
- [ ] **Phase 3** — Classical ML baselines across 3 feature groups
- [ ] **Phase 4** — From-scratch GCN/GAT/GraphSAGE layers + PyG parity tests
- [ ] **Phase 5** — GNN model zoo, hybrid (GNN+XGB), and temporal model
- [ ] **Phase 6** — Optuna tuning, model selection, and ensemble
- [ ] **Phase 7** — Concept drift diagnosis and adaptation strategies
- [ ] **Phase 8** — SHAP, GNN explainability, and error/cost analysis
- [ ] **Phase 9** — Demo pack export (<50 MB) and FastAPI backend
- [ ] **Phase 10** — Frontend design system (OKLCH) and dark mode wipe
- [ ] **Phase 11** — All 7 frontend screens wired to FastAPI
- [ ] **Phase 12** — Motion polish, UX laws audit, accessibility, QA
- [ ] **Phase 13** — Playwright screenshots, README, report, model card, and `v1.0.0` release

## Latest Key Results

- **Phase 0 (`36c4771`):** Python 3.12.10, PyTorch `2.14.1+cu126` (CUDA RTX 4050), PyG `2.8.1`, `ruff` clean, `pytest` 5/5 passing.
- **Phase 1:** Real Elliptic dataset acquired via `kagglehub` (`data/raw/`, git-ignored) and verified: **203,769** nodes, **234,355** directed edges, **49** time steps (`1..49`), **93** local + **72** aggregated features, **4,545** illicit (2.23% all / 9.76% labelled), **42,019** licit (20.62%), **157,205** unknown (77.15%), **0** cross-timestep edges, **49** weakly connected components (1 per step). 6 EDA figures and `results/eda/summary.json` generated; `data/README.md` written.

## Open Issues / Blockers

- None.

## Exact Next Step

1. Build Phase 2: processed cache (`data/processed/`), temporal splitters (`1–29/30–34`, `1–34/35–49`, rolling-window), feature group selectors (`local`, `agg`, `full`), train-only scaler, graph builder (directed/undirected, self-loops, time-step filtering), and full leakage/validity unit tests.
