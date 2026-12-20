# ChainWatch — Project Progress

> Read this file and [`docs/decisions.md`](decisions.md) at the start of every session to resume from the exact next step.

## Phase Checklist

- [x] **Phase 0** — Scaffold, tooling, utilities, and git setup (`36c4771`)
- [x] **Phase 1** — Real Elliptic data acquisition and EDA (`530898e`)
- [x] **Phase 2** — Data pipeline, temporal splits, and graph construction
- [ ] **Phase 3** — Classical ML baselines across 3 feature groups *(next)*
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
- **Phase 1 (`530898e`):** Real Elliptic dataset verified: **203,769** nodes, **234,355** edges, **49** steps, **4,545** illicit / **42,019** licit / **157,205** unknown, **0** cross-timestep edges, 6 EDA plots + `results/eda/summary.json`.
- **Phase 2:** Cached `data/processed/elliptic_processed.npz` (git-ignored). Feature shapes: `local=(203769, 93)`, `agg=(203769, 72)`, `full=(203769, 165)`. Splits: tuning `1–29` (26,381 labelled / 2,871 illicit) vs `30–34` (3,513 / 591); primary `1–34` (29,894 / 3,462) vs `35–49` (16,670 / 1,083); rolling expanding & sliding splitters (`label_delay >= 1`). `ruff` clean, `pytest` 14/14 passing (including leakage & train-only scaler isolation tests).

## Open Issues / Blockers

- None.

## Exact Next Step

1. Execute Phase 3: implement unified metrics (`src/chainwatch/training/metrics.py`), MLflow tracker (`tracking.py`), classical ML baselines (LR, RF, XGBoost, LightGBM, CatBoost, PyTorch MLP, naive degree heuristic) across `local`, `agg`, and `full` feature groups + resampling ablation. Save `results/baselines.csv`, chart, and written interpretation.
