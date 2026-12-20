# ChainWatch — Project Progress

> Read this file and [`docs/decisions.md`](decisions.md) at the start of every session to resume from the exact next step.

## Phase Checklist

- [x] **Phase 0** — Scaffold, tooling, utilities, and git setup (`36c4771`)
- [x] **Phase 1** — Real Elliptic data acquisition and EDA (`530898e`)
- [x] **Phase 2** — Data pipeline, temporal splits, and graph construction (`b86b8c7`)
- [x] **Phase 3** — Classical ML baselines across 3 feature groups
- [ ] **Phase 4** — From-scratch GCN/GAT/GraphSAGE layers + PyG parity tests *(next)*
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
- **Phase 2 (`b86b8c7`):** Cached `data/processed/elliptic_processed.npz`, temporal splitters, train-only scaler, directed/undirected graph builder, 14/14 pytest passing.
- **Phase 3:** 5-seed classical baseline matrix across `local`, `agg`, `full` + degree heuristic + SMOTE/unweighted/class_weight ablation logged to MLflow (`mlruns/mlflow.db`, git-ignored). Top test (`35–49`) baselines on `full`: **CatBoost** PR-AUC `0.8110 ± 0.0009` (F1 `0.7774`), **LightGBM** PR-AUC `0.8062 ± 0.0013` (F1 `0.7895`), **XGBoost** PR-AUC `0.7997 ± 0.0016` (F1 `0.7800`; with SMOTE `0.8174 ± 0.0053`), **Random Forest** PR-AUC `0.7961 ± 0.0014` (**F1 `0.8235 ± 0.0018`**), **MLP** PR-AUC `0.6340`, **LR** PR-AUC `0.2689`, **Degree Heuristic** PR-AUC `0.0907`.

## Open Issues / Blockers

- None.

## Exact Next Step

1. Execute Phase 4: implement pure-PyTorch `GCNLayer`, `GATLayer`, and `SAGELayer` (zero PyG imports inside model code) + configurable `ScratchGCN`, `ScratchGAT`, `ScratchGraphSAGE` models; write numerical PyG parity tests (`atol=1e-5` on random & real Elliptic subgraphs), `float64` `gradcheck`, edge-case tests (isolated nodes, self-loops, duplicate edges), and `docs/layer_maths.md`.
