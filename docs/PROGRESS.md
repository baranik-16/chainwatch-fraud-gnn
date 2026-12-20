# ChainWatch — Project Progress

> Read this file and [`docs/decisions.md`](decisions.md) at the start of every session to resume from the exact next step.

## Phase Checklist

- [x] **Phase 0** — Scaffold, tooling, utilities, and git setup (`36c4771`)
- [x] **Phase 1** — Real Elliptic data acquisition and EDA (`530898e`)
- [x] **Phase 2** — Data pipeline, temporal splits, and graph construction (`b86b8c7`)
- [x] **Phase 3** — Classical ML baselines across 3 feature groups (`ee64b47`)
- [x] **Phase 4** — From-scratch GCN/GAT/GraphSAGE layers + PyG parity tests
- [ ] **Phase 5** — GNN model zoo, hybrid (GNN+XGB), and temporal model *(next)*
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
- **Phase 3 (`ee64b47`):** Top classical baselines on test (`35–49`, `full`): **CatBoost** PR-AUC `0.8110 ± 0.0009` (F1 `0.7774`), **LightGBM** `0.8062` (F1 `0.7895`), **XGBoost** `0.7997` (SMOTE `0.8174`), **Random Forest** `0.7961` (**F1 `0.8235`**), **MLP** `0.6340`, **LR** `0.2689`, **Degree Heuristic** `0.0907`.
- **Phase 4:** Pure-PyTorch `GCNLayer`, `GATLayer` (scatter-max stable edge softmax), `SAGELayer` + `ScratchGCN`/`ScratchGAT`/`ScratchGraphSAGE` implemented with **0 PyG imports** (verified by AST test). **33/33** parity & gradcheck tests passing (`atol=1e-5` vs PyG across random graphs, real Elliptic step-1 subgraph, isolated nodes, self-loops, duplicate edges + `float64` `gradcheck`). Derivations documented in `docs/layer_maths.md`.

## Open Issues / Blockers

- None.

## Exact Next Step

1. Execute Phase 5: build GNN training loop (`src/chainwatch/training/gnn_trainer.py`), PyG reference wrappers (`src/chainwatch/models/gnn_pyg.py`), Hybrid GNN+XGBoost (`src/chainwatch/models/hybrid.py`), and EvolveGCN-GRU temporal model (`src/chainwatch/models/temporal.py`); run 5-seed GNN zoo + ablations (`local` vs `full`, 1–3 layers, directed vs undirected, residual, raw_skip) on RTX 4050 CUDA; save `results/gnn_zoo.csv`, training curves, and honest written analysis.
