# ChainWatch — Project Progress

> Read this file and [`docs/decisions.md`](decisions.md) at the start of every session to resume from the exact next step.

## Phase Checklist

- [x] **Phase 0** — Scaffold, tooling, utilities, and git setup (`36c4771`)
- [x] **Phase 1** — Real Elliptic data acquisition and EDA (`530898e`)
- [x] **Phase 2** — Data pipeline, temporal splits, and graph construction (`b86b8c7`)
- [x] **Phase 3** — Classical ML baselines across 3 feature groups (`ee64b47`)
- [x] **Phase 4** — From-scratch GCN/GAT/GraphSAGE layers + PyG parity tests (`45540bc`)
- [x] **Phase 5** — GNN model zoo, hybrid (GNN+XGB), and temporal model
- [ ] **Phase 6** — Optuna tuning, model selection, and ensemble *(next)*
- [ ] **Phase 7** — Concept drift diagnosis and adaptation strategies
- [ ] **Phase 8** — SHAP, GNN explainability, and error/cost analysis
- [ ] **Phase 9** — Demo pack export (<50 MB) and FastAPI backend
- [ ] **Phase 10** — Frontend design system (OKLCH) and dark mode wipe
- [ ] **Phase 11** — All 7 frontend screens wired to FastAPI
- [ ] **Phase 12** — Motion polish, UX laws audit, accessibility, QA
- [ ] **Phase 13** — Playwright screenshots, README, report, model card, and `v1.0.0` release

## Latest Key Results

- **Phase 3 (`ee64b47`):** Top classical baselines (`full`, test `35–49`): **CatBoost** PR-AUC `0.8110 ± 0.0009` (F1 `0.7774`), **LightGBM** `0.8062` (F1 `0.7895`), **XGBoost** `0.7997` (SMOTE `0.8174`), **Random Forest** `0.7961` (**F1 `0.8235`**), **MLP** `0.6340`.
- **Phase 4 (`45540bc`):** Pure-PyTorch `GCNLayer`, `GATLayer`, `SAGELayer` verified with 33/33 PyG parity (`atol=1e-5`) & `float64` `gradcheck` tests.
- **Phase 5:** 18 variants × 5 seeds trained on CUDA RTX 4050. Empirical parity confirmed between from-scratch and PyG refs across GCN, GAT, and GraphSAGE. Key findings:
  - On `local`-only features (93), `ScratchGraphSAGE` (`0.6759 ± 0.0141`) and `ScratchGAT` (`0.6642 ± 0.0059`) beat tabular `MLP` (`0.5826`) by `+0.093` PR-AUC, proving message passing extracts genuine neighbourhood signal.
  - On `full` features (165), double-aggregation causes GNNs (`0.48–0.63`) to trail GBDTs (`0.796–0.811`), and depth hurts monotonically (`L1=0.5831 > L2=0.5022 > L3=0.4819`).
  - `HybridGNNXGBoost` reaches `0.7650 ± 0.0033` PR-AUC on `local` (`0.7113` on `full`).
  - `EvolveGCNGRU` reaches `0.5845 ± 0.0536` PR-AUC (honest negative vs static `ScratchGCN` `0.6226` due to unseen step-43 exogenous shock).
  - Full analysis in `reports/gnn_analysis.md`; curves & comparison chart in `results/figures/`.

## Open Issues / Blockers

- None.

## Exact Next Step

1. Execute Phase 6: Optuna TPE + MedianPruner hyperparameter tuning (`sqlite:///optuna_studies.db`, git-ignored) across RF, XGBoost, LightGBM, CatBoost, MLP, ScratchGCN, ScratchGAT, ScratchGraphSAGE, Hybrid, and Temporal EvolveGCN-GRU (optimizing validation PR-AUC on `30–34`); retrain winners on `1–34` across 5 seeds, build validation-fit ensemble of top diverse models, compute 95% bootstrap CIs, ECE + reliability curves, paired statistical tests, latency benchmarks, and write `reports/model_selection.md`.
