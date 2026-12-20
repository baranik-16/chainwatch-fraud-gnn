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
- [x] **Phase 7** — Concept drift diagnosis and adaptation strategies
- [ ] **Phase 8** — SHAP, GNN explainability, and error/cost analysis *(next)*
- [ ] **Phase 9** — Demo pack export (<50 MB) and FastAPI backend
- [ ] **Phase 10** — Frontend design system (OKLCH) and dark mode wipe
- [ ] **Phase 11** — All 7 frontend screens wired to FastAPI
- [ ] **Phase 12** — Motion polish, UX laws audit, accessibility, QA
- [ ] **Phase 13** — Playwright screenshots, README, report, model card, and `v1.0.0` release

## Latest Key Results

- **Phase 6 (`ded4071`):** Overall & Classical winner **CatBoost** (`0.8161` PR-AUC, `0.8229` F1, `0.0189` ECE, `p < 0.001` vs #2/#3); #2 **Diverse Ensemble** (`0.8061`, best ECE `0.0179`); Best Hybrid **SAGE+XGB** (`0.7917`, Precision `0.9622`); Best Pure From-Scratch GNN **ScratchGCN** (`0.7240`, F1 `0.7209`).
- **Phase 7 (Concept Drift & Adaptation, `label_delay = 1`):**
  - Diagnosed 10× higher covariate shift in aggregated neighbour features (`PSI 1.12–1.47`) vs local features (`PSI 0.09–0.27`), coupled with illicit label-prior collapse (`11.58%` train → `0.28%` at step 46).
  - Online adaptation recovers dramatic performance: `static_1_34` (`0.8112` PR-AUC, `0.1351` post-43 PR-AUC, `0.0410` post-43 F1) → `expanding_periodic` (4 retrains: `0.8825` / `0.4614`) → `sliding_window k=24` (**`0.9155`** overall PR-AUC) → `expanding_every_step` (**`0.8687`** overall F1, **`0.5415`** post-43 PR-AUC) → `recency_weighted` (**`0.3252`** post-43 F1, 7.9× recovery).
  - Saved `results/drift/*`, `results/figures/drift_diagnosis.png`, `results/figures/drift_adaptation.png`, and `reports/drift_analysis.md`.

## Open Issues / Blockers

- None.

## Exact Next Step

1. Execute Phase 8: Tree SHAP on winning CatBoost (`checkpoints/catboost_seed42.joblib`) — global importance, local vs agg share, pre- vs post-shutdown stability; GNN gradient/edge attribution explanations on representative illicit TPs & FPs rendered as subgraphs; full error analysis (pre/post-shutdown confusion matrices, FP/FN structural profile, threshold sweep, cost-sensitive analysis across `1:1`, `5:1`, `10:1`, `25:1`), and write `reports/error_analysis.md`.
