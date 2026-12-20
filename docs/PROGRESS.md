# ChainWatch — Project Progress

> Read this file and [`docs/decisions.md`](decisions.md) at the start of every session to resume from the exact next step.

## Phase Checklist

- [x] **Phase 0** — Scaffold, tooling, utilities, and git setup (`36c4771`)
- [x] **Phase 1** — Real Elliptic data acquisition and EDA (`530898e`)
- [x] **Phase 2** — Data pipeline, temporal splits, and graph construction (`b86b8c7`)
- [x] **Phase 3** — Classical ML baselines across 3 feature groups (`ee64b47`)
- [x] **Phase 4** — From-scratch GCN/GAT/GraphSAGE layers + PyG parity tests (`45540bc`)
- [x] **Phase 5** — GNN model zoo, hybrid (GNN+XGB), and temporal model (`d73bc58`)
- [x] **Phase 6** — Optuna tuning, model selection, and ensemble
- [ ] **Phase 7** — Concept drift diagnosis and adaptation strategies *(next)*
- [ ] **Phase 8** — SHAP, GNN explainability, and error/cost analysis
- [ ] **Phase 9** — Demo pack export (<50 MB) and FastAPI backend
- [ ] **Phase 10** — Frontend design system (OKLCH) and dark mode wipe
- [ ] **Phase 11** — All 7 frontend screens wired to FastAPI
- [ ] **Phase 12** — Motion polish, UX laws audit, accessibility, QA
- [ ] **Phase 13** — Playwright screenshots, README, report, model card, and `v1.0.0` release

## Latest Key Results

- **Phase 6 (Optuna 30 trials × 10 models + 5-seed final evaluation):**
  - **Overall & Classical Winner:** **CatBoost** — Test PR-AUC **`0.8161`** [0.7954, 0.8354], Illicit F1 **`0.8229`** [0.8033, 0.8408], MCC `0.8199`, ECE `0.0189`, `6.4 ms/10k` (`p < 0.001` vs #2 and #3).
  - **#2 Validation-Fit Diverse Ensemble:** PR-AUC `0.8061`, F1 `0.8057`, **best ECE `0.0179`**.
  - **#3 LightGBM:** PR-AUC `0.8046`, F1 `0.8030`. **#4 XGBoost:** `0.8020`. **#5 Random Forest:** `0.7990` (F1 `0.8158`).
  - **Best Hybrid:** **Hybrid (`ScratchSAGE + XGB`)** — PR-AUC **`0.7917`**, F1 `0.7978`, Precision `0.9622`, ECE `0.0185`.
  - **Best Pure From-Scratch GNN:** **ScratchGCN** — PR-AUC **`0.7240`** (+0.101 over untuned!), F1 `0.7209` (`ScratchGAT` `0.7114`, `ScratchGraphSAGE` `0.6686` — all beating tuned `MLP` `0.6487`).
  - **Temporal `EvolveGCN-GRU`:** PR-AUC `0.5955` overall, highest post-shutdown (`43–49`) mean PR-AUC `0.1960`.
  - Saved `results/leaderboard.csv`, `results/leaderboard_details.json`, `results/statistical_tests.json`, `results/tuning/*`, `results/figures/leaderboard_final.png`, `results/figures/calibration_pr_curves.png`, and `reports/model_selection.md`.

## Open Issues / Blockers

- None.

## Exact Next Step

1. Execute Phase 7: diagnose the late-period collapse (`t >= 43`) via per-step F1/PR-AUC/recall, PSI & KS per feature group (`local` vs `agg`), label-prior drift, and GNN embedding drift; implement & compare static vs 4 adaptation strategies (expanding-window periodic, sliding-window tuned `k`, exponential recency-weighted, and PSI drift-triggered retraining) strictly respecting `label_delay = 1`; save `results/drift/*`, figures, and written drift report.
