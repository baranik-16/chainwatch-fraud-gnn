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
- [x] **Phase 8** — SHAP, GNN explainability, and error/cost analysis
- [ ] **Phase 9** — Demo pack export (<50 MB) and FastAPI backend *(next)*
- [ ] **Phase 10** — Frontend design system (OKLCH) and dark mode wipe
- [ ] **Phase 11** — All 7 frontend screens wired to FastAPI
- [ ] **Phase 12** — Motion polish, UX laws audit, accessibility, QA
- [ ] **Phase 13** — Playwright screenshots, README, report, model card, and `v1.0.0` release

## Latest Key Results

- **Phase 7 (`9a1b467`):** `agg` features drift 10× harder than `local` (`PSI 1.12–1.47` vs `0.09–0.27`). Causal online adaptation (`label_delay = 1`) boosts CatBoost PR-AUC from `0.8112` → **`0.9155`** (`sliding_window k=24`) and post-43 PR-AUC **4.0×** (`0.1351` → **`0.5415`**) / post-43 F1 **7.9×** (`0.0410` → **`0.3252`**).
- **Phase 8:** Exact TreeSHAP (`66.74%` local / `33.26%` agg share, pre-vs-post Spearman $\rho = 0.9954$, top `f_local_54`, `f_local_52`); from-scratch `ScratchGCN` gradient + edge-occlusion subgraph explanations (`max |Δlogit| = 2.12`); pre-shutdown F1 **`0.9119`** vs post-shutdown F1 **`0.0309`** (`56.7%` of FNs post-43 with `29.3%` illicit 1-hop neighbours vs `66.8%` licit neighbours on FPs); cost-sensitive thresholds reduce cost up to `17.7%`. Saved `results/explain/*`, 3 figures, and `reports/error_analysis.md`.

## Open Issues / Blockers

- None.

## Exact Next Step

1. Execute Phase 9: build `scripts/export_demo_pack.py` exporting a compact (<50 MB, well under 15 MB!) compressed demo pack into `artifacts/` (test-period risk scores per model, leaderboard + PR/calibration curves, drift tables, top-8 SHAP per node, sampled 1–2 hop ego-subgraphs for investigated/high-risk/representative nodes, model metadata, txId index, plus `artifacts/README.md`); build typed FastAPI service (`api/main.py`, `api/schemas.py`, `api/service.py`) with all endpoints + live `/predict` fallback + CORS + caching; write `tests/test_api.py` and `scripts/dev.ps1`.
