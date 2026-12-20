# ChainWatch — Project Progress

> Read this file and [`docs/decisions.md`](decisions.md) at the start of every session to resume from the exact next step.

## Phase Checklist

- [x] **Phase 0** — Scaffold, tooling, utilities, and git setup
- [ ] **Phase 1** — Real Elliptic data acquisition and EDA *(next)*
- [ ] **Phase 2** — Data pipeline, temporal splits, and graph construction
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

- **Phase 0:** Environment verified — Python 3.12.10, PyTorch `2.14.1+cu126` with CUDA (`NVIDIA GeForce RTX 4050 Laptop GPU`), PyG `2.8.1`, `ruff` clean, `pytest` 5/5 passing.

## Open Issues / Blockers

- Phase 1 requires the real Elliptic Bitcoin dataset CSVs in `data/raw/`.

## Exact Next Step

1. Execute Phase 1 data acquisition protocol (Section 1A–1D): check `data/raw/`, check Kaggle credentials, attempt download or pause with manual download guide.
2. Once verified, build `src/chainwatch/data/loader.py`, run full EDA (`scripts/run_eda.py`), write `data/README.md`, commit and push.
