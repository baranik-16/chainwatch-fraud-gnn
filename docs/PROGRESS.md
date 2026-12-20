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
- [x] **Phase 8** — SHAP, GNN explainability, and error/cost analysis (`d9c6566`)
- [x] **Phase 9** — Demo pack export (<50 MB) and FastAPI backend
- [ ] **Phase 10** — Frontend design system (OKLCH) and dark mode wipe *(next)*
- [ ] **Phase 11** — All 7 frontend screens wired to FastAPI
- [ ] **Phase 12** — Motion polish, UX laws audit, accessibility, QA
- [ ] **Phase 13** — Playwright screenshots, README, report, model card, and `v1.0.0` release

## Latest Key Results

- **Phase 8 (`d9c6566`):** Exact TreeSHAP (`66.74%` local / `33.26%` agg, Spearman $\rho = 0.9954$), `ScratchGCN` edge-occlusion subgraphs, pre-shutdown F1 `0.9119` vs post-shutdown `0.0309`, cost-sensitive thresholds (`-17.7%` cost at `1:1`).
- **Phase 9:** Exported self-contained demo pack to `artifacts/` (**3.80 MB** total vs 50 MB cap): 100% of all 67,504 test transactions (11 model scores each), 100% of all 77,512 directed test edges, 18,170 exact per-node top-8 SHAP vectors, PR/calibration/per-step curves, drift & error tables, and `artifacts/README.md`. Built FastAPI service (`api/main.py`, `api/schemas.py`, `api/service.py`) with CORS, caching, pagination, demo-pack-only fallback, and live `/predict`, plus `scripts/dev.ps1` and `tests/test_api.py`.

## Open Issues / Blockers

- None.

## Exact Next Step

1. Execute Phase 10: scaffold `/web` (Vite + React + TypeScript + Tailwind CSS v4 + Motion + lucide-react + Zustand + TanStack Query + d3 + Recharts); implement OKLCH "Risk as Heat" design tokens (warm neutral ramp + cool→warm risk heat + alpha borders + AA contrast), `<Icon />` (stroke 1.75, 16/20/24), `<SwapIcon />`, all primitives (`Button` with button-to-progress, `IconButton`, `Pill`, `Card`, `Input`, `Slider` with rubber-band edges, origin-aware `Popover`, `Toast`, `Skeleton`, `DecodeText`, `MaskReveal`, `MaskedScroller`), mandatory **Dark Mode Wipe** (circular `startViewTransition` from toggle centre + anti-flash inline script), and hidden `/design` showcase route.
