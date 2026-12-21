# ChainWatch — Technical Research Report

**Title:** Graph Machine Learning vs. Gradient-Boosted Decision Trees for Illicit Bitcoin Transaction Detection Under Exogenous Concept Drift  
**Dataset:** Elliptic Bitcoin Transaction Dataset (`ellipticco/elliptic-data-set`, 203,769 nodes, 234,355 directed edges, 49 temporal snapshots)  
**Repository:** https://github.com/baranik-16/chainwatch-fraud-gnn  

---

## Executive Summary

Detecting illicit cryptocurrency flows is a high-stakes, severely imbalanced, and non-stationary graph learning problem. ChainWatch executes a rigorous, leakage-free empirical study on the **real Elliptic Bitcoin dataset**, implementing **GCN, GAT, and GraphSAGE layers from scratch in pure PyTorch** (numerically validated to `atol=1e-5` against PyTorch Geometric and `float64` `gradcheck`), benchmarking **11 tuned model families** under an equal Optuna search budget, diagnosing the **step-43 dark-market shutdown collapse**, and surfacing all predictions and explanations through a FastAPI + React OKLCH web application.

**Headline Findings (100% from saved experimental outputs in `results/`):**
1. **GBDTs outperform pure GNNs on full 165-feature Elliptic:** Optuna-tuned **CatBoost** wins overall with **0.8161 Test PR-AUC** (`95% CI [0.7954, 0.8354]`), **0.8229 Illicit F1**, **0.8199 MCC**, and **0.0189 ECE** (`p < 0.001` vs #2 and #3 on paired bootstrap).
2. **Graph message passing genuinely helps when raw aggregated features are withheld:** On the 93 `local`-only features, from-scratch `ScratchGraphSAGE` (`0.6759`) and `ScratchGAT` (`0.6642`) outperform a tabular PyTorch MLP (`0.5826`) by **`+0.093` PR-AUC**; after equal-budget Optuna tuning, all three pure from-scratch GNNs (`ScratchGCN` `0.7240`, `ScratchGAT` `0.7114`, `ScratchGraphSAGE` `0.6686`) beat tuned tabular `MLP` (`0.6487`), while **`Hybrid (ScratchSAGE + XGBoost)`** reaches **`0.7917` PR-AUC** and the **highest precision (`96.2%`)** of all 11 models.
3. **Why static models collapse at step 43 — and why aggregated features hurt GNNs:** In the post-shutdown regime (`43–49`), illicit prevalence plunges from `11.58%` (train) to `0.28%` (step 46), and **aggregated neighbour features drift ~10× harder than local features** (`PSI 1.12–1.47` vs `0.09–0.27`; 11 of the top 12 drifted features are `agg`). Static CatBoost F1 collapses from **`0.9119`** (`35–42`) to **`0.0309`** (`43–49`).
4. **Causal online adaptation (`label_delay = 1`) recovers 4.0× post-shutdown PR-AUC:** Retraining strictly on past labels (`<= t-1`) lifts overall CatBoost PR-AUC from `0.8112` → **`0.9155`** (`sliding_window k=24`), post-43 PR-AUC from `0.1351` → **`0.5415`** (`expanding_every_step`), and post-43 F1 from `0.0410` → **`0.3252`** (`recency_weighted`, **7.9× recovery**). Even **4 periodic retrains** (`expanding_periodic`) capture 70% of the PR-AUC gain (`0.8825`) at 5.6× static compute.
5. **Explainability & structural error discovery:** TreeSHAP attributes `66.74%` of CatBoost's decisions to local features (`f_local_54`, `f_local_52`, `f_local_60`) and `33.26%` to aggregated features. Crucially, **missed illicit transactions (`FN`) sit adjacent to `29.32%` illicit 1-hop neighbours** (46× higher than `TN` at `0.64%`), whereas **False Positives (`FP`) are surrounded by `66.82%` licit neighbours** — proving interactive 1–2 hop subgraph inspection adds immediate triage value.

---

## 1. Data Verification & Exploratory Analysis

Verified directly from `data/raw/` (`results/eda/summary.json`, `results/eda/01..06*.png`):
- **Nodes & Edges:** **203,769** transactions, **234,355** directed payment-flow edges, **49** ~2-week snapshots (`1..49`), **0** missing values, **0** self-loops, **0** duplicate edges, and **0 cross-timestep edges** (each snapshot is a single weakly connected component).
- **Labels:** **4,545 illicit** (2.23% of all / 9.76% of labelled), **42,019 licit** (20.62%), **157,205 unknown** (77.15% — retained in message-passing graphs while masked out of supervised losses and metrics).
- **Features:** 93 local transaction features (`f_local_0..92`) + 72 pre-computed 1-hop neighbour aggregates (`f_agg_0..71`). `time_step` is strictly excluded from model input features (`docs/decisions.md` D003) to prevent out-of-range monotonic shortcutting.
- **Temporal Splits:** Tuning `1–29` (26,381 labelled / 2,871 illicit) → Val `30–34` (3,513 / 591); Final Train `1–34` (29,894 / 3,462) → Held-Out Test `35–49` (16,670 / 1,083; only 169 illicit in post-shutdown `43–49`). Scalers are fit strictly on training windows (`tests/test_data_pipeline.py`).

---

## 2. From-Scratch GNN Layers & Mathematical Parity

All three GNN layers (`GCNLayer`, `GATLayer`, `SAGELayer`) are implemented in pure PyTorch (`src/chainwatch/models/gnn_scratch.py`) with **zero PyTorch Geometric imports** (enforced by AST unit test in `tests/test_gnn_parity.py`) and documented mathematically in [`docs/layer_maths.md`](../docs/layer_maths.md):
- **`GCNLayer`:** Symmetric normalization $\tilde{D}^{-1/2}(A+I)\tilde{D}^{-1/2} XW + b$ via `index_add_`.
- **`GATLayer`:** Multi-head decomposed additive attention with numerically stable edge-wise softmax via native `scatter_reduce_(reduce="amax")` and `index_add_`.
- **`SAGELayer`:** Mean neighbour aggregation with separate root transform and isolated-node clamping.
- **Validation:** 33/33 parity tests pass (`torch.allclose(..., atol=1e-5, rtol=1e-4)`) against `torch_geometric.nn.{GCNConv, GATConv, SAGEConv}` across random graphs, the real Elliptic time-step-1 subgraph, isolated nodes, pre-existing self-loops, and duplicate edges — plus `float64` `torch.autograd.gradcheck` on all three layers. Empirical 5-seed training parity in Phase 5 further confirms scratch and PyG models match within 1 standard deviation (`ScratchGCN` `0.6226` vs `PyGGCN` `0.6095`; `ScratchGAT` `0.5054` vs `PyGGAT` `0.5046`; `ScratchGraphSAGE` `0.5022` vs `PyGGraphSAGE` `0.4875`).

---

## 3. Model Comparison, Equal-Budget Optuna Tuning & Selection

Every one of the 10 trainable architectures received an **identical 30-trial Optuna budget** (`TPESampler(seed=42)`, `MedianPruner`, resumable SQLite storage) optimizing validation PR-AUC (`30–34`), followed by 5-seed retraining (`42..46`) on `1–34` and single evaluation on `35–49` (`results/leaderboard.csv`, `results/figures/leaderboard_final.png`, `results/figures/calibration_pr_curves.png`):

| Model | Family | Test PR-AUC (95% CI) | Test Illicit F1 (95% CI) | MCC | ECE | Post-43 PR-AUC | Infer (ms/10k) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **CatBoost** | Classical | **0.8161** [0.795, 0.835] | **0.8229** [0.803, 0.841] | **0.8199** | 0.0189 | 0.1470 | 6.4 |
| **Diverse Ensemble** | Ensemble | 0.8061 [0.785, 0.826] | 0.8057 [0.785, 0.824] | 0.7980 | **0.0179** | 0.1347 | 100.2 |
| **LightGBM** | Classical | 0.8046 [0.783, 0.825] | 0.8030 [0.783, 0.821] | 0.7947 | 0.0199 | 0.1220 | 35.0 |
| **XGBoost** | Classical | 0.8020 [0.780, 0.822] | 0.8008 [0.781, 0.819] | 0.7921 | 0.0235 | 0.1095 | 6.1 |
| **Random Forest** | Classical | 0.7990 [0.777, 0.819] | 0.8158 [0.797, 0.834] | 0.8121 | 0.0207 | 0.1555 | 118.1 |
| **Hybrid (`SAGE+XGB`)** | Hybrid | 0.7917 [0.770, 0.812] | 0.7978 [0.777, 0.817] | 0.7995 | 0.0185 | 0.1118 | 52.7 |
| **ScratchGCN** | Pure GNN | 0.7240 [0.698, 0.750] | 0.7209 [0.698, 0.744] | 0.7173 | 0.0668 | 0.0651 | 4.4 |
| **ScratchGAT** | Pure GNN | 0.7114 [0.686, 0.735] | 0.6838 [0.657, 0.708] | 0.6889 | 0.0662 | 0.0705 | 6.0 |
| **ScratchGraphSAGE** | Pure GNN | 0.6686 [0.640, 0.697] | 0.6422 [0.615, 0.667] | 0.6598 | 0.0721 | 0.1131 | **3.6** |
| **PyTorch MLP** | Classical NN | 0.6487 [0.618, 0.682] | 0.6633 [0.639, 0.686] | 0.6625 | 0.0244 | 0.1588 | 6.3 |
| **EvolveGCN-GRU** | Temporal GNN | 0.5955 [0.568, 0.622] | 0.4962 [0.467, 0.525] | 0.5167 | 0.0238 | **0.1960** | 15.9 |

Detailed tuning discoveries, paired bootstrap significance tests, and selection rationale are documented in [`reports/model_selection.md`](model_selection.md).

---

## 4. Concept Drift Diagnosis & Causal Adaptation

Detailed in [`reports/drift_analysis.md`](drift_analysis.md) (`results/figures/drift_diagnosis.png`, `results/figures/drift_adaptation.png`):
- **Root Cause:** Compound exogenous shift at step 43 combining label-prior collapse (`11.58% → 0.28%` at step 46) and extreme covariate shift concentrated in aggregated neighbour features (`agg` PSI `1.12–1.47` vs `local` PSI `0.09–0.27`).
- **Causal Recovery (`label_delay = 1`):** `sliding_window (k=24)` reaches **0.9155** overall PR-AUC (`+0.1043` vs static `0.8112`); `expanding_every_step` achieves **0.5415** post-43 PR-AUC (**4.0×**); `recency_weighted` achieves **0.3252** post-43 F1 (**7.9×**); and `expanding_periodic` (only 4 retrains, `82s`) offers the best compute-efficiency frontier (`0.8825` PR-AUC, `0.4614` post-43).

---

## 5. Explainability, Error Profiles & Cost-Sensitive Triage

Detailed in [`reports/error_analysis.md`](error_analysis.md) (`results/figures/shap_global_and_stability.png`, `results/figures/gnn_explanations_subgraphs.png`, `results/figures/error_and_cost_analysis.png`):
- **Global SHAP:** `66.74%` local / `33.26%` aggregated share; pre- vs post-43 rank correlation Spearman $\rho = 0.9954$.
- **ScratchGCN Subgraph Attribution:** Counterfactual single-edge occlusion shifts log-odds by up to `2.12` on illicit TPs (`txId=72004593`), while contrasting FPs (`txId=114658610`, `97004022`) show CatBoost avoiding GNN over-smoothing errors.
- **Cost-Sensitive Decision Points:** Optimizing thresholds reduces expected cost per 1,000 transactions by `17.69%` at `1:1` (`thr=0.80`) and `7.43%` at `25:1` (`thr=0.05`), yet still cannot rescue silent post-43 misses (`mean FN prob = 0.0612`) without online retraining.
