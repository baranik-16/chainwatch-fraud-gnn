# ChainWatch — Engineering Decisions Log

Decisions made during development are recorded here chronologically so future sessions can resume cleanly without relitigating trade-offs.

---

## D001 — Python 3.12.10 Virtual Environment (Phase 0)
- **Context:** The project brief suggested Python 3.11; the workstation has Python 3.12.10 installed (`py --list` reported no separate 3.11 interpreter).
- **Decision:** Use Python 3.12.10 for `.venv` while keeping `requires-python = ">=3.11"` and `target-version = "py311"` in `pyproject.toml`. All target libraries (PyTorch, PyG, scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, MLflow, SHAP, FastAPI) publish Python 3.12 wheels on Windows.
- **Consequence:** Full compatibility on the local RTX 4050 CUDA environment without needing an extra interpreter install.

## D002 — GPU Acceleration with NVIDIA RTX 4050 (Phase 0)
- **Context:** Detected NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, CUDA 12.9 driver).
- **Decision:** Install CUDA-enabled PyTorch wheels (`cu124` / `cu126` compatible with driver 577.05) so GNN training, multi-seed runs, and Optuna tuning execute quickly while keeping CPU fallback intact for every script and test.

## D003 — Exclude `time_step` From Model Input Features (Phase 2)
- **Context:** `elliptic_txs_features.csv` has 167 columns (`txId`, `time_step`, 93 local features, 72 aggregated features).
- **Decision:** Exclude `time_step` from the 165 model input features (`93 local + 72 agg`). Because the primary split is strictly causal (`1–34` train vs `35–49` test), feeding monotonic `time_step` into tree or neural models induces out-of-range extrapolation and masks real feature-based generalisation. `time_step` is retained exclusively for temporal splitting, drift evaluation, and sequential temporal models.
- **Consequence:** Fair comparison across classical and GNN architectures with zero temporal shortcutting.

## D004 — Causal Snapshot-Evolving Temporal GNN (`EvolveGCNGRU`) (Phase 5)
- **Context:** In the Elliptic dataset, transactions never recur across time steps and `0` edges cross time steps (`49` disjoint transaction snapshots). A per-node GRU therefore has sequence length `1` and degenerates into an MLP.
- **Decision:** Implement `EvolveGCNGRU` (`src/chainwatch/models/temporal.py`), inspired by EvolveGCN (Pareja et al., 2020): at each snapshot `t = 1..49`, our pure-PyTorch `GCNLayer` encodes spatial structure, pools snapshot embedding mean/std into a causal `GRUCell` (`c_t` depends strictly on snapshots `1..t`), and applies learned FiLM scale/shift modulation (`gamma(c_t), beta(c_t)`) to layer-2 node embeddings. Verified strictly causal by unit test (`tests/test_gnn_zoo.py::test_evolve_gcn_gru_is_strictly_causal`).
- **Consequence:** Genuine temporal graph sequence modelling across disjoint Bitcoin snapshots without any future label or future snapshot leakage.

## D005 — Equal 30-Trial Optuna Budget Across All 10 Models (Phase 6)
- **Context:** The project brief defaults to 60 Optuna trials per model and explicitly allows documenting a uniform reduction if compute-bound across 10 diverse model families (including CatBoost, multi-head GAT, Hybrid GNN+XGBoost, and 49-snapshot `EvolveGCNGRU`).
- **Decision:** Set an equal, strictly uniform budget of **30 trials per model** (300 total Optuna trials) using seeded `TPESampler(seed=42)`, `MedianPruner`, and resumable SQLite storage (`sqlite:///optuna_studies.db`, git-ignored). Every winning config is retrained on `1–34` across 5 seeds (`42..46`) and evaluated once on `35–49`.
- **Consequence:** Strictly fair model comparison with identical search budgets while keeping end-to-end tuning reproducible on a single workstation GPU within ~25 minutes. Documented transparently in `reports/model_selection.md` and `README.md`.



