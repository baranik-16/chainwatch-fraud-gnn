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

