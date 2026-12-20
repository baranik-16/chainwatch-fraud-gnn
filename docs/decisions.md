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
