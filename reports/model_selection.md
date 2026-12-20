# Phase 6 — Hyperparameter Tuning, Ensemble, and Model Selection

All results below come directly from equal-budget Optuna tuning (`30` trials per model, `300` trials total, seeded `TPESampler(seed=42)` + `MedianPruner`, resumable SQLite `optuna_studies.db`, optimizing validation PR-AUC on steps `30–34`), followed by 5-seed retraining (`seeds = 42..46`) on steps `1–34` and a single held-out evaluation on steps `35–49` (`results/leaderboard.csv`, `results/statistical_tests.json`, `results/tuning/best_params.json`).

> **Budget Note:** To maintain strict fairness across 10 diverse model families (including CatBoost, multi-head GAT, Hybrid GNN+XGBoost, and 49-snapshot `EvolveGCNGRU`) within a reproducible single-GPU budget, every model received an **equal 30-trial Optuna budget** (documented in `docs/decisions.md` D005). Validation PR-AUC (`30–34`) was chosen as the tuning objective because it is threshold-free and directly emphasizes ranking the 2.2% illicit minority class (whereas ROC-AUC saturates near `0.99` on validation).

---

## 1. Final Held-Out Test Leaderboard (Steps `35–49`, 5-Seed Mean Predictions)

| Rank | Model | Family | Test PR-AUC (95% CI) | Test Illicit F1 (95% CI) | Prec / Rec | MCC | ECE | Pre-43 / Post-43 PR-AUC | Train (s) | Infer (ms/10k) |
| ---: | --- | --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| **1** | **CatBoost** | Classical | **0.8161** [0.7954, 0.8354] | **0.8229** [0.8033, 0.8408] | 0.944 / 0.729 | **0.8199** | 0.0189 | 0.9277 / 0.1470 | 15.3 | 6.4 |
| **2** | **Diverse Ensemble** | Ensemble | 0.8061 [0.7848, 0.8260] | 0.8057 [0.7853, 0.8237] | 0.894 / 0.733 | 0.7980 | **0.0179** | 0.9240 / 0.1347 | 29.9 | 100.2 |
| **3** | **LightGBM** | Classical | 0.8046 [0.7833, 0.8249] | 0.8030 [0.7825, 0.8208] | 0.886 / **0.734** | 0.7947 | 0.0199 | 0.9270 / 0.1220 | 2.2 | 35.0 |
| **4** | **XGBoost** | Classical | 0.8020 [0.7803, 0.8223] | 0.8008 [0.7808, 0.8189] | 0.882 / 0.733 | 0.7921 | 0.0235 | 0.9274 / 0.1095 | **2.0** | 6.1 |
| **5** | **Random Forest** | Classical | 0.7990 [0.7770, 0.8192] | 0.8158 [0.7967, 0.8344] | 0.934 / 0.724 | 0.8121 | 0.0207 | 0.9217 / 0.1555 | 3.8 | 118.1 |
| **6** | **Hybrid (`SAGE+XGB`)** | Hybrid | 0.7917 [0.7703, 0.8123] | 0.7978 [0.7775, 0.8170] | **0.962** / 0.681 | 0.7995 | 0.0185 | 0.9028 / 0.1118 | 10.4 | 52.7 |
| **7** | **ScratchGCN** | Pure GNN | **0.7240** [0.6978, 0.7502] | **0.7209** [0.6980, 0.7438] | 0.873 / 0.614 | 0.7173 | 0.0668 | 0.8308 / 0.0651 | 5.6 | 4.4 |
| **8** | **ScratchGAT** | Pure GNN | 0.7114 [0.6856, 0.7355] | 0.6838 [0.6572, 0.7077] | 0.895 / 0.553 | 0.6889 | 0.0662 | 0.8084 / 0.0705 | 13.3 | 6.0 |
| **9** | **ScratchGraphSAGE** | Pure GNN | 0.6686 [0.6401, 0.6967] | 0.6422 [0.6146, 0.6669] | 0.924 / 0.492 | 0.6598 | 0.0721 | 0.7989 / 0.1131 | 4.6 | **3.6** |
| **10** | **PyTorch MLP** | Classical NN | 0.6487 [0.6185, 0.6818] | 0.6633 [0.6387, 0.6862] | 0.845 / 0.546 | 0.6625 | 0.0244 | 0.7732 / 0.1588 | 8.9 | 6.3 |
| **11** | **EvolveGCN-GRU** | Temporal GNN | 0.5955 [0.5680, 0.6223] | 0.4962 [0.4670, 0.5254] | 0.798 / 0.360 | 0.5167 | 0.0238 | 0.6311 / **0.1960** | 11.8 | 15.9 |

---

## 2. Paired Bootstrap Significance Tests (Top 3 Models, 1,500 Resamples)

| Comparison | Metric | $\Delta$ (A − B) | 95% CI of $\Delta$ | Two-Sided $p$-value | Significant ($\alpha=0.05$)? |
| --- | --- | ---: | --- | ---: | --- |
| `catboost` vs `ensemble_diverse` | PR-AUC | **+0.0101** | [+0.0074, +0.0129] | **< 0.001** | **Yes** |
| `catboost` vs `ensemble_diverse` | Illicit F1 | **+0.0172** | [+0.0106, +0.0243] | **< 0.001** | **Yes** |
| `catboost` vs `lightgbm` | PR-AUC | **+0.0116** | [+0.0082, +0.0150] | **< 0.001** | **Yes** |
| `catboost` vs `lightgbm` | Illicit F1 | **+0.0199** | [+0.0128, +0.0273] | **< 0.001** | **Yes** |
| `ensemble_diverse` vs `lightgbm` | PR-AUC | +0.0015 | [−0.0003, +0.0032] | 0.092 | No |
| `ensemble_diverse` vs `lightgbm` | Illicit F1 | +0.0027 | [−0.0006, +0.0058] | 0.132 | No |

---

## 3. What Optuna Discovered (And Why the Ensemble Ranked #2)

1. **Massive Tuning Lift for From-Scratch GNNs:** Optuna autonomously discovered the exact structural lesson of Elliptic purely from validation (`30–34`): for both `ScratchGCN` and `ScratchGAT`, Optuna selected `feature_group = "local"`, `num_layers = 1`, high dropout (`0.40–0.47`), `residual = True`, `raw_skip = True`, and moderated `pos_weight_scale ≈ 0.39`. This boosted `ScratchGCN` from `0.6226` → **`0.7240` PR-AUC** (`+0.1014`, F1 `0.5742` → **`0.7209`**) and `ScratchGAT` from `0.5054` → **`0.7114` PR-AUC** (`+0.2060`)! All three tuned from-scratch GNNs now beat the tuned tabular `MLP` (`0.6487`) cleanly (`+0.020` to `+0.075` PR-AUC).
2. **Why `ensemble_diverse` (`0.8061`) Trailed `CatBoost` (`0.8161`):** Strictly honoring zero test leakage, ensemble weights were fit via SLSQP log-loss minimization on validation (`30–34`): `{'lightgbm': 0.7537, 'hybrid_sage_xgb': 0.1463, 'xgboost': 0.05, 'catboost': 0.05}`. Because `LightGBM` edged out `CatBoost` on pre-shutdown validation (`0.9937` vs `0.9920`), the optimizer placed 75% weight on LightGBM. On held-out test `35–49`, `CatBoost`'s oblivious trees degraded less severely under the step-43 shift (`post43 PR-AUC = 0.1470` vs `LightGBM 0.1220`). Still, the diverse ensemble achieved the **lowest calibration ECE (`0.0179`)** of all 11 models and marginally outperformed standalone `LightGBM`.
3. **Temporal `EvolveGCN-GRU` Nuance:** Although `EvolveGCN-GRU` trails on overall test PR-AUC (`0.5955`), it achieved the **highest post-shutdown (`43–49`) mean per-step PR-AUC (`0.1960`)** of any model — suggesting its causal snapshot-summary FiLM modulation partially tracks aggregate distribution shifts even without post-shutdown labels.

---

## 4. Explicit Selection Rule & Winning Models

**Selection Rule:** Maximize held-out Test PR-AUC and Illicit F1 (`steps 35–49`), subject to strong probability calibration (`ECE < 0.05`), low inference latency (`< 100 ms / 10k nodes`), and competitive post-shutdown stability (`steps 43–49`).

- **Overall Best Model:** **`CatBoost` (Optuna-tuned, `full` 165 features)** — #1 Test PR-AUC (`0.8161`), #1 Test Illicit F1 (`0.8229`), #1 MCC (`0.8199`), statistically significant over #2 and #3 (`p < 0.001`), well calibrated (`ECE = 0.0189`), fast (`6.4 ms / 10k nodes`), and #2 in post-shutdown tree stability (`0.1470`).
- **Best Classical Model:** **`CatBoost`** (same as overall winner; `LightGBM` runner-up at `0.8046` PR-AUC and `Random Forest` runner-up on F1 at `0.8158`).
- **Best Graph / Hybrid Model:**
  - **Best Hybrid (Graph + Tree):** **`Hybrid (ScratchGraphSAGE + XGBoost)`** — `0.7917` PR-AUC, `0.7978` F1, highest precision (`0.9622`), and `0.0185` ECE.
  - **Best Pure From-Scratch GNN:** **`ScratchGCN`** (1-layer `local` + residual + raw-feature skip) — `0.7240` PR-AUC, `0.7209` F1, `4.4 ms / 10k nodes`.
