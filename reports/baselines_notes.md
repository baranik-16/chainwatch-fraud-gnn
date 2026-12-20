# Phase 3 — Classical ML Baselines Interpretation

All numbers below come directly from saved 5-seed runs (`seeds = 42..46`) in `results/baselines.csv` (test steps `35–49`), `results/baselines_val.csv` (val steps `30–34`), and `results/baselines_resampling_ablation.csv`.

## 1. Headline Test Results (Full Features, `1–34` Train → `35–49` Test)

| Model | Feature Group | Test PR-AUC | Test Illicit F1 | Precision | Recall | MCC | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **CatBoost** | `full` (165) | **0.8110 ± 0.0009** | 0.7774 ± 0.0060 | 0.8189 | 0.7400 | 0.7639 | **0.0229** |
| **LightGBM** | `full` (165) | 0.8062 ± 0.0013 | 0.7895 ± 0.0039 | 0.8511 | 0.7363 | 0.7783 | 0.0237 |
| **XGBoost** | `full` (165) | 0.7997 ± 0.0016 | 0.7800 ± 0.0033 | 0.8272 | 0.7380 | 0.7671 | 0.0251 |
| **Random Forest** | `full` (165) | 0.7961 ± 0.0014 | **0.8235 ± 0.0018** | **0.9657** | 0.7178 | **0.8232** | 0.0301 |
| **PyTorch MLP** | `full` (165) | 0.6340 ± 0.0142 | 0.6615 ± 0.0237 | 0.6966 | 0.6329 | 0.6409 | 0.0300 |
| **Logistic Regression** | `full` (165) | 0.2689 ± 0.0000 | 0.3155 ± 0.0000 | 0.1926 | 0.8717 | 0.3342 | 0.2170 |
| **Degree Heuristic** | `topology_only` | 0.0907 | 0.1705 | 0.0986 | 0.6316 | 0.1151 | 0.3025 |

## 2. Key Scientific Takeaways

1. **Strong Validation-to-Test Temporal Drop:** On validation (`30–34`), tree ensembles reach `0.986–0.992` PR-AUC and `0.950–0.967` illicit F1. On test (`35–49`), PR-AUC drops by ~0.18 to `0.796–0.811`. This gap is expected and consistent with prior Elliptic literature: the dark-market shutdown around time step 43 dramatically alters both illicit prevalence (11.58% → 2.53% post-43) and transaction feature distributions.
2. **Non-Linear Tree Ensembles Dominate Linear & Tabular MLP:** Gradient-boosted trees and Random Forest outperform the PyTorch MLP by `+0.16` to `+0.18` PR-AUC and outperform Logistic Regression by `> +0.52` PR-AUC. Illicit transaction patterns depend on sharp, non-linear feature interactions that axis-aligned splits capture cleanly. Notice also the threshold effect: Random Forest leads on threshold-0.50 F1 (`0.8235`) due to high precision (`0.9657`), whereas CatBoost leads on threshold-free ranking (`PR-AUC = 0.8110`).
3. **Local vs Aggregated Feature Signal:** Across all tree models, `local` features (93) alone achieve `0.787–0.793` test PR-AUC, while `agg` (72 1-hop neighbour summaries) alone reach `0.637–0.696`. Combining them (`full`) improves every tree model (`+0.008` to `+0.018` PR-AUC and `+0.036` to `+0.080` F1 over `local`). This sets up a clean hypothesis for Phase 5: GNNs should show their largest lift on `local`-only features (where they must learn neighbourhood aggregation from scratch), while beating GBDTs on `full` features will be genuinely challenging because `full` already encodes 1-hop graph summaries.
4. **Imbalance Handling Ablation (3 seeds on `full`):**
   - For **XGBoost**, train-only `SMOTE` achieved the highest test PR-AUC (`0.8174 ± 0.0053`, F1 `0.8048`, ECE `0.0169`) compared to `class_weight` (`0.8004` PR-AUC, F1 `0.7803`) and `unweighted` (`0.8010` PR-AUC, F1 `0.8134`, precision `0.9227`).
   - For **Logistic Regression**, `unweighted` (`0.3242` PR-AUC, F1 `0.4361`) beat both `class_weight` (`0.2689`) and `SMOTE` (`0.2635`), because aggressive positive upweighting causes severe false-positive inflation when the test illicit prior drops to 6.50%.
5. **Topology-Only Floor:** The naive inverse-degree heuristic (`PR-AUC = 0.0907`, `MCC = 0.1151`) beats random guessing (`6.50%` test positive rate) slightly, proving raw node degree carries weak but non-zero signal on its own.
