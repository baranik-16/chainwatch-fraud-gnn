# Phase 5 — GNN Model Zoo, Ablations, Hybrid & Temporal Analysis

All figures below come directly from saved 5-seed CUDA runs (`seeds = 42..46`) in `results/gnn_zoo.csv` (test steps `35–49`) and `results/gnn_zoo_val.csv` (val steps `30–34`). Retraining on `1–34` strictly used the median early-stopping epoch selected on validation `30–34`, with zero peeking at test steps `35–49`.

## 1. Summary Table (Test Steps `35–49`, 5-Seed Mean ± Std)

| Model Variant | Family | Features | Test PR-AUC | Test Illicit F1 | Precision | Recall | MCC | ECE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hybrid (`ScratchSAGE + XGB`)** | Hybrid | `local` (93) | **0.7650 ± 0.0033** | **0.6904 ± 0.0066** | 0.6825 | 0.6986 | **0.6687** | 0.0345 |
| **Hybrid (`ScratchSAGE + XGB`)** | Hybrid | `full` (165) | 0.7113 ± 0.0123 | 0.6456 ± 0.0150 | **0.7133** | 0.5902 | 0.6268 | 0.0351 |
| **ScratchGraphSAGE (`local`)** | Ablation | `local` (93) | **0.6759 ± 0.0141** | 0.5010 ± 0.0234 | 0.3906 | 0.7008 | 0.4795 | 0.0804 |
| **ScratchGAT (`local`)** | Ablation | `local` (93) | 0.6642 ± 0.0059 | 0.4812 ± 0.0115 | 0.3556 | **0.7452** | 0.4679 | 0.1020 |
| **ScratchGraphSAGE (no residual)** | Ablation | `full` (165) | 0.6336 ± 0.0167 | 0.5692 ± 0.0073 | 0.5506 | 0.5893 | 0.5386 | 0.0370 |
| **ScratchGCN (`full`)** | From-Scratch | `full` (165) | 0.6226 ± 0.0265 | **0.5742 ± 0.0243** | 0.6086 | 0.5440 | 0.5474 | **0.0259** |
| **ScratchGCN (`local`)** | Ablation | `local` (93) | 0.6214 ± 0.0224 | 0.5071 ± 0.0118 | 0.3931 | 0.7151 | 0.4872 | 0.0828 |
| **PyG GCN (`full`)** | PyG Ref | `full` (165) | 0.6095 ± 0.0312 | 0.5647 ± 0.0262 | 0.5881 | 0.5437 | 0.5363 | 0.0261 |
| **EvolveGCN-GRU (`full`)** | Temporal | `full` (165) | 0.5845 ± 0.0536 | 0.5623 ± 0.0443 | 0.5975 | 0.5330 | 0.5351 | 0.0260 |
| **ScratchGraphSAGE (1 layer)** | Ablation | `full` (165) | 0.5831 ± 0.0193 | 0.5436 ± 0.0053 | 0.4827 | 0.6222 | 0.5124 | 0.0513 |
| **ScratchGraphSAGE (no raw skip)** | Ablation | `full` (165) | 0.5729 ± 0.0328 | 0.5571 ± 0.0130 | 0.5288 | 0.5891 | 0.5255 | 0.0418 |
| **ScratchGraphSAGE (focal)** | Ablation | `full` (165) | 0.5249 ± 0.0633 | 0.5341 ± 0.0160 | 0.4819 | 0.6039 | 0.5025 | 0.1041 |
| **ScratchGraphSAGE (directed)** | Ablation | `full` (165) | 0.5111 ± 0.0178 | 0.5230 ± 0.0096 | 0.4763 | 0.5802 | 0.4892 | 0.0477 |
| **ScratchGAT (`full`)** | From-Scratch | `full` (165) | 0.5054 ± 0.0418 | 0.5286 ± 0.0110 | 0.4971 | 0.5653 | 0.4950 | 0.0383 |
| **PyG GAT (`full`)** | PyG Ref | `full` (165) | 0.5046 ± 0.0411 | 0.5326 ± 0.0133 | 0.4979 | 0.5730 | 0.4992 | 0.0395 |
| **ScratchGraphSAGE (`full`)** | From-Scratch | `full` (165) | 0.5022 ± 0.0281 | 0.5357 ± 0.0029 | 0.4961 | 0.5828 | 0.5027 | 0.0416 |
| **PyG GraphSAGE (`full`)** | PyG Ref | `full` (165) | 0.4875 ± 0.0201 | 0.5240 ± 0.0129 | 0.4684 | 0.5952 | 0.4908 | 0.0484 |
| **ScratchGraphSAGE (3 layers)** | Ablation | `full` (165) | 0.4819 ± 0.0260 | 0.5232 ± 0.0072 | 0.4811 | 0.5753 | 0.4896 | 0.0435 |

*(Reference from Phase 3: CatBoost `full` = `0.8110`, Random Forest `full` = `0.7961` PR-AUC / `0.8235` F1, PyTorch MLP `local` = `0.5826`, MLP `full` = `0.6340`.)*

---

## 2. Honest Scientific Analysis: Does Graph Structure Help Here, and Why?

1. **Empirical Training Parity Confirmed:** Across all three architectures, our pure-PyTorch from-scratch implementations match PyG reference implementations within 1 standard deviation on both validation and test (`ScratchGCN` `0.6226` vs `PyGGCN` `0.6095`; `ScratchGAT` `0.5054` vs `PyGGAT` `0.5046`; `ScratchGraphSAGE` `0.5022` vs `PyGGraphSAGE` `0.4875`).
2. **Graph Message Passing *Does* Help When Raw Aggregated Features Are Withheld (`local`-only):**
   - Comparing on the 93 `local`-only features, `ScratchGraphSAGE` (`0.6759 ± 0.0141`) and `ScratchGAT` (`0.6642 ± 0.0059`) beat the tabular PyTorch MLP (`0.5826 ± 0.0673`) by **`+0.0933` and `+0.0816` PR-AUC**, respectively — with far tighter variance across seeds! Message passing over the unlabelled Bitcoin transaction graph clearly extracts predictive neighbourhood context.
3. **Why GNNs Lose Performance on `full` (165) Features and Trail GBDTs:**
   - **Double-aggregation / over-smoothing:** Elliptic's 72 `agg` features *already* encode 1-hop neighbour statistics. Running 2-layer message passing on top of `full` smears features across effective 3-hop neighbourhoods, causing `ScratchGraphSAGE` to *drop* from `0.6759` (`local`) to `0.5022` (`full`) and `ScratchGAT` to drop from `0.6642` to `0.5054`.
   - **Monotonic depth decay:** On `full`, 1-layer GraphSAGE (`0.5831`) > 2-layer (`0.5022`) > 3-layer (`0.4819`). Removing redundant bypass paths (`no_residual`: `0.6336`, `no_raw_skip`: `0.5729`) also significantly reduces pre-shutdown overfitting and improves post-shutdown generalization.
   - **Distribution-shift brittleness vs Trees:** Notice every GNN reaches **`0.92–0.96` validation PR-AUC** on steps `30–34`, yet drops heavily on test `35–49`, whereas tree ensembles (`CatBoost` `0.8110`, `LightGBM` `0.8062`, `XGBoost` `0.7997`) retain far more signal after the step-43 dark-market shutdown. Axis-aligned decision trees isolate stable threshold rules on individual local features, whereas dense neural linear combinations shift globally when correlated feature means move.
4. **Hybrid Model (`ScratchSAGE + XGBoost`):**
   - Combining learned GNN embeddings with raw features in XGBoost boosts test PR-AUC dramatically over standalone GNNs (`0.7650` on `local`, `0.7113` on `full`), but still trails pure `XGBoost` (`0.7872` on `local`, `0.7997` on `full`) because the 128-dim neural embeddings drift more severely post-shutdown than raw features. (In Phase 6 we tune the GNN regularization, embedding width, and loss weighting on validation to test whether properly regularized GNNs and Hybrids close this gap!)
5. **Temporal Model (`EvolveGCNGRU` — Honest Negative Result):**
   - `EvolveGCNGRU` achieves `0.5845 ± 0.0536` test PR-AUC (`0.5623` F1), outperforming static `ScratchGAT` (`0.5054`) and `ScratchGraphSAGE` (`0.5022`) on `full` features, but trailing static `ScratchGCN` (`0.6226`) with higher seed variance (`±0.0536`). Because the dark-market shutdown at step 43 is an exogenous, previously unseen regime shift, a causal GRU trained strictly on pre-shutdown dynamics (`1–34`) cannot extrapolate the shock — showing why explicit online drift adaptation (Phase 7) is essential.
