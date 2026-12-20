# Phase 8 — Explainability & Error Analysis

All findings below are computed directly from saved artefacts (`results/explain/error_analysis.json`, `results/explain/shap_global_importance.csv`, `results/explain/threshold_cost_sweep.csv`, and figures `shap_global_and_stability.png`, `gnn_explanations_subgraphs.png`, `error_and_cost_analysis.png`).

---

## 1. TreeSHAP Global & Temporal Attribution (`CatBoost` Winner)

Computed via exact `shap.TreeExplainer` over all **16,670** labelled test transactions (`steps 35–49`):

- **Feature-Group Attribution Share:** **`66.74%` Local features** (93 cols) vs **`33.26%` Aggregated neighbour features** (72 cols).
- **Top 5 Global Drivers (Mean `|SHAP|`):** `f_local_54` (`0.5206`), `f_local_52` (`0.5025`), `f_local_60` (`0.3471`), `f_local_57` (`0.3380`), and `f_agg_38` (`0.3339`), followed by `f_local_46` (`0.3303`), `f_agg_69` (`0.3211`), and `f_local_75` (`0.3180`).
- **Temporal Attribution Stability (Pre-43 vs Post-43):** Spearman rank correlation $\rho = \mathbf{0.9954}$. Because the static model's trees are frozen at step 34, it continues applying nearly identical feature weights post-shutdown — and notably, attributions on drifted aggregated features (`f_agg_67`: `+0.0572`, `f_agg_31`: `+0.0325`, `f_agg_38`: `+0.0267`) actually *increase* post-43, confirming that static reliance on drifted neighbour statistics degrades post-shutdown accuracy.

---

## 2. From-Scratch `ScratchGCN` Ego-Subgraph Explanations

Using gradient × input node attribution and counterfactual edge occlusion (`|Δlogit|` when removing each edge) on our pure-PyTorch `ScratchGCN` (`checkpoints/scratch_gcn_seed42.pt`):

| Case | `txId` | Step | `ScratchGCN` $p$ | `CatBoost` $p$ | Ego Nodes / Edges | Max Edge `|Δlogit|` | Top Local Feature |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| **True Positive (Illicit)** | `72004593` | 42 | 0.9943 | 0.9819 | 28 / 27 | **2.1165** | `f_local_80` (+0.557) |
| **True Positive (Illicit)** | `71988968` | 42 | 0.9145 | 0.8778 | 9 / 8 | 0.5752 | `f_local_79` (+0.919) |
| **False Positive (Licit)** | `114658610` | 38 | 0.9798 | **0.0474** | 12 / 11 | 0.2867 | `f_local_79` (+0.474) |
| **False Positive (Licit)** | `97004022` | 40 | 0.9100 | **0.0020** | 8 / 7 | 0.6900 | `f_local_51` (+0.522) |

On illicit TPs, single payment-flow edges shift the GNN's log-odds by up to `2.12`, confirming the model genuinely leverages edge topology. On `ScratchGCN` false positives, `CatBoost` assigns near-zero risk (`0.002–0.047`), illustrating how 1-hop graph smoothing can occasionally propagate illicit suspicion onto licit counterparties that share a few local feature signatures (`f_local_51`, `f_local_54`, `f_local_88`).

---

## 3. Error Analysis: Pre- vs Post-Shutdown Confusion & Structural Profiles

At the validation-selected threshold (`0.64`) on `CatBoost`:

| Regime | TN | FP | FN | TP | Precision | Recall | Illicit F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Test (`35–49`)** | 15,540 | 47 | 293 | 790 | 0.9438 | 0.7295 | **0.8229** |
| **Pre-Shutdown (`35–42`)** | 9,044 | 25 | 127 | 787 | **0.9692** | **0.8611** | **0.9119** |
| **Post-Shutdown (`43–49`)** | 6,496 | 22 | 166 | 3 | 0.1200 | 0.0178 | **0.0309** |

### Structural Characterization of Errors (TP vs FP vs FN vs TN)

| Quadrant | Count | Mean Prob | % Post-43 | Mean Degree (In / Out) | 1-Hop Illicit Nbr % | 1-Hop Licit Nbr % | 1-Hop Unknown Nbr % |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| **TP** | 790 | 0.9866 | 0.38% | 2.01 (1.49 / 0.52) | 10.74% | 24.90% | 64.36% |
| **FP** | 47 | 0.7881 | 46.81% | 2.36 (1.47 / 0.89) | **3.19%** | **66.82%** | 29.98% |
| **FN** | 293 | **0.0612** | **56.66%** | **1.80 (0.75 / 1.06)** | **29.32%** | 35.25% | 35.43% |
| **TN** | 15,540 | 0.0190 | 41.80% | 3.31 (2.05 / 1.25) | 0.64% | 61.21% | 38.15% |

**Key Diagnostic Insights:**
1. **Silent Post-Shutdown Misses (`FN`):** `56.66%` of all False Negatives occur in steps `43–49` with a mean predicted probability of just `0.0612`, and exhibit reversed flow asymmetry (`out_degree 1.06 > in_degree 0.75`, vs `in_degree 1.49 > out_degree 0.52` for TPs) — consistent with post-shutdown fund-dispersal / exit flows.
2. **Striking Neighbourhood Separation:** Missed illicit transactions (`FN`) have **`29.32%` illicit 1-hop neighbours** (46× higher than `TN` at `0.64%`), whereas False Positives (`FP`) are surrounded by **`66.82%` licit neighbours**! In analyst triage (our Node Investigator UI), inspecting 1–2 hop neighbours immediately separates most FPs from genuine illicit clusters.

---

## 4. Operating Points & Cost-Sensitive Decision Analysis

| Operating Mode | Threshold | Precision | Recall | Illicit F1 | Flagged Rate | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **High-Precision** | `0.700` | **95.39%** | 72.58% | **0.8243** | 4.94% | Lowest analyst fatigue (`38` FPs across 16,670 tx) |
| **Balanced (Val-Tuned)** | `0.650` | 94.50% | 72.95% | 0.8233 | 5.01% | Matches Phase 6 val-selected operating point |
| **High-Recall** | `0.050` | 38.18% | **80.06%** | 0.5170 | 13.62% | Broad AML sweep; still misses ~20% due to post-43 drift |

### Cost-Sensitive Optimal Thresholds (Expected Cost per 1,000 Labelled Transactions)

| Miss : False-Alarm Cost Ratio (`FN:FP`) | Optimal Threshold | Optimal Cost / 1k | Default (`0.50`) Cost / 1k | Cost Reduction | Precision / Recall |
| --- | ---: | ---: | ---: | ---: | --- |
| **1 : 1** | `0.800` | 19.26 | 23.40 | **−17.69%** | 97.9% / 71.9% |
| **5 : 1** | `0.625` | 90.40 | 92.98 | **−2.77%** | 93.8% / 73.1% |
| **10 : 1** | `0.450` | 177.56 | 179.96 | **−1.33%** | 86.9% / 73.8% |
| **25 : 1** | `0.050` | 408.16 | 440.91 | **−7.43%** | 38.2% / 80.1% |

**Takeaway:** Threshold calibration alone reduces expected cost by up to `17.7%` under symmetric error costs (`1:1`) and `7.4%` under high miss penalties (`25:1`), but **cannot recover the post-43 recall collapse** (`mean FN prob = 0.061`) — reinforcing Phase 7's conclusion that periodic/recency-weighted retraining is indispensable in production AML systems.
