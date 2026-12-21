# ChainWatch — Model Card (`CatBoost` Primary + `ScratchGCN` Graph Reference)

## 1. Model Details

- **Project:** ChainWatch v1.0.0 — Graph ML for Illicit Bitcoin Transaction Detection
- **Primary Selected Model:** Optuna-tuned **CatBoost** (`iterations=350`, `depth=8`, `learning_rate=0.0998`, `l2_leaf_reg=2.22`, `auto_class_weights="Balanced"`, 5-seed ensemble mean, `full` 165 features).
- **Companion Graph Models:**
  - **Hybrid (`ScratchGraphSAGE + XGBoost`):** Pure-PyTorch 2-layer GraphSAGE embeddings + raw features → XGBoost.
  - **Pure From-Scratch GNN (`ScratchGCN`):** Pure-PyTorch 1-layer residual + raw-skip GCN (`local` 93 features, zero PyG imports).
- **Training Data:** Elliptic Bitcoin Dataset time steps `1–34` (136,265 total nodes; 29,894 labelled: 3,462 illicit, 26,432 licit; 156,843 directed edges).
- **Evaluation Data:** Strictly held-out future time steps `35–49` (67,504 total nodes; 16,670 labelled: 1,083 illicit, 15,587 licit; 77,512 directed edges).

---

## 2. Intended Use & Out-of-Scope Uses

### Intended Use
- Academic benchmarking of tabular vs. graph neural network architectures under real-world temporal concept drift.
- Educational exploration of explainable ML (TreeSHAP, counterfactual GNN edge attribution), calibration, and human-in-the-loop AML triage UX.

### Strictly Out-of-Scope Uses
- **NOT a production compliance, law-enforcement, or sanctions-screening tool.**
- Must **never** be used to freeze accounts, file Suspicious Activity Reports (SARs), or make automated legal/financial accusations against individuals or wallet holders.

---

## 3. Quantitative Performance & Regime Disaggregation

Evaluated once on held-out test steps `35–49` at the validation-tuned threshold (`0.64`):

| Regime | Labelled Tx | Illicit Tx | PR-AUC | Illicit F1 | Precision | Recall | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full Held-Out Test (`35–49`)** | 16,670 | 1,083 | **0.8161** [0.795, 0.835] | **0.8229** [0.803, 0.841] | 0.9438 | 0.7295 | 0.0189 |
| **Pre-Shutdown (`35–42`)** | 9,983 | 914 | **0.9277** (step mean) | **0.9119** | 0.9692 | 0.8611 | — |
| **Post-Shutdown (`43–49`)** | 6,687 | 169 | **0.1470** (step mean) | **0.0309** | 0.1200 | 0.0178 | — |
| **With Causal Online Adaptation (`sliding_window k=24`, delay=1)** | 16,670 | 1,083 | **0.9155** | **0.8630** | — | — | — |

---

## 4. Limitations, Failure Modes & Ethical Considerations

1. **Anonymised Proprietary Features:** Elliptic's 165 features are proprietary and anonymised by the dataset publishers (and released globally standardised across steps 1–49). Feature attributions (`f_local_54`, `f_agg_38`) are mathematically exact but cannot be mapped back to human-readable Bitcoin UTXO fields without Elliptic's schema.
2. **Severe Post-Shutdown Recall Collapse (Static Mode):** When dark-market structure abruptly shifted at step 43, static CatBoost missed `166 / 169` post-shutdown illicit transactions (`mean FN prob = 0.0612`). Any static AML model deployed without drift monitoring and scheduled retraining will silently fail under adversarial or market regime shifts.
3. **False Accusation Risk:** Even at `94.4%` precision, `47` licit transactions were falsely flagged in steps `35–49` (`46.8%` of FPs occurred post-shutdown). In real financial forensics, automated scores must strictly serve as *prioritization hints* for trained human investigators examining corroborating evidence — never as automated adjudicators.
4. **Label Bias & Unlabelled Majority:** `77.15%` of Elliptic nodes are `unknown`. Ground-truth labels reflect Elliptic's historical investigative coverage rather than an exhaustive census of all illicit Bitcoin activity; models inherit those labelling boundaries.
