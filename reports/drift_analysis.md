# Phase 7 — Concept Drift Diagnosis & Online Adaptation Study

All diagnostics and adaptation benchmarks come directly from `results/drift/per_step_diagnostics.csv`, `results/drift/adaptation_summary.csv`, `results/drift/adaptation_per_step.csv`, and `results/drift/drift_summary.json` (visualized in `results/figures/drift_diagnosis.png` and `results/figures/drift_adaptation.png`).

---

## 1. Diagnosing the Late-Period Collapse (`t >= 43`)

Rather than assuming a sudden collapse, we measured four independent drift signals across every test step (`35–49`) relative to the training baseline (`1–34`):

1. **Severe Label-Prior Collapse (`t = 43..46`):**
   - In training steps `1–34`, illicit transactions account for **11.58%** of labelled nodes (and **11.10%** at step 42).
   - Immediately at **step 43** (coinciding with the dark-market shutdown documented in Elliptic), the illicit share plunges to **1.75%** (43), **1.51%** (44), **0.41%** (45), and **0.28%** (46), before rebounding at steps 47 (**2.60%**), 48 (**7.64%**), and 49 (**11.76%**).
   - Correspondingly, static `CatBoost` mean per-step PR-AUC collapses from **0.9259** (`35–42`) down to **0.1351** (`43–49`), with post-43 mean illicit F1 dropping to **0.0410**.
2. **Asymmetric Covariate Shift — Aggregated Features Drift ~10× Harder Than Local Features:**
   - Across `35–49`, **aggregated neighbour features (`agg`, 72 cols)** exhibit mean PSI of **`1.12–1.47`** (peaking at **1.469** at step 46), whereas **local transaction features (`local`, 93 cols)** stay in **`0.09–0.27`** (peaking at **0.273** at step 46).
   - **11 of the top 12 most drifted features post-43** are aggregated neighbour statistics (`f_agg_42`: PSI `11.83`, `f_agg_43`: `11.82`, `f_agg_45`: `11.82`, `f_agg_7`: `10.92`, `f_agg_9`: `10.49`, `f_agg_6`: `9.58`; top local feature `f_local_1`: `3.08`).
   - This directly explains our Phase 5–6 findings: models heavily dependent on multi-hop neighbourhood aggregation suffer disproportionately when market topology reorganizes around step 43.
3. **GNN Embedding Drift:**
   - Hidden node embeddings from our tuned `ScratchGCN` (`local` features) track local covariate KS closely (`mean KS = 0.078–0.145`, peaking at **0.145** at step 46).

---

## 2. Online Adaptation Benchmark (Strictly Causal, `label_delay = 1` Step)

Every adaptive strategy runs our winning Optuna-tuned `CatBoost` configuration sequentially across `t = 35..49`. **Zero future leakage:** when predicting step `t`, training labels and feature scalers strictly observe steps `<= t - 1` (`label_delay = 1`). Sliding window size `k = 24` was chosen strictly on pre-test validation steps `30–34` (`k=8: 0.9833`, `k=12: 0.9879`, `k=18: 0.9900`, `k=24: 0.9906`).

| Strategy | Retrains | Total Compute (s) | Overall Test PR-AUC | Overall Illicit F1 | Pre-43 PR-AUC | Post-43 PR-AUC | Post-43 Illicit F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_1_34` (Baseline) | 0 | **14.6** | 0.8112 | 0.8179 | 0.9259 | 0.1351 | 0.0410 |
| `expanding_periodic` (every 3 steps) | **4** | **82.0** | 0.8825 (+0.0713) | 0.8328 (+0.0149) | 0.9375 | 0.4614 (3.4×) | 0.1181 (2.9×) |
| `expanding_every_step` | 14 | 371.8 | 0.9140 (+0.1028) | **0.8687 (+0.0508)** | 0.9422 | **0.5415 (4.0×)** | 0.3216 (7.8×) |
| `sliding_window` (`k = 24`) | 15 | 275.9 | **0.9155 (+0.1043)** | 0.8630 (+0.0451) | 0.9457 | 0.5183 (3.8×) | 0.2861 (7.0×) |
| `recency_weighted` (half-life = 6) | 15 | 293.4 | 0.9132 (+0.1020) | 0.8677 (+0.0498) | 0.9419 | 0.5212 (3.9×) | **0.3252 (7.9×)** |
| `drift_triggered_psi` (PSI ≥ 0.20) | 14 | 321.8 | 0.9144 (+0.1032) | 0.8677 (+0.0498) | **0.9468** | 0.5115 (3.8×) | 0.2928 (7.1×) |

---

## 3. Compute Cost vs Performance Trade-Off & Operational Takeaways

1. **Massive Post-Shutdown Recovery Even With 1-Step Delay:** Incorporating freshly labelled post-shutdown steps (`<= t-1`) lifts overall test PR-AUC by **`+0.102` to `+0.104`** (`0.8112` → `0.9155`), boosts post-43 PR-AUC by **3.8×–4.0×** (`0.1351` → `0.5415`), and lifts post-43 F1 by **7.8×–7.9×** (`0.0410` → `0.3252`).
2. **Pareto Sweet Spot:** `expanding_periodic` (only **4 retrainings**, `82s` total — 5.6× static compute vs 25× for per-step expanding) captures **70% of the total PR-AUC gain** (`0.8825`) and **3.4× post-43 PR-AUC recovery** (`0.4614`).
3. **Recency Weighting vs Sliding Window:** `sliding_window (k=24)` reaches the highest overall PR-AUC (`0.9155`) at 26% less compute than `expanding_every_step` (`275.9s` vs `371.8s`), while `recency_weighted` delivers the best post-43 Illicit F1 (`0.3252`) by smoothly down-weighting stale pre-shutdown data without discarding rare illicit examples abruptly.
4. **Honest Finding on Naive PSI Triggering:** Because aggregated-feature PSI already exceeds `1.1` from step 35 onward, a fixed `0.20` trigger on `all_mean_psi` fired on every step (`14` retrainings, matching `expanding_every_step` in cost). In production monitoring, drift triggers should either monitor **local-feature PSI** (`0.09–0.27`, where `> 0.20` fires selectively on steps 36, 37, 39, 41, and 46) or track **relative step-over-step ΔPSI**.
