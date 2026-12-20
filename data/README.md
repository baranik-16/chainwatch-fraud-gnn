# Elliptic Bitcoin Transaction Dataset — Data Card

> **Important:** Raw and processed data files (`data/raw/`, `data/processed/`) are strictly git-ignored and **never committed** to this repository. Follow the acquisition instructions below to obtain the dataset locally.

## Source & Attribution

- **Dataset:** Elliptic Data Set (Elliptic, in collaboration with MIT-IBM Watson AI Lab)
- **Kaggle Slug:** `ellipticco/elliptic-data-set`
- **URL:** https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
- **Licence & Terms of Use:** Released by Elliptic for non-commercial academic/research use under the terms listed on the Kaggle dataset page. All features are proprietary and anonymised by Elliptic; do not attempt to de-anonymise transactions or treat outputs as legal/compliance determinations.
- **Citation:**
  > Mark Weber, Giacomo Domeniconi, Jie Chen, Daniel Karl I. Weidele, Claudio Bellei, Tom Robinson, and Charles E. Leiserson. *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*. KDD Workshop on Anomaly Detection in Finance, 2019. arXiv:1908.02591.

## Verified Dataset Profile

Verified directly from `data/raw/` via `scripts/run_eda.py` (`results/eda/summary.json`):

| Property | Verified Value |
| --- | --- |
| Total transaction nodes | **203,769** |
| Directed payment-flow edges | **234,355** |
| Time steps | **49** (`1` to `49`, ~2-week snapshots) |
| Feature columns (excl. `txId`) | **166** (`time_step` + **93** local + **72** 1-hop aggregated) |
| Illicit (`class == "1"`, mapped to `1`) | **4,545** (2.23% of all; 9.76% of labelled) |
| Licit (`class == "2"`, mapped to `0`) | **42,019** (20.62% of all; 90.24% of labelled) |
| Unknown (`class == "unknown"`, mapped to `-1`) | **157,205** (77.15% of all; retained for graph message passing) |
| Cross-timestep edges | **0** (every step forms 1 weakly connected component) |
| Self-loops / Duplicate edges / Missing values | **0 / 0 / 0** |

### Temporal Split Counts

| Split | Time Steps | Labelled Nodes | Illicit Nodes | Illicit Share (Labelled) |
| --- | --- | ---: | ---: | ---: |
| Tuning Train | `1–29` | 26,381 | 2,871 | 10.88% |
| Tuning Validation | `30–34` | 3,513 | 591 | 16.82% |
| Final Train | `1–34` | 29,894 | 3,462 | 11.58% |
| Test (All) | `35–49` | 16,670 | 1,083 | 6.50% |
| Test (Post-Shutdown Regime) | `43–49` | 6,687 | 169 | 2.53% |

### EDA Summary

The verified Elliptic graph consists of 203,769 Bitcoin transactions and 234,355 directed payment-flow edges partitioned cleanly into 49 disjoint, singly connected temporal snapshots (`0` cross-timestep edges, `0` isolated nodes, `0` missing values). Only 22.85% of nodes (46,564) carry ground-truth labels (4,545 illicit, 42,019 licit), while the remaining 157,205 unknown nodes provide critical neighbourhood context for graph message passing. Structurally, illicit transactions have lower connectivity than licit transactions (mean total degree 2.01 vs 3.10; median 1.0 vs 2.0), and local transaction features carry stronger univariate correlation with illicit status than pre-aggregated neighbour features (mean `|r|` of 0.0670 vs 0.0470; top correlated feature `f_local_52` at `r = -0.2615`). Most importantly for temporal generalisation, illicit prevalence drops sharply after the dark-market shutdown around time step 43 (from 11.58% of labelled nodes in training steps `1–34` down to 2.53% in steps `43–49`), motivating the drift study in Phase 7. Note also that Elliptic released all 165 anonymised features globally standardised (`mean ≈ 0`, `std ≈ 1` across the full dataset); ChainWatch still fits its own `StandardScaler` strictly on training steps to prevent any pipeline-level leakage.

## Expected Directory Layout

```text
ChainWatch/
  data/
    README.md
    raw/                        # git-ignored
      elliptic_txs_features.csv # no header; 203,769 rows x 167 cols
      elliptic_txs_classes.csv  # header: txId,class
      elliptic_txs_edgelist.csv # header: txId1,txId2
    processed/                  # git-ignored cached tensors/arrays
```

## How to Obtain the Data

### Option A — Automated Download (Kaggle API Token)
1. Create a Kaggle API token under **Account → Settings → Create New Token**.
2. Save `kaggle.json` at `%USERPROFILE%\.kaggle\kaggle.json` (never commit it to git).
3. Run from the repository root in Windows PowerShell:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\download_data.ps1
   ```

### Option B — Manual Download
1. Sign in to Kaggle and open https://www.kaggle.com/datasets/ellipticco/elliptic-data-set.
2. Accept the dataset terms and click **Download**.
3. Extract the zip and copy the three CSV files into `ChainWatch\data\raw\`.
4. Verify and reproduce EDA:
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_eda.py
   ```
