# ChainWatch Precomputed Demo Pack (`artifacts/`)

Total size: **3.80 MB** (strictly under the 50 MB budget). This self-contained pack lets the FastAPI backend and React web UI run cleanly even when `data/raw/` and `data/processed/` are not present on disk.

## Included Files

| File | Size | Contents |
| --- | ---: | --- |
| `drift.json` | 58.9 KB | Per-step local/agg PSI & KS, GNN embedding drift, top drifted features, and all 6 causal adaptation strategies. |
| `error_analysis.json` | 12.1 KB | Global SHAP summary, ScratchGCN subgraph cases, pre/post-shutdown confusion matrices, quadrant profiles, and cost-sensitive sweep. |
| `models.json` | 214.9 KB | 11-model leaderboard with 95% bootstrap CIs, paired statistical tests, ensemble weights, PR curves, reliability bins, and per-step curves. |
| `overview.json` | 11.9 KB | Single-request summary payload for the Overview screen. |
| `test_edges.parquet` | 636.5 KB | All 77,512 directed payment-flow edges across steps 35–49 for live 1–2 hop ego-subgraph extraction (Zstd Parquet). |
| `test_shap_top8.npz` | 619.8 KB | Top-8 CatBoost TreeSHAP contributors for 100% of labelled test nodes (16,670) plus the top 1,500 highest-risk unlabelled test nodes (18,170 total). |
| `test_transactions.parquet` | 2.28 MB | All 67,504 test-period transactions (steps 35–49), degrees, neighbour class counts, and risk scores for all 11 models (Zstd Parquet). |

## Sampling Policy
- **Transactions & Edges (steps 35–49):** **0% downsampling** — 100% of the 67,504 test transactions and 77,512 directed test edges are included.
- **Per-Node SHAP:** Included for 100% of all 16,670 labelled test transactions plus the top 1,500 highest-risk unlabelled transactions (18,170 nodes). Remaining low-risk unlabelled transactions display global SHAP drivers or live TreeSHAP when local checkpoints exist.
- **Raw Anonymised Features:** Excluded from `artifacts/` to respect dataset redistribution terms and keep the repo lightweight; live `/predict` uses `data/processed/` when present locally.
