# ChainWatch — Graph ML for Illicit Bitcoin Transaction Detection

> **Status:** Phase 0 scaffold complete. Full ML benchmarks, drift study, explainability, and web UI are being built phase-by-phase (see [`docs/PROGRESS.md`](docs/PROGRESS.md)).

ChainWatch is an end-to-end research and engineering study comparing classical machine learning and from-scratch Graph Neural Networks (GCN, GAT, GraphSAGE, hybrid, and temporal models) on the real **Elliptic Bitcoin Transaction Dataset**, paired with a concept-drift study, explainability analysis, FastAPI service, and an OKLCH "risk as heat" React web application.

## Repository Structure

```text
ChainWatch/
  configs/          YAML experiment configs
  data/             Raw & processed Elliptic data (git-ignored)
  notebooks/        Exploratory notebooks
  src/chainwatch/   Core ML, GNN, drift, explainability & utility modules
  scripts/          CLI runners and PowerShell helpers
  api/              FastAPI backend service
  web/              React + TypeScript + Tailwind v4 frontend (added in Phase 10)
  artifacts/        Precomputed demo pack (<50 MB)
  results/          Saved metrics JSON/CSV and figures
  reports/          Research report, model card, and model selection notes
  docs/             Progress log, engineering decisions, layer maths, screenshots
  tests/            Automated pytest suite
```

## Quick Start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
pytest
ruff check .
```

## License

MIT — see [`LICENSE`](LICENSE).
