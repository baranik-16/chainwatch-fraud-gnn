"""FastAPI application serving ChainWatch precomputed artefacts and live inference."""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

try:
    from api.schemas import (
        HealthResponse,
        ModelsCurvesResponse,
        NeighborsResponse,
        PredictRequest,
        PredictResponse,
        TimestepSummaryItem,
        TimestepTransactionsResponse,
        TransactionDetailResponse,
    )
    from api.service import get_store
except ModuleNotFoundError:
    from schemas import (
        HealthResponse,
        ModelsCurvesResponse,
        NeighborsResponse,
        PredictRequest,
        PredictResponse,
        TimestepSummaryItem,
        TimestepTransactionsResponse,
        TransactionDetailResponse,
    )
    from service import get_store


class StripApiPrefixMiddleware:
    """Support requests arriving with `/api/...` prefix (e.g. Vercel Services) as well as `/...`."""

    def __init__(self, app_inner: Any) -> None:
        self.app_inner = app_inner

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") in ("http", "websocket"):
            path = scope.get("path", "")
            if path == "/api":
                scope = {**scope, "path": "/"}
            elif path.startswith("/api/"):
                scope = {**scope, "path": path[4:]}
        await self.app_inner(scope, receive, send)

app = FastAPI(
    title="ChainWatch API",
    version="1.0.0",
    description="Illicit Bitcoin transaction detection API powered by real Elliptic benchmarks (CatBoost, from-scratch GNNs, drift adaptation, SHAP).",
)

default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]
extra_origins = [
    o.strip() for o in os.environ.get("CHAINWATCH_CORS_ORIGINS", "").split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=default_origins + extra_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(StripApiPrefixMiddleware)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    store = get_store()
    return HealthResponse(
        mode=store.mode,
        live_inference_available=store.live_inference_available,
        n_test_transactions=len(store.tx_df),
        n_test_edges=len(store.edges_df),
        n_models=len(store.model_names),
        default_model=store.default_model,
        default_threshold=store.default_threshold,
    )


@app.get("/overview")
def overview() -> dict[str, Any]:
    store = get_store()
    return {
        **store.overview,
        "api_mode": store.mode,
        "live_inference_available": store.live_inference_available,
    }


@app.get("/timesteps", response_model=list[TimestepSummaryItem])
def list_timesteps() -> list[dict[str, Any]]:
    return get_store().get_timesteps_summary()


@app.get("/timesteps/{t}/transactions", response_model=TimestepTransactionsResponse)
def timestep_transactions(
    t: int,
    model: str | None = Query(default=None, description="Model key from /models."),
    threshold: float | None = Query(default=None, ge=0.0, le=1.0),
    filter: str = Query(
        default="all",
        pattern="^(all|flagged|illicit|missed|false_alarm)$",
    ),
    search: str | None = Query(default=None, description="Optional txId substring filter."),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    try:
        return get_store().query_timestep_transactions(
            time_step=t,
            model=model,
            threshold=threshold,
            filter_mode=filter,
            search_tx=search,
            page=page,
            page_size=page_size,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/transactions/{tx_id}", response_model=TransactionDetailResponse)
def transaction_detail(
    tx_id: int,
    model: str | None = Query(default=None),
) -> dict[str, Any]:
    try:
        return get_store().get_transaction_detail(tx_id=tx_id, model=model)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/transactions/{tx_id}/neighbors", response_model=NeighborsResponse)
def transaction_neighbors(
    tx_id: int,
    hops: int = Query(default=2, ge=1, le=2),
    max_nodes: int = Query(default=60, ge=5, le=150),
    model: str | None = Query(default=None),
) -> dict[str, Any]:
    try:
        return get_store().get_neighbors(tx_id=tx_id, hops=hops, max_nodes=max_nodes, model=model)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/models")
def list_models() -> dict[str, Any]:
    store = get_store()
    return {
        "n_trials_per_model": store.models_data["n_trials_per_model"],
        "eval_seeds": store.models_data["eval_seeds"],
        "default_model": store.default_model,
        "default_threshold": store.default_threshold,
        "ensemble_weights": store.models_data["ensemble_weights"],
        "val_thresholds": store.val_thresholds,
        "leaderboard": store.models_data["leaderboard"],
        "paired_bootstrap_tests_top3": store.models_data["paired_bootstrap_tests_top3"],
    }


@app.get("/models/{name}/curves", response_model=ModelsCurvesResponse)
def model_curves(name: str) -> dict[str, Any]:
    store = get_store()
    if name not in store.models_data["curves"]:
        raise HTTPException(status_code=404, detail=f"Model '{name}' not found.")
    c = store.models_data["curves"][name]
    return {
        "model": name,
        "family": store.model_families[name],
        "val_threshold": store.val_thresholds[name],
        "ece": c["ece"],
        "pr_curve": c["pr_curve"],
        "reliability_bins": c["reliability_bins"],
        "per_step": c["per_step"],
    }


@app.get("/drift")
def drift() -> dict[str, Any]:
    return get_store().drift_data


@app.get("/explain/summary")
def explain_summary() -> dict[str, Any]:
    return get_store().error_data


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> dict[str, Any]:
    try:
        return get_store().run_predict(tx_id=req.txId, features=req.features)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
