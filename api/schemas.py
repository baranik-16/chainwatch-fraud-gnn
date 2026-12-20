"""Pydantic v2 response & request schemas for the ChainWatch FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str = "1.0.0"
    mode: Literal["full_live", "demo_pack"]
    live_inference_available: bool
    n_test_transactions: int
    n_test_edges: int
    n_models: int
    default_model: str
    default_threshold: float


class TimestepSummaryItem(BaseModel):
    time_step: int
    n_nodes: int
    n_labelled: int
    n_illicit: int
    illicit_rate_labelled: float
    is_shutdown_regime: bool
    local_mean_psi: float
    agg_mean_psi: float
    all_mean_psi: float
    embedding_mean_ks: float
    static_pr_auc: float
    static_illicit_f1: float
    adaptive_pr_auc: float
    flagged_count_default: int


class TransactionRow(BaseModel):
    txId: int
    time_step: int
    label: int  # 1=illicit, 0=licit, -1=unknown
    label_text: Literal["illicit", "licit", "unknown"]
    risk_score: float
    flagged: bool
    outcome: Literal["tp", "fp", "fn", "tn", "unknown"]
    in_degree: int
    out_degree: int
    total_degree: int
    nbr_illicit_count: int
    nbr_licit_count: int
    model_votes_flagged: int
    total_models: int


class TimestepThresholdStats(BaseModel):
    time_step: int
    model: str
    threshold: float
    n_total: int
    n_labelled: int
    n_illicit: int
    n_flagged_total: int
    n_flagged_labelled: int
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    illicit_f1: float


class TimestepTransactionsResponse(BaseModel):
    stats: TimestepThresholdStats
    filter: str
    total_matching: int
    page: int
    page_size: int
    total_pages: int
    items: list[TransactionRow]


class ShapContribution(BaseModel):
    feature: str
    group: Literal["local", "agg"]
    shap_value: float


class ModelVote(BaseModel):
    model: str
    family: str
    risk_score: float
    threshold: float
    flagged: bool


class TransactionDetailResponse(BaseModel):
    txId: int
    time_step: int
    label: int
    label_text: Literal["illicit", "licit", "unknown"]
    primary_model: str
    risk_score: float
    threshold: float
    flagged: bool
    outcome: Literal["tp", "fp", "fn", "tn", "unknown"]
    in_degree: int
    out_degree: int
    total_degree: int
    nbr_illicit_count: int
    nbr_licit_count: int
    model_votes: list[ModelVote]
    shap_source: Literal["node_exact", "global_fallback"]
    shap_contributors: list[ShapContribution]


class NeighborNode(BaseModel):
    txId: int
    label: int
    label_text: Literal["illicit", "licit", "unknown"]
    risk_score: float
    hop: int
    degree: int
    is_center: bool


class NeighborEdge(BaseModel):
    source: int
    target: int


class NeighborsResponse(BaseModel):
    center_txId: int
    time_step: int
    hops: int
    n_nodes: int
    n_edges: int
    truncated: bool
    nodes: list[NeighborNode]
    edges: list[NeighborEdge]


class PredictRequest(BaseModel):
    txId: int | None = Field(default=None, description="Existing Elliptic txId to score live.")
    features: list[float] | None = Field(
        default=None,
        description="Optional raw 165-dimensional feature vector (93 local + 72 agg).",
    )


class PredictResponse(BaseModel):
    live_inference_available: bool
    mode: Literal["full_live", "demo_pack"]
    model: str
    threshold: float
    txId: int | None = None
    risk_score: float | None = None
    flagged: bool | None = None
    latency_ms: float | None = None
    shap_contributors: list[ShapContribution] = Field(default_factory=list)
    message: str


class ModelsCurvesResponse(BaseModel):
    model: str
    family: str
    val_threshold: float
    ece: float
    pr_curve: list[dict[str, float]]
    reliability_bins: list[dict[str, Any]]
    per_step: list[dict[str, Any]]
