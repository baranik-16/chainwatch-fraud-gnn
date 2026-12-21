"""Comprehensive FastAPI endpoint tests covering demo-pack mode and live inference."""

from __future__ import annotations

import pytest
from api.main import app
from api.service import ChainWatchStore, get_store
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def test_health_and_overview(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["n_test_transactions"] == 67504
    assert body["n_models"] == 11
    assert body["default_model"] == "catboost"

    ov = client.get("/overview")
    assert ov.status_code == 200
    ov_data = ov.json()
    assert ov_data["dataset"]["n_nodes"] == 203769
    assert ov_data["headline_models"]["overall_best"]["model"] == "catboost"

    # Also verify `/api/...` prefix routing (used by Vercel Services ingress)
    r_prefixed = client.get("/api/health")
    assert r_prefixed.status_code == 200
    assert r_prefixed.json()["default_model"] == "catboost"
    assert client.get("/api/overview").status_code == 200


def test_timesteps_and_transaction_filters(client: TestClient) -> None:
    r = client.get("/timesteps")
    assert r.status_code == 200
    steps = r.json()
    assert len(steps) == 15
    assert steps[0]["time_step"] == 35
    assert steps[-1]["time_step"] == 49
    assert sum(1 for s in steps if s["is_shutdown_regime"]) == 7

    # Test all 5 filter modes + pagination on step 42
    for filt in ("all", "flagged", "illicit", "missed", "false_alarm"):
        rt = client.get(f"/timesteps/42/transactions?filter={filt}&page=1&page_size=15&threshold=0.64")
        assert rt.status_code == 200
        payload = rt.json()
        assert payload["stats"]["time_step"] == 42
        assert payload["filter"] == filt
        assert len(payload["items"]) <= 15

    # Invalid step returns 404
    assert client.get("/timesteps/99/transactions").status_code == 404


def test_transaction_detail_and_neighbors(client: TestClient) -> None:
    # Grab top flagged transaction in step 42
    rt = client.get("/timesteps/42/transactions?filter=flagged&page=1&page_size=1")
    tx_id = rt.json()["items"][0]["txId"]

    rd = client.get(f"/transactions/{tx_id}")
    assert rd.status_code == 200
    detail = rd.json()
    assert detail["txId"] == tx_id
    assert len(detail["model_votes"]) == 11
    assert len(detail["shap_contributors"]) == 8

    rn = client.get(f"/transactions/{tx_id}/neighbors?hops=2&max_nodes=40")
    assert rn.status_code == 200
    nbr = rn.json()
    assert nbr["center_txId"] == tx_id
    assert nbr["n_nodes"] >= 1
    assert any(n["is_center"] for n in nbr["nodes"])

    assert client.get("/transactions/999999999999").status_code == 404


def test_models_curves_drift_and_explain(client: TestClient) -> None:
    rm = client.get("/models")
    assert rm.status_code == 200
    assert len(rm.json()["leaderboard"]) == 11

    rc = client.get("/models/catboost/curves")
    assert rc.status_code == 200
    curves = rc.json()
    assert curves["model"] == "catboost"
    assert len(curves["pr_curve"]) > 10
    assert len(curves["reliability_bins"]) == 10
    assert len(curves["per_step"]) == 15

    assert client.get("/models/nonexistent_model/curves").status_code == 404

    rd = client.get("/drift")
    assert rd.status_code == 200
    assert len(rd.json()["adaptation_summary"]) == 6

    re = client.get("/explain/summary")
    assert re.status_code == 200
    assert "shap_summary" in re.json()


def test_predict_live_and_demo_pack_fallback(client: TestClient) -> None:
    rt = client.get("/timesteps/42/transactions?filter=illicit&page=1&page_size=1")
    tx_id = rt.json()["items"][0]["txId"]

    rp = client.post("/predict", json={"txId": tx_id})
    assert rp.status_code == 200
    data = rp.json()
    assert data["txId"] == tx_id
    assert data["risk_score"] is not None
    assert 0.0 <= data["risk_score"] <= 1.0

    # Verify demo-pack-only fallback cleanly without processed dataset / checkpoints
    demo_store = ChainWatchStore(allow_live=False)
    assert demo_store.mode == "demo_pack"
    fallback = demo_store.run_predict(tx_id=tx_id)
    assert fallback["live_inference_available"] is False
    assert fallback["mode"] == "demo_pack"
    assert fallback["risk_score"] is not None
    assert "demo-pack" in fallback["message"].lower()

    # Keep global cache intact
    assert get_store().default_model == "catboost"
