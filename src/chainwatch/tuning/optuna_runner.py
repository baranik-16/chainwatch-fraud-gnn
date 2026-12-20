"""Optuna search spaces, resumable SQLite studies, and unified model fit/predict runners."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import torch
from sklearn.metrics import average_precision_score

from chainwatch.data.graph import build_edge_index
from chainwatch.data.pipeline import FeatureGroup, ProcessedElliptic, fit_scale_features
from chainwatch.data.splits import TemporalSplit, get_primary_split, get_tuning_split
from chainwatch.models.classical import (
    PyTorchMLPClassifier,
    build_classical_model,
    predict_positive_proba,
)
from chainwatch.models.gnn_scratch import ScratchGAT, ScratchGCN, ScratchGraphSAGE
from chainwatch.models.hybrid import HybridGNNXGBoost
from chainwatch.models.temporal import EvolveGCNGRU
from chainwatch.training.gnn_trainer import (
    GNNTrainConfig,
    build_temporal_snapshots,
    predict_gnn_proba,
    predict_temporal_gnn,
    train_full_graph_gnn,
    train_temporal_gnn,
)
from chainwatch.utils.seed import seed_everything

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class PreparedDataCache:
    """Pre-scaled features, splits, edge indices, and temporal snapshots for fast tuning."""

    proc: ProcessedElliptic
    tune_split: TemporalSplit
    primary_split: TemporalSplit
    scaled: dict[tuple[str, FeatureGroup], np.ndarray]
    scalers: dict[tuple[str, FeatureGroup], Any]
    edges: dict[tuple[str, bool], torch.Tensor]
    snaps: dict[tuple[str, FeatureGroup], list[dict[str, Any]]]
    device: str

    @classmethod
    def build(cls, proc: ProcessedElliptic) -> PreparedDataCache:
        tune_split = get_tuning_split(proc.time_steps, proc.labels)
        primary_split = get_primary_split(proc.time_steps, proc.labels)
        device = "cuda" if torch.cuda.is_available() else "cpu"

        scaled: dict[tuple[str, FeatureGroup], np.ndarray] = {}
        scalers: dict[tuple[str, FeatureGroup], Any] = {}
        for split_name, sp in [("tune", tune_split), ("primary", primary_split)]:
            for fg in ("local", "full"):
                raw_x, _ = proc.select_features(fg)
                sx, sc = fit_scale_features(raw_x, sp.train_all_mask)
                scaled[(split_name, fg)] = sx
                scalers[(split_name, fg)] = sc

        edges: dict[tuple[str, bool], torch.Tensor] = {}
        for undir in (True, False):
            edges[("tune_tr", undir)] = build_edge_index(
                proc.edge_index, proc.time_steps, allowed_steps=set(range(1, 30)), undirected=undir
            )
            edges[("tune_val", undir)] = build_edge_index(
                proc.edge_index, proc.time_steps, allowed_steps=set(range(30, 35)), undirected=undir
            )
            edges[("prim_tr", undir)] = build_edge_index(
                proc.edge_index, proc.time_steps, allowed_steps=set(range(1, 35)), undirected=undir
            )
            edges[("prim_te", undir)] = build_edge_index(
                proc.edge_index, proc.time_steps, allowed_steps=set(range(35, 50)), undirected=undir
            )

        snaps: dict[tuple[str, FeatureGroup], list[dict[str, Any]]] = {}
        for fg in ("local", "full"):
            snaps[("tune", fg)] = build_temporal_snapshots(
                scaled[("tune", fg)], proc.labels, proc.time_steps, proc.edge_index, max_step=34, undirected=True
            )
            snaps[("primary", fg)] = build_temporal_snapshots(
                scaled[("primary", fg)], proc.labels, proc.time_steps, proc.edge_index, max_step=49, undirected=True
            )

        return cls(
            proc=proc,
            tune_split=tune_split,
            primary_split=primary_split,
            scaled=scaled,
            scalers=scalers,
            edges=edges,
            snaps=snaps,
            device=device,
        )


def suggest_params(model_name: str, trial: optuna.Trial) -> dict[str, Any]:
    """Define clean, principled hyperparameter search spaces for all 10 models."""
    if model_name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600, step=50),
            "max_depth": trial.suggest_categorical("max_depth", [None, 14, 22, 32]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.25]),
            "class_weight": trial.suggest_categorical(
                "class_weight", ["balanced", "balanced_subsample", None]
            ),
        }

    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 650, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 15.0, log=True),
            "scale_pos_weight_mult": trial.suggest_float("scale_pos_weight_mult", 0.2, 1.5),
        }

    if model_name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 650, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 15, 95),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 15.0, log=True),
            "use_class_weight": trial.suggest_categorical("use_class_weight", [True, False]),
        }

    if model_name == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 300, 750, step=50),
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            "use_class_weight": trial.suggest_categorical("use_class_weight", [True, False]),
        }

    if model_name == "mlp":
        return {
            "hidden_1": trial.suggest_categorical("hidden_1", [128, 256, 384]),
            "hidden_2": trial.suggest_categorical("hidden_2", [64, 128, 192]),
            "dropout": trial.suggest_float("dropout", 0.1, 0.5),
            "lr": trial.suggest_float("lr", 3e-4, 4e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
            "use_class_weight": trial.suggest_categorical("use_class_weight", [True, False]),
        }

    if model_name in {"scratch_gcn", "scratch_gat", "scratch_sage"}:
        p: dict[str, Any] = {
            "feature_group": trial.suggest_categorical("feature_group", ["local", "full"]),
            "hidden_channels": trial.suggest_categorical("hidden_channels", [64, 128, 192]),
            "num_layers": trial.suggest_int("num_layers", 1, 3),
            "dropout": trial.suggest_float("dropout", 0.15, 0.55),
            "lr": trial.suggest_float("lr", 5e-4, 8e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 5e-3, log=True),
            "residual": trial.suggest_categorical("residual", [True, False]),
            "raw_skip": trial.suggest_categorical("raw_skip", [True, False]),
            "undirected": trial.suggest_categorical("undirected", [True, False]),
            "pos_weight_scale": trial.suggest_float("pos_weight_scale", 0.25, 1.25),
        }
        if model_name == "scratch_gat":
            p["heads"] = trial.suggest_categorical("heads", [2, 4])
            p["attn_dropout"] = trial.suggest_float("attn_dropout", 0.0, 0.4)
        return p

    if model_name == "hybrid_sage_xgb":
        return {
            "feature_group": trial.suggest_categorical("feature_group", ["local", "full"]),
            "hidden_channels": trial.suggest_categorical("hidden_channels", [64, 128]),
            "gnn_dropout": trial.suggest_float("gnn_dropout", 0.2, 0.5),
            "gnn_lr": trial.suggest_float("gnn_lr", 1e-3, 5e-3, log=True),
            "xgb_n_estimators": trial.suggest_int("xgb_n_estimators", 250, 550, step=50),
            "xgb_max_depth": trial.suggest_int("xgb_max_depth", 4, 8),
            "xgb_lr": trial.suggest_float("xgb_lr", 0.02, 0.12, log=True),
            "xgb_colsample": trial.suggest_float("xgb_colsample", 0.45, 0.9),
            "xgb_reg_lambda": trial.suggest_float("xgb_reg_lambda", 1.0, 12.0, log=True),
            "scale_pos_weight_mult": trial.suggest_float("scale_pos_weight_mult", 0.25, 1.3),
        }

    if model_name == "temporal_evolve_gcn_gru":
        return {
            "feature_group": trial.suggest_categorical("feature_group", ["local", "full"]),
            "hidden_channels": trial.suggest_categorical("hidden_channels", [64, 128]),
            "gru_hidden": trial.suggest_categorical("gru_hidden", [32, 64]),
            "dropout": trial.suggest_float("dropout", 0.15, 0.5),
            "lr": trial.suggest_float("lr", 5e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 5e-3, log=True),
            "pos_weight_scale": trial.suggest_float("pos_weight_scale", 0.25, 1.25),
        }

    raise ValueError(f"Unsupported model for tuning: {model_name}")


def fit_and_predict_model(
    model_name: str,
    params: dict[str, Any],
    cache: PreparedDataCache,
    split_mode: str = "tune",  # "tune" (1-29 -> 30-34) or "primary" (1-34 -> 35-49)
    seed: int = 42,
    trial: optuna.Trial | None = None,
    fixed_epochs: int | None = None,
    return_all_eval_nodes: bool = False,
) -> dict[str, Any]:
    """Train `model_name` with `params` on `split_mode` and return probs, timing, and fitted model.

    When `return_all_eval_nodes=True` (used for final test export), also returns
    probabilities for ALL nodes in `eval_all_mask` (including unlabelled nodes in steps 35-49).
    """
    seed_everything(seed)
    sp = cache.tune_split if split_mode == "tune" else cache.primary_split
    is_tune = split_mode == "tune"

    # Classical tabular models always use full features (best feature group from Phase 3)
    if model_name in {"random_forest", "xgboost", "lightgbm", "catboost", "mlp"}:
        sx = cache.scaled[(split_mode, "full")]
        x_tr = sx[sp.train_labelled_mask]
        y_tr = cache.proc.labels[sp.train_labelled_mask]
        x_ev = sx[sp.eval_labelled_mask]
        y_ev = cache.proc.labels[sp.eval_labelled_mask]

        n_pos = max(1, int((y_tr == 1).sum()))
        n_neg = max(1, int((y_tr == 0).sum()))
        base_ratio = n_neg / n_pos

        overrides = dict(params)
        use_cw = True
        if model_name == "random_forest":
            use_cw = overrides.get("class_weight") is not None
        elif model_name == "xgboost":
            mult = float(overrides.pop("scale_pos_weight_mult", 1.0))
            overrides["scale_pos_weight"] = base_ratio * mult
        elif model_name in {"lightgbm", "catboost"}:
            use_cw = bool(overrides.pop("use_class_weight", True))
        elif model_name == "mlp":
            h1 = int(overrides.pop("hidden_1", 256))
            h2 = int(overrides.pop("hidden_2", 128))
            use_cw = bool(overrides.pop("use_class_weight", True))
            overrides["hidden_dims"] = (h1, h2)
            overrides["epochs"] = 40 if is_tune else (fixed_epochs or 30)
            overrides["patience"] = 8

        model = build_classical_model(
            model_name, seed=seed, y_train=y_tr, use_class_weight=use_cw, overrides=overrides
        )
        t0 = time.perf_counter()
        if isinstance(model, PyTorchMLPClassifier):
            if is_tune:
                model.fit(x_tr, y_tr, x_val=x_ev, y_val=y_ev)
            else:
                model.fit(x_tr, y_tr)
        else:
            model.fit(x_tr, y_tr)
        train_sec = time.perf_counter() - t0

        t_inf0 = time.perf_counter()
        probs_lab = predict_positive_proba(model, x_ev)
        infer_sec = time.perf_counter() - t_inf0
        infer_ms_per_10k = (infer_sec / max(1, len(x_ev))) * 10000.0 * 1000.0

        out: dict[str, Any] = {
            "probs_labelled": probs_lab,
            "y_labelled": y_ev,
            "train_seconds": train_sec,
            "infer_ms_per_10k": infer_ms_per_10k,
            "best_epoch": 0,
            "model": model,
        }
        if return_all_eval_nodes:
            out["probs_all_eval"] = predict_positive_proba(model, sx[sp.eval_all_mask])
        return out

    # From-scratch static GNNs
    if model_name in {"scratch_gcn", "scratch_gat", "scratch_sage"}:
        fg: FeatureGroup = params.get("feature_group", "local")
        undir = bool(params.get("undirected", True))
        sx = cache.scaled[(split_mode, fg)]
        tr_e = cache.edges[("tune_tr" if is_tune else "prim_tr", undir)]
        ev_e = cache.edges[("tune_val" if is_tune else "prim_te", undir)]

        common = {
            "in_channels": sx.shape[1],
            "hidden_channels": int(params["hidden_channels"]),
            "num_layers": int(params["num_layers"]),
            "dropout": float(params["dropout"]),
            "norm": "layer",
            "residual": bool(params["residual"]),
            "raw_skip": bool(params["raw_skip"]),
        }
        if model_name == "scratch_gcn":
            gnn = ScratchGCN(**common)
        elif model_name == "scratch_gat":
            gnn = ScratchGAT(
                **common,
                heads=int(params.get("heads", 4)),
                attn_dropout=float(params.get("attn_dropout", 0.2)),
            )
        else:
            gnn = ScratchGraphSAGE(**common)

        ep = 160 if is_tune else max(25, int(fixed_epochs or 100))
        tr_cfg = GNNTrainConfig(
            lr=float(params["lr"]),
            weight_decay=float(params["weight_decay"]),
            epochs=ep,
            patience=28 if is_tune else ep,
            pos_weight_scale=float(params.get("pos_weight_scale", 1.0)),
            eval_every=2,
            seed=seed,
        )
        res = train_full_graph_gnn(
            model=gnn,
            x=sx,
            labels=cache.proc.labels,
            train_edge_index=tr_e,
            train_labelled_mask=sp.train_labelled_mask,
            val_edge_index=ev_e if is_tune else None,
            val_labelled_mask=sp.eval_labelled_mask if is_tune else None,
            config=tr_cfg,
            device=cache.device,
            trial=trial,
        )

        t_inf0 = time.perf_counter()
        probs_lab = predict_gnn_proba(res.model, sx, ev_e, mask=sp.eval_labelled_mask)
        infer_sec = time.perf_counter() - t_inf0
        n_eval_nodes = int(sp.eval_all_mask.sum())
        infer_ms_per_10k = (infer_sec / max(1, n_eval_nodes)) * 10000.0 * 1000.0

        out = {
            "probs_labelled": probs_lab,
            "y_labelled": cache.proc.labels[sp.eval_labelled_mask],
            "train_seconds": res.train_seconds,
            "infer_ms_per_10k": infer_ms_per_10k,
            "best_epoch": res.best_epoch,
            "model": res.model,
        }
        if return_all_eval_nodes:
            out["probs_all_eval"] = predict_gnn_proba(res.model, sx, ev_e, mask=sp.eval_all_mask)
        return out

    # Hybrid ScratchGraphSAGE + XGBoost
    if model_name == "hybrid_sage_xgb":
        fg = params.get("feature_group", "local")
        sx = cache.scaled[(split_mode, fg)]
        tr_e = cache.edges[("tune_tr" if is_tune else "prim_tr", True)]
        ev_e = cache.edges[("tune_val" if is_tune else "prim_te", True)]
        y_tr = cache.proc.labels[sp.train_labelled_mask]
        base_ratio = max(1, int((y_tr == 0).sum())) / max(1, int((y_tr == 1).sum()))
        mult = float(params.get("scale_pos_weight_mult", 1.0))

        hyb = HybridGNNXGBoost(
            hidden_channels=int(params["hidden_channels"]),
            num_layers=2,
            dropout=float(params["gnn_dropout"]),
            gnn_epochs=90 if is_tune else 80,
            gnn_lr=float(params["gnn_lr"]),
            xgb_params={
                "n_estimators": int(params["xgb_n_estimators"]),
                "max_depth": int(params["xgb_max_depth"]),
                "learning_rate": float(params["xgb_lr"]),
                "colsample_bytree": float(params["xgb_colsample"]),
                "reg_lambda": float(params["xgb_reg_lambda"]),
                "scale_pos_weight": base_ratio * mult,
            },
            seed=seed,
        )
        hyb.fit(
            sx,
            cache.proc.labels,
            tr_e,
            sp.train_labelled_mask,
            ev_e if is_tune else None,
            sp.eval_labelled_mask if is_tune else None,
        )
        t_inf0 = time.perf_counter()
        probs_lab = hyb.predict_proba(sx, ev_e, sp.eval_labelled_mask)
        infer_sec = time.perf_counter() - t_inf0
        infer_ms_per_10k = (infer_sec / max(1, int(sp.eval_all_mask.sum()))) * 10000.0 * 1000.0

        out = {
            "probs_labelled": probs_lab,
            "y_labelled": cache.proc.labels[sp.eval_labelled_mask],
            "train_seconds": hyb.train_seconds_,
            "infer_ms_per_10k": infer_ms_per_10k,
            "best_epoch": 80,
            "model": hyb,
        }
        if return_all_eval_nodes:
            out["probs_all_eval"] = hyb.predict_proba(sx, ev_e, sp.eval_all_mask)
        return out

    # Temporal EvolveGCNGRU
    if model_name == "temporal_evolve_gcn_gru":
        fg = params.get("feature_group", "local")
        snaps = cache.snaps[(split_mode, fg)]
        in_c = snaps[0]["x"].shape[1]
        t_model = EvolveGCNGRU(
            in_channels=in_c,
            hidden_channels=int(params["hidden_channels"]),
            gru_hidden=int(params["gru_hidden"]),
            dropout=float(params["dropout"]),
            raw_skip=True,
        )
        ep = 100 if is_tune else max(25, int(fixed_epochs or 80))
        tr_cfg = GNNTrainConfig(
            lr=float(params["lr"]),
            weight_decay=float(params["weight_decay"]),
            epochs=ep,
            patience=22 if is_tune else ep,
            pos_weight_scale=float(params.get("pos_weight_scale", 1.0)),
            eval_every=2,
            seed=seed,
        )
        res = train_temporal_gnn(
            model=t_model,
            snapshots=snaps,
            train_end_step=29 if is_tune else 34,
            val_range=(30, 34) if is_tune else None,
            config=tr_cfg,
            device=cache.device,
            trial=trial,
        )
        eval_range = (30, 34) if is_tune else (35, 49)
        t_inf0 = time.perf_counter()
        _, y_ev, probs_lab = predict_temporal_gnn(res.model, snaps, eval_range)
        infer_sec = time.perf_counter() - t_inf0
        infer_ms_per_10k = (infer_sec / max(1, int(sp.eval_all_mask.sum()))) * 10000.0 * 1000.0

        out = {
            "probs_labelled": probs_lab,
            "y_labelled": y_ev,
            "train_seconds": res.train_seconds,
            "infer_ms_per_10k": infer_ms_per_10k,
            "best_epoch": res.best_epoch,
            "model": res.model,
        }
        if return_all_eval_nodes:
            dev = next(res.model.parameters()).device
            res.model.eval()
            with torch.no_grad():
                dev_snaps = [(s["x"].to(dev), s["edge_index"].to(dev)) for s in snaps[: eval_range[1]]]
                logits_list = res.model.forward_sequence(dev_snaps)
            all_p = np.concatenate(
                [torch.sigmoid(logits_list[t - 1]).cpu().numpy() for t in range(eval_range[0], eval_range[1] + 1)]
            )
            out["probs_all_eval"] = all_p.astype(np.float64)
        return out

    raise ValueError(f"Unknown model: {model_name}")


def run_optuna_study(
    model_name: str,
    cache: PreparedDataCache,
    storage_url: str,
    n_trials: int = 30,
    seed: int = 42,
) -> optuna.Study:
    """Create or resume an Optuna TPE study optimizing validation PR-AUC (steps 30-34)."""
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=16)
    study = optuna.create_study(
        study_name=f"chainwatch_{model_name}",
        storage=storage_url,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    completed_or_pruned = len(
        [t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)]
    )
    remaining = max(0, n_trials - completed_or_pruned)
    if remaining == 0:
        return study

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(model_name, trial)
        res = fit_and_predict_model(
            model_name=model_name,
            params=params,
            cache=cache,
            split_mode="tune",
            seed=seed,
            trial=trial,
        )
        trial.set_user_attr("best_epoch", int(res["best_epoch"]))
        return float(average_precision_score(res["y_labelled"], res["probs_labelled"]))

    study.optimize(objective, n_trials=remaining, show_progress_bar=False)
    return study
