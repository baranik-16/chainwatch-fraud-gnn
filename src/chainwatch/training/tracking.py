"""Local MLflow experiment tracking helper (git-ignored file store)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from chainwatch.utils.config import get_project_root


@contextmanager
def mlflow_run(
    experiment_name: str,
    run_name: str,
    params: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
) -> Iterator[Any]:
    """Context manager logging params/metrics into local `./mlruns`."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlruns_dir = get_project_root() / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    db_path = (mlruns_dir / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        if tags:
            mlflow.set_tags(tags)
        if params:
            clean_params = {
                k: (str(v) if not isinstance(v, (int, float, str, bool)) else v)
                for k, v in params.items()
            }
            mlflow.log_params(clean_params)
        yield mlflow
        _ = run


def log_artifact_if_exists(mlflow_mod: Any, path: Path | str) -> None:
    p = Path(path)
    if p.exists():
        mlflow_mod.log_artifact(str(p))
