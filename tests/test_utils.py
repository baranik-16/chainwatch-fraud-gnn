"""Unit tests for core seeding, logging, and YAML configuration utilities."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from chainwatch.utils.config import deep_merge, get_project_root, load_config, save_config
from chainwatch.utils.logging import get_logger
from chainwatch.utils.seed import seed_everything


def test_seed_everything_reproducible() -> None:
    seed_everything(123)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.rand(5)
    th_a = torch.rand(5)

    seed_everything(123)
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.rand(5)
    th_b = torch.rand(5)

    assert py_a == py_b
    assert np.allclose(np_a, np_b)
    assert torch.allclose(th_a, th_b)


def test_load_and_save_config(tmp_path: Path) -> None:
    root = get_project_root()
    base = load_config(root / "configs" / "base.yaml")
    assert base["project"]["seed"] == 42
    assert base["splits"]["final_train_end"] == 34
    assert base["splits"]["test_start"] == 35

    override_path = tmp_path / "override.yaml"
    save_config({"project": {"seed": 99}, "extra": {"flag": True}}, override_path)
    merged = load_config(override_path, base_config_path=root / "configs" / "base.yaml")
    assert merged["project"]["seed"] == 99
    assert merged["project"]["name"] == "chainwatch"
    assert merged["extra"]["flag"] is True


def test_deep_merge_does_not_mutate() -> None:
    a = {"nested": {"x": 1}}
    b = {"nested": {"y": 2}}
    c = deep_merge(a, b)
    assert c == {"nested": {"x": 1, "y": 2}}
    assert a == {"nested": {"x": 1}}


def test_load_missing_config_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("configs/does_not_exist.yaml")


def test_logger_writes_to_file(tmp_path: Path) -> None:
    log_file = tmp_path / "test.log"
    logger = get_logger("chainwatch.test", level=logging.INFO, log_file=log_file)
    logger.info("hello chainwatch")
    for handler in logger.handlers:
        handler.flush()
    assert "hello chainwatch" in log_file.read_text(encoding="utf-8")
