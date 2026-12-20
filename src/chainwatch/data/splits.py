"""Leakage-free temporal splitting utilities for Elliptic."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TemporalSplit:
    """Boolean masks for a single temporal train/eval split.

    `*_all_mask` covers every node (including unlabelled `-1`) in the time window for
    graph message passing; `*_labelled_mask` covers only labelled nodes (`0` or `1`)
    for supervised loss computation and metric evaluation.
    """

    name: str
    train_steps: tuple[int, int]
    eval_steps: tuple[int, int]
    train_all_mask: np.ndarray
    train_labelled_mask: np.ndarray
    eval_all_mask: np.ndarray
    eval_labelled_mask: np.ndarray

    def summary(self, labels: np.ndarray) -> dict[str, int | float | str]:
        train_y = labels[self.train_labelled_mask]
        eval_y = labels[self.eval_labelled_mask]
        return {
            "name": self.name,
            "train_steps": f"{self.train_steps[0]}-{self.train_steps[1]}",
            "eval_steps": f"{self.eval_steps[0]}-{self.eval_steps[1]}",
            "train_nodes_all": int(self.train_all_mask.sum()),
            "train_labelled": int(self.train_labelled_mask.sum()),
            "train_illicit": int((train_y == 1).sum()),
            "eval_nodes_all": int(self.eval_all_mask.sum()),
            "eval_labelled": int(self.eval_labelled_mask.sum()),
            "eval_illicit": int((eval_y == 1).sum()),
        }


def make_temporal_split(
    time_steps: np.ndarray,
    labels: np.ndarray,
    train_range: tuple[int, int],
    eval_range: tuple[int, int],
    name: str = "custom",
) -> TemporalSplit:
    """Build strictly causal temporal masks (`train_range[1] < eval_range[0]`)."""
    t_start, t_end = train_range
    e_start, e_end = eval_range
    if t_start > t_end or e_start > e_end:
        raise ValueError(f"Invalid step ranges: train={train_range}, eval={eval_range}")
    if t_end >= e_start:
        raise ValueError(
            f"Temporal leakage detected: train end ({t_end}) >= eval start ({e_start})"
        )

    is_labelled = (labels == 0) | (labels == 1)
    train_all = (time_steps >= t_start) & (time_steps <= t_end)
    eval_all = (time_steps >= e_start) & (time_steps <= e_end)

    return TemporalSplit(
        name=name,
        train_steps=(t_start, t_end),
        eval_steps=(e_start, e_end),
        train_all_mask=train_all,
        train_labelled_mask=train_all & is_labelled,
        eval_all_mask=eval_all,
        eval_labelled_mask=eval_all & is_labelled,
    )


def get_tuning_split(time_steps: np.ndarray, labels: np.ndarray) -> TemporalSplit:
    """Standard tuning split: train on steps 1–29, validate on steps 30–34."""
    return make_temporal_split(time_steps, labels, (1, 29), (30, 34), name="tuning_1_29_vs_30_34")


def get_primary_split(time_steps: np.ndarray, labels: np.ndarray) -> TemporalSplit:
    """Community-standard primary split: train on steps 1–34, test on steps 35–49."""
    return make_temporal_split(time_steps, labels, (1, 34), (35, 49), name="primary_1_34_vs_35_49")


def get_rolling_splits(
    time_steps: np.ndarray,
    labels: np.ndarray,
    eval_start: int = 35,
    eval_end: int = 49,
    mode: str = "expanding",
    window_size: int | None = None,
    label_delay: int = 1,
    step_stride: int = 1,
) -> list[TemporalSplit]:
    """Generate sequential rolling splits for drift adaptation experiments.

    When predicting step `t`, training labels are strictly restricted to `<= t - label_delay`.

    Args:
        time_steps: Per-node integer time steps.
        labels: Per-node integer labels (`1`, `0`, `-1`).
        eval_start: First evaluation time step.
        eval_end: Last evaluation time step (inclusive).
        mode: Either `"expanding"` (starts at step 1) or `"sliding"` (fixed `window_size`).
        window_size: Required when `mode == "sliding"`; number of training steps.
        label_delay: Minimum lag between last labelled training step and eval step (`>= 1`).
        step_stride: Number of eval steps per block (`1` evaluates one step at a time).
    """
    if label_delay < 1:
        raise ValueError("label_delay must be >= 1 to prevent same-step label leakage.")
    if mode not in {"expanding", "sliding"}:
        raise ValueError(f"Unsupported rolling mode: {mode}")
    if mode == "sliding" and (window_size is None or window_size < 1):
        raise ValueError("window_size >= 1 is required when mode='sliding'.")

    splits: list[TemporalSplit] = []
    for t in range(eval_start, eval_end + 1, step_stride):
        t_eval_end = min(t + step_stride - 1, eval_end)
        train_end = t - label_delay
        if train_end < 1:
            continue
        train_start = 1 if mode == "expanding" else max(1, train_end - int(window_size) + 1)
        splits.append(
            make_temporal_split(
                time_steps,
                labels,
                train_range=(train_start, train_end),
                eval_range=(t, t_eval_end),
                name=f"{mode}_t{t}_{t_eval_end}",
            )
        )
    return splits
