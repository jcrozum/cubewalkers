"""Helpers for runtime forced node clamps (no NVRTC rebuild).

Permanent and timed ``0``/``1`` clamps are applied via kernel arguments
``clamp_active`` / ``clamp_value``. Prefer these over baking an
:class:`~cubewalkers.experiment.Experiment` into the kernel when you need many
distinct intervention sets on the same network.

Compile-time ``Experiment`` remains for edgetic control, unforced ``Node*``
overrides, and arbitrary rule expressions.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from io import StringIO
from typing import TYPE_CHECKING

import cupy as cp  # type: ignore
import numpy as np

if TYPE_CHECKING:
    from cubewalkers.experiment import Experiment

# (node_index, t_start, t_end, value) with t_end == inf meaning unbounded.
ClampIntervalIndex = tuple[int, float, float, int]
# (node_name, t_start, t_end, value)
ClampInterval = tuple[str, float | int, float | int, int]

_BOOL_CONST_RE = re.compile(r"^[01]$")


def _as_float_bound(x: float | int | str) -> float:
    if isinstance(x, str):
        s = x.strip().lower()
        if s == "inf":
            return math.inf
        return float(s)
    return float(x)


def _validate_bit(value: int, *, context: str) -> int:
    v = int(value)
    if v not in (0, 1):
        raise ValueError(f"{context}: clamp value must be 0 or 1, got {value!r}")
    return v


def permanent_clamps_to_intervals(
    clamps: Mapping[str, int] | Sequence[tuple[str, int]] | None,
) -> list[ClampInterval]:
    """Expand permanent clamps to intervals ``[0, inf)``."""
    if not clamps:
        return []
    if isinstance(clamps, Mapping):
        items: Iterable[tuple[str, int]] = clamps.items()
    else:
        items = clamps
    out: list[ClampInterval] = []
    for node, value in items:
        out.append((str(node), 0.0, math.inf, _validate_bit(value, context=str(node))))
    return out


def normalize_clamp_intervals(
    intervals: Sequence[ClampInterval] | None,
) -> list[ClampInterval]:
    """Validate and normalize named clamp intervals."""
    if not intervals:
        return []
    out: list[ClampInterval] = []
    for node, t0, t1, value in intervals:
        ti = _as_float_bound(t0)
        tf = _as_float_bound(t1)
        if tf < ti:
            raise ValueError(
                f"clamp interval for {node!r}: t_end={tf} < t_start={ti}"
            )
        out.append(
            (str(node), ti, tf, _validate_bit(value, context=str(node)))
        )
    _reject_overlapping_named(out)
    return out


def merge_clamps(
    clamps: Mapping[str, int] | Sequence[tuple[str, int]] | None = None,
    clamp_intervals: Sequence[ClampInterval] | None = None,
) -> list[ClampInterval]:
    """Merge permanent ``clamps`` with ``clamp_intervals``.

    Permanent clamps become ``[0, inf)`` intervals listed first. Timed intervals
    follow. Overlaps on the same node (including permanent vs timed) raise
    ``ValueError``.
    """
    merged = permanent_clamps_to_intervals(clamps) + normalize_clamp_intervals(
        clamp_intervals
    )
    _reject_overlapping_named(merged)
    return merged


def _intervals_overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    # Active when ti <= t <= tf (inclusive). Empty if tf < ti already rejected.
    return a0 <= b1 and b0 <= a1


def _reject_overlapping_named(intervals: Sequence[ClampInterval]) -> None:
    by_node: dict[str, list[tuple[float, float]]] = {}
    for node, t0, t1, _value in intervals:
        t0f, t1f = float(t0), float(t1)
        for u0, u1 in by_node.get(node, []):
            if _intervals_overlap(t0f, t1f, u0, u1):
                raise ValueError(
                    f"overlapping clamp intervals for node {node!r}: "
                    f"[{t0f}, {t1f}] overlaps [{u0}, {u1}]"
                )
        by_node.setdefault(node, []).append((t0f, t1f))


def resolve_intervals(
    intervals: Sequence[ClampInterval],
    vardict: Mapping[str, int],
) -> list[ClampIntervalIndex]:
    """Map named intervals to node indices; unknown names raise ``KeyError``."""
    resolved: list[ClampIntervalIndex] = []
    for node, t0, t1, value in intervals:
        if node not in vardict:
            raise KeyError(f"clamp node {node!r} not in model varnames")
        resolved.append((vardict[node], float(t0), float(t1), int(value)))
    return resolved


def fill_clamp_arrays_at_t(
    n_nodes: int,
    intervals: Sequence[ClampIntervalIndex],
    t: int,
    *,
    active: np.ndarray,
    value: np.ndarray,
) -> None:
    """Fill length-``N`` host bool arrays for timestep ``t`` (in-place)."""
    active.fill(False)
    value.fill(False)
    tf = float(t)
    for idx, t0, t1, bit in intervals:
        if t0 <= tf <= t1:
            active[idx] = True
            value[idx] = bool(bit)


def allocate_clamp_buffers(
    n_nodes: int,
) -> tuple[np.ndarray, np.ndarray, cp.NDArray, cp.NDArray]:
    """Host + device bool buffers of shape ``(N,)`` for runtime clamps."""
    host_active = np.zeros(n_nodes, dtype=np.bool_)
    host_value = np.zeros(n_nodes, dtype=np.bool_)
    device_active: cp.NDArray = cp.zeros(n_nodes, dtype=cp.bool_)  # type: ignore
    device_value: cp.NDArray = cp.zeros(n_nodes, dtype=cp.bool_)  # type: ignore
    return host_active, host_value, device_active, device_value


def sync_clamp_buffers(
    intervals: Sequence[ClampIntervalIndex],
    t: int,
    host_active: np.ndarray,
    host_value: np.ndarray,
    device_active: cp.NDArray,
    device_value: cp.NDArray,
) -> tuple[cp.NDArray, cp.NDArray]:
    """Update device clamp arrays for timestep ``t``."""
    fill_clamp_arrays_at_t(
        len(host_active), intervals, t, active=host_active, value=host_value
    )
    device_active.set(host_active)
    device_value.set(host_value)
    return device_active, device_value


def inactive_clamp_buffers(n_nodes: int) -> tuple[cp.NDArray, cp.NDArray]:
    """Device arrays with no clamps active (for call sites without a schedule)."""
    device_active: cp.NDArray = cp.zeros(n_nodes, dtype=cp.bool_)  # type: ignore
    device_value: cp.NDArray = cp.zeros(n_nodes, dtype=cp.bool_)  # type: ignore
    return device_active, device_value


def intervals_from_simple_experiment(experiment: Experiment) -> list[ClampInterval]:
    """Convert a forced constant ``0``/``1`` node Experiment into clamp intervals.

    Reconstructs intervals from ``Experiment.overrides`` / force-update metadata.
    Accepts only forced constant ``0``/``1`` node controls. Raises ``ValueError``
    for edgetic control, unforced ``Node*``, or non-constant override rules.

    For a more reliable path from source text, use
    :func:`parse_simple_experiment_string`.
    """
    if experiment.edge_subs:
        raise ValueError(
            "intervals_from_simple_experiment: edgetic control is not supported "
            "at runtime"
        )

    intervals: list[ClampInterval] = []
    window_re = re.compile(
        r"\(t__reserved\s*>=\s*([^)\s]+)\s*&&\s*t__reserved\s*<=\s*([^)\s]+)\)"
        r"\s*&&\s*\(([^)]*)\)"
    )

    for node, force_str in experiment.force_update_time_strings.items():
        if force_str.strip() == "false":
            raise ValueError(
                f"intervals_from_simple_experiment: unforced clamp on {node!r} "
                f"is not supported at runtime"
            )
        override = experiment.overrides[node]
        matches = window_re.findall(override)
        if not matches:
            raise ValueError(
                f"intervals_from_simple_experiment: cannot parse override for {node!r}"
            )
        for ti_s, tf_s, rule in matches:
            rule_c = rule.strip()
            if not _BOOL_CONST_RE.match(rule_c):
                raise ValueError(
                    f"intervals_from_simple_experiment: non-constant rule "
                    f"{rule_c!r} on {node!r}"
                )
            # Experiment maps tf=="inf" to t__reserved ("one more timestep")
            ti = 0.0 if ti_s.strip() == "t__reserved" else float(ti_s)
            tf = math.inf if tf_s.strip() == "t__reserved" else float(tf_s)
            intervals.append((node, ti, tf, int(rule_c)))

    _reject_overlapping_named(intervals)
    return intervals


def parse_simple_experiment_string(override_string: str) -> list[ClampInterval]:
    """Parse ``Node,ti,tf,0|1`` lines into clamp intervals (forced only)."""
    intervals: list[ClampInterval] = []
    for raw in StringIO(override_string):
        s = raw.lstrip()
        if not s.strip() or s[0] == "#":
            continue
        parts = [x.strip() for x in s.split(",")]
        if len(parts) != 4:
            raise ValueError(f"expected Node,ti,tf,value; got {raw!r}")
        varname, ti_s, tf_s, rule = parts
        if "-->" in varname:
            raise ValueError(f"edgetic control not supported at runtime: {varname!r}")
        if varname.endswith("*"):
            raise ValueError(f"unforced clamp not supported at runtime: {varname!r}")
        rule_c = rule.strip()
        if not _BOOL_CONST_RE.match(rule_c):
            raise ValueError(f"non-constant clamp rule not supported: {rule!r}")
        ti = _as_float_bound(ti_s)
        tf = _as_float_bound(tf_s)
        intervals.append((varname, ti, tf, int(rule_c)))
    _reject_overlapping_named(intervals)
    return intervals
