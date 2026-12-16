"""Compare simulate_ensemble runtime across threads_per_block shapes.

``threads_per_block`` is ``(walkers, nodes)`` = CUDA ``(x, y)``.

Usage (from repo root, GPU + CuPy required)::

    python cubewalkers/dev/compare_threads_per_block.py
    python cubewalkers/dev/compare_threads_per_block.py --N 200 --W 4096 --T 200
"""

from __future__ import annotations

import argparse

import cubewalkers as cw
from cupyx.profiler import benchmark

DEFAULT_CANDIDATES: list[tuple[int, int]] = [
    (32, 1),
    (64, 1),
    (128, 1),
    (256, 1),
    (32, 2),
    (32, 4),
    (64, 4),
    (128, 2),
    (32, 8),
    (32, 16),
    (32, 32),  # library default
    (1, 32),
    (1, 64),
    (1, 128),
    (1, 256),
]

def make_rules(n: int) -> str:
    """Build a simple cyclic Boolean network with ``n`` nodes (X0..X{n-1})."""
    lines = []
    for i in range(n):
        a, b, c = f"X{i}", f"X{(i + 1) % n}", f"X{(i + 2) % n}"
        if i % 3 == 0:
            lines.append(f"{a}*={b}")
        elif i % 3 == 1:
            lines.append(f"{a}*={b} or {c}")
        else:
            lines.append(f"{a}*={b} and not {c}")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark CubeWalkers threads_per_block=(w, n) shapes."
    )
    p.add_argument("--N", type=int, default=200, help="Number of nodes")
    p.add_argument("--W", type=int, default=2048, help="Number of walkers")
    p.add_argument("--T", type=int, default=100, help="Number of timesteps")
    p.add_argument("--n-repeat", type=int, default=5, help="Timed repeats per shape")
    p.add_argument("--n-warmup", type=int, default=1, help="Warmup runs per shape")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    model = cw.Model(make_rules(args.N), n_time_steps=args.T, n_walkers=args.W)
    # Compile / allocate once before the sweep.
    model.simulate_ensemble(averages_only=True, threads_per_block=(32, 32))

    baseline_ms: float | None = None
    rows: list[tuple[tuple[int, int], int, float, float]] = []

    for tpb in DEFAULT_CANDIDATES:
        tw, tn = tpb
        if tw * tn > 1024:
            continue

        result = benchmark(
            model.simulate_ensemble,
            kwargs={"averages_only": True, "threads_per_block": tpb},
            n_repeat=args.n_repeat,
            n_warmup=args.n_warmup,
        )
        # gpu_times is (n_devices, n_repeat) in seconds
        mean_ms = float(result.gpu_times.mean()) * 1e3
        if tpb == (32, 32):
            baseline_ms = mean_ms
        rows.append((tpb, tw * tn, mean_ms))

    if baseline_ms is None or baseline_ms <= 0:
        baseline_ms = rows[-1][2] if rows else 1.0

    ranked = [
        (tpb, nthreads, mean_ms, mean_ms / baseline_ms)
        for tpb, nthreads, mean_ms in rows
    ]
    ranked.sort(key=lambda r: r[2])

    print(f"N={model.n_variables}  W={args.W}  T={args.T}")
    print(f"{'(w,n)':>12}  {'threads':>7}  {'ms':>10}  {'vs (32,32)':>10}")
    print("-" * 46)
    for tpb, nthreads, mean_ms, rel in ranked:
        marker = " *" if tpb == (32, 32) else ""
        print(f"{str(tpb):>12}  {nthreads:7d}  {mean_ms:10.3f}  {rel:10.3f}{marker}")


if __name__ == "__main__":
    main()
