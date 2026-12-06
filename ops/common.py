"""Shared timing, units, and result helpers for the ops suite."""

from __future__ import annotations

import gc
import time
from typing import Any, Callable

import mlx.core as mx

GB = 1_000_000_000
GIB = 1024**3


def trimmed_mean(values: list[float]) -> float:
    ordered = sorted(values)
    if len(ordered) < 3:
        return sum(ordered) / len(ordered)
    kept = ordered[1:-1]
    return sum(kept) / len(kept)


def release(*_arrays) -> None:
    gc.collect()
    mx.clear_cache()
    mx.synchronize()


def boost_gpu(rounds: int = 16) -> None:
    left = mx.random.uniform(shape=(4096, 4096), dtype=mx.float16)
    right = mx.random.uniform(shape=(4096, 4096), dtype=mx.float16)
    mx.eval(left, right)
    for _ in range(rounds):
        mx.eval(left @ right)
        left, right = right, left
    mx.synchronize()
    release(left, right)


def sync_samples(
    fn: Callable[[], Any],
    *,
    warmup: int,
    repeats: int,
    inner: int = 1,
) -> list[float]:
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(inner):
            mx.eval(fn())
        mx.synchronize()
        samples.append((time.perf_counter() - start) / inner)
    return samples


def rate_row(
    *,
    suite: str,
    op: str,
    dtype: str,
    mode: str,
    primary_unit: str,
    primary: float,
    samples: list[float],
    seconds: float,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "suite": suite,
        "op": op,
        "dtype": dtype,
        "mode": mode,
        "primary_unit": primary_unit,
        "primary": primary,
        "primary_min": min(samples) if samples else None,
        "primary_max": max(samples) if samples else None,
        "seconds": seconds,
        **extra,
    }


def dtype_of(name: str):
    return {"fp16": mx.float16, "fp32": mx.float32, "bf16": mx.bfloat16}[name]


def elem_bytes(dtype) -> int:
    if dtype in (mx.float16, mx.bfloat16):
        return 2
    return 4


def err_vs_ref(out, ref) -> tuple[float, float]:
    """Return (max_abs_err, max_rel_err) vs FP32 reference."""
    out32 = out.astype(mx.float32)
    ref32 = ref.astype(mx.float32)
    diff = mx.abs(out32 - ref32)
    denom = mx.maximum(mx.abs(ref32), mx.array(1e-6, dtype=mx.float32))
    rel = diff / denom
    mx.eval(diff, rel)
    return float(mx.max(diff).item()), float(mx.max(rel).item())


def print_row(row: dict[str, Any]) -> None:
    unit = row["primary_unit"]
    extra = ""
    if row.get("gbps") is not None:
        extra += f"  {row['gbps']:7.1f} GB/s"
    if row.get("max_abs_err") is not None:
        extra += f"  |err|≤{row['max_abs_err']:.2e}"
    if row.get("max_rel_err") is not None:
        extra += f"  rel≤{row['max_rel_err']:.2e}"
    if row.get("note"):
        extra += f"  ({row['note']})"
    print(
        f"  {row['op']:22} {row['dtype']:4} {row['mode']:14} "
        f"{row['primary']:10.2f} {unit:<10}{extra}",
        flush=True,
    )


def _higher_is_better(unit: str) -> bool:
    # Latency-style primaries: keep the smallest.
    return unit not in {"ms", "us", "s", "sec", "seconds"}


def best_by_op(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the best primary per (op, dtype, mode). Throughput ↑ / latency ↓."""
    best: dict[tuple, dict] = {}
    for row in rows:
        key = (row["op"], row["dtype"], row["mode"])
        cur = best.get(key)
        if cur is None:
            best[key] = row
            continue
        if _higher_is_better(row["primary_unit"]):
            if row["primary"] > cur["primary"]:
                best[key] = row
        elif row["primary"] < cur["primary"]:
            best[key] = row
    return sorted(best.values(), key=lambda r: (r["suite"], r["op"], r["dtype"], r["mode"]))
