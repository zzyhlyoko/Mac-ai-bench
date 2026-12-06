"""Streaming (memory-facing) vector primitives — Kirin-aligned counting."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from .common import (
    GB,
    boost_gpu,
    dtype_of,
    elem_bytes,
    err_vs_ref,
    print_row,
    rate_row,
    release,
    sync_samples,
    trimmed_mean,
)


def _finite_input(n: int, dtype, low=0.25, high=1.5):
    return mx.random.uniform(low=low, high=high, shape=(n,), dtype=dtype)


def _measure_stream(fn, *, nops_or_elems, nbytes, warmup, repeats, primary_unit, **meta):
    samples_t = sync_samples(fn, warmup=warmup, repeats=repeats, inner=1)
    seconds = trimmed_mean(samples_t)
    primary = nops_or_elems / seconds / 1e9
    primary_samples = [nops_or_elems / t / 1e9 for t in samples_t]
    gbps = nbytes / seconds / GB if nbytes else None
    return rate_row(
        primary=primary,
        samples=primary_samples,
        seconds=seconds,
        primary_unit=primary_unit,
        gbps=gbps,
        nbytes=nbytes,
        **meta,
    )


def run_vector_stream(*, quick: bool, warmup: int, repeats: int) -> list[dict]:
    print("向量流式（Kirin 口径）", flush=True)
    boost_gpu(rounds=8 if quick else 16)
    rows: list[dict] = []

    if quick:
        cache_n = 2 * 1024 * 1024
        dram_n = 16 * 1024 * 1024
        dtypes = ("fp16",)
        row_widths = (2048,)
    else:
        cache_n = 4 * 1024 * 1024
        dram_n = 256 * 1024 * 1024  # 0.5 GiB fp16 / 1 GiB fp32
        dtypes = ("fp16", "fp32")
        row_widths = (256, 1024, 2048, 4096, 8192)

    for dtype_name in dtypes:
        dtype = dtype_of(dtype_name)
        eb = elem_bytes(dtype)
        for mode, n in (("stream_cache", cache_n), ("stream_dram", dram_n)):
            if dtype_name == "fp32" and mode == "stream_dram" and not quick:
                n = min(n, 128 * 1024 * 1024)
            a = _finite_input(n, dtype)
            b = _finite_input(n, dtype, low=0.5, high=2.0)
            # Avoid exact zeros for reciprocal/div/rsqrt.
            c = _finite_input(n, dtype, low=0.1, high=4.0)
            scalar = mx.array(1.25, dtype=dtype)
            mx.eval(a, b, c, scalar)

            specs = []

            # Binary arithmetic — 1 op/elem; traffic 2R+1W
            specs.append(("add", lambda a=a, b=b: a + b, n, 3 * n * eb, "Gop/s"))
            specs.append(("mul", lambda a=a, b=b: a * b, n, 3 * n * eb, "Gop/s"))
            specs.append(("sub", lambda a=a, b=b: a - b, n, 3 * n * eb, "Gop/s"))
            specs.append(("div", lambda a=a, b=b: a / b, n, 3 * n * eb, "Gop/s"))
            specs.append(("min", lambda a=a, b=b: mx.minimum(a, b), n, 3 * n * eb, "Gop/s"))
            specs.append(("max", lambda a=a, b=b: mx.maximum(a, b), n, 3 * n * eb, "Gop/s"))

            # Unary — 1 op/elem; traffic 1R+1W
            specs.append(("neg", lambda a=a: -a, n, 2 * n * eb, "Gop/s"))
            specs.append(("exp", lambda a=a: mx.exp(a * mx.array(0.25, dtype=dtype)), n, 2 * n * eb, "Gop/s"))
            specs.append(("reciprocal", lambda a=a: mx.reciprocal(a), n, 2 * n * eb, "Gop/s"))
            specs.append(("rsqrt", lambda c=c: mx.rsqrt(c), n, 2 * n * eb, "Gop/s"))
            specs.append(("sigmoid", lambda a=a: mx.sigmoid(a), n, 2 * n * eb, "Geval/s"))
            specs.append(("silu", lambda a=a: nn.silu(a), n, 2 * n * eb, "Geval/s"))
            specs.append(("sin", lambda a=a: mx.sin(a), n, 2 * n * eb, "Geval/s"))
            specs.append(("cos", lambda a=a: mx.cos(a), n, 2 * n * eb, "Geval/s"))

            # Scalar / broadcast
            specs.append(("mul_scalar", lambda a=a, s=scalar: a * s, n, 2 * n * eb, "Gop/s"))
            specs.append(("add_scalar", lambda a=a, s=scalar: a + s, n, 2 * n * eb, "Gop/s"))

            # Row broadcast: (rows, width) × (1, width) / + (rows, 1)
            width = 2048 if n % 2048 == 0 else (1024 if n % 1024 == 0 else 256)
            if n % width == 0:
                rows_n = n // width
                mat = a.reshape(rows_n, width)
                row_vec = _finite_input(width, dtype, low=0.5, high=2.0).reshape(1, width)
                col_vec = _finite_input(rows_n, dtype, low=0.5, high=2.0).reshape(rows_n, 1)
                mx.eval(mat, row_vec, col_vec)
                # Traffic ≈ mat read + small broadcast vec + out write (not 3× full n).
                specs.append(
                    (
                        "mul_row_broadcast",
                        lambda m=mat, v=row_vec: m * v,
                        n,
                        2 * n * eb + width * eb,
                        "Gop/s",
                    )
                )
                specs.append(
                    (
                        "add_row_broadcast",
                        lambda m=mat, v=col_vec: m + v,
                        n,
                        2 * n * eb + rows_n * eb,
                        "Gop/s",
                    )
                )

            # FMA-like: d = a*b + d  (read a,b,d write d) — count 2 FLOP
            specs.append(
                ("fma_muladd_dst", lambda a=a, b=b, c=c: a * b + c, 2 * n, 4 * n * eb, "GFLOP/s")
            )

            # Compare / select / masked fill
            mask = a > b
            mx.eval(mask)
            fill = mx.array(0.0, dtype=dtype)
            specs.append(("compare_gt", lambda a=a, b=b: a > b, n, 2 * n * eb + n, "Gop/s"))
            specs.append(
                ("select", lambda a=a, b=b, m=mask: mx.where(m, a, b), n, 3 * n * eb + n, "Gop/s")
            )
            specs.append(
                (
                    "masked_fill",
                    lambda a=a, m=mask, f=fill: mx.where(m, f, a),
                    n,
                    2 * n * eb + n,
                    "Gelem/s",
                )
            )

            # Casts
            if dtype_name == "fp16":
                specs.append(
                    (
                        "cast_fp16_fp32",
                        lambda a=a: a.astype(mx.float32),
                        n,
                        n * 2 + n * 4,
                        "Gop/s",
                    )
                )
            else:
                specs.append(
                    (
                        "cast_fp32_fp16",
                        lambda a=a: a.astype(mx.float16),
                        n,
                        n * 4 + n * 2,
                        "Gop/s",
                    )
                )

            # SinCos pair
            def sincos(a=a):
                return mx.sin(a), mx.cos(a)

            specs.append(("sincos", sincos, n, 2 * n * eb * 2, "Gpair/s"))

            for op, fn, count, nbytes, unit in specs:
                row = _measure_stream(
                    fn,
                    nops_or_elems=count,
                    nbytes=nbytes,
                    warmup=warmup,
                    repeats=repeats,
                    primary_unit=unit,
                    suite="vector_stream",
                    op=op,
                    dtype=dtype_name,
                    mode=mode,
                    elements=n,
                )
                # Light accuracy spot-check for approx functions (cache size only).
                if mode == "stream_cache" and op in ("exp", "rsqrt", "sigmoid", "silu", "sin", "cos"):
                    try:
                        out = fn()
                        mx.eval(out)
                        if op == "exp":
                            ref = mx.exp(a.astype(mx.float32) * 0.25)
                        elif op == "rsqrt":
                            ref = mx.rsqrt(c.astype(mx.float32))
                        elif op == "sigmoid":
                            ref = mx.sigmoid(a.astype(mx.float32))
                        elif op == "silu":
                            ref = nn.silu(a.astype(mx.float32))
                        elif op == "sin":
                            ref = mx.sin(a.astype(mx.float32))
                        else:
                            ref = mx.cos(a.astype(mx.float32))
                        if isinstance(out, tuple):
                            out = out[0]
                        abs_e, rel_e = err_vs_ref(out, ref)
                        row["max_abs_err"] = abs_e
                        row["max_rel_err"] = rel_e
                    except Exception:
                        pass
                rows.append(row)
                print_row(row)

            # Element gather patterns
            for pattern in ("contiguous", "strided", "random", "hot"):
                if pattern == "contiguous":
                    idx = mx.arange(n, dtype=mx.uint32) % n
                elif pattern == "strided":
                    stride = 17
                    idx = (mx.arange(n, dtype=mx.uint32) * stride) % n
                elif pattern == "random":
                    idx = mx.random.randint(0, n, shape=(n,), dtype=mx.uint32)
                else:
                    # Hot: 90% hits in first 1% of table
                    hot = max(1, n // 100)
                    raw = mx.random.randint(0, 1000, shape=(n,), dtype=mx.uint32)
                    idx = mx.where(raw < 900, raw % hot, mx.random.randint(0, n, shape=(n,), dtype=mx.uint32))
                mx.eval(idx)
                table = a

                def gather_fn(table=table, idx=idx):
                    return table[idx]

                # 1 lookup / output elem; traffic ≈ index + table touch + out (approx out+idx)
                row = _measure_stream(
                    gather_fn,
                    nops_or_elems=n,
                    nbytes=n * eb + n * 4 + n * eb,
                    warmup=warmup,
                    repeats=repeats,
                    primary_unit="Gelem/s",
                    suite="vector_stream",
                    op=f"gather_{pattern}",
                    dtype=dtype_name,
                    mode=mode,
                    elements=n,
                    note="1 lookup/elem",
                )
                rows.append(row)
                print_row(row)

            release(a, b, c)

        # Row reductions — primary = input Gelem/s
        for width in row_widths:
            rows_n = max(1, (4 * 1024 * 1024 if quick else 32 * 1024 * 1024) // width)
            if dtype_name == "fp32":
                rows_n = max(1, rows_n // 2)
            mat = _finite_input(rows_n * width, dtype).reshape(rows_n, width)
            mx.eval(mat)
            n_in = rows_n * width
            for op, fn in (
                ("reduce_sum", lambda m=mat: mx.sum(m, axis=-1)),
                ("reduce_max", lambda m=mat: mx.max(m, axis=-1)),
                ("reduce_mean", lambda m=mat: mx.mean(m, axis=-1)),
                (
                    "reduce_mean_square",
                    lambda m=mat: mx.mean(m * m, axis=-1),
                ),
            ):
                row = _measure_stream(
                    fn,
                    nops_or_elems=n_in,
                    nbytes=n_in * eb + rows_n * (4 if dtype_name == "fp16" and op.startswith("reduce") else eb),
                    warmup=warmup,
                    repeats=repeats,
                    primary_unit="Gelem/s",
                    suite="vector_stream",
                    op=op,
                    dtype=dtype_name,
                    mode="stream_rows",
                    rows=rows_n,
                    row_width=width,
                    note=f"input elems; width={width}",
                )
                rows.append(row)
                print_row(row)
            release(mat)

    return rows
