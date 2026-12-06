"""Lean peak hunt over existing ops. From bench/: python -m ops.explore_peaks --suite all"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from .common import (
    GB,
    best_by_op,
    boost_gpu,
    elem_bytes,
    print_row,
    rate_row,
    release,
    sync_samples,
    trimmed_mean,
)
from .vector_register import (
    SPECS_FP,
    _body_lines,
    _two_point,
    _vector_source,
    metal,
)

OUT = Path(__file__).resolve().parent.parent / "results" / "ops_peaks.json"


def _save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def explore_register(*, repeats: int = 3) -> list[dict]:
    print("\n=== EXPLORE vector_register ===", flush=True)
    boost_gpu(rounds=12)
    rows: list[dict] = []
    thread_grid = [256 * x for x in (2048, 4096, 8192, 12288)]
    n0, n1 = 8192, 32768
    nreg_choices = (8, 16)

    for dtype_name, tmpl_dtype in (("fp16", mx.float16), ("fp32", mx.float32)):
        for op, base_nregs, ops_per_reg, tmpl, note, unit in SPECS_FP:
            best = None
            for nregs in nreg_choices:
                ops_per_iter = (ops_per_reg // base_nregs) * nregs
                if op == "silu":
                    body = "\n".join(
                        f"        T z{i} = one / (one + metal::exp(-x{i})); "
                        f"x{i} = x{i} * z{i} + c05;"
                        for i in range(nregs)
                    )
                else:
                    body = _body_lines(tmpl, nregs)
                kernel = metal(
                    f"pk_reg_{op}_{dtype_name}_{nregs}",
                    _vector_source(body, nregs),
                    ["src", "niter"],
                    ["out"],
                )
                for threads in thread_grid:
                    src = mx.random.uniform(
                        low=0.25, high=1.25, shape=(threads + nregs,), dtype=tmpl_dtype
                    )
                    try:
                        t0, t1, finite = _two_point(
                            kernel, src, threads, tmpl_dtype, n0, n1, repeats, tmpl_dtype
                        )
                    except RuntimeError:
                        continue
                    ratio = t1 / t0 if t0 > 0 else 0.0
                    if not (finite and (t1 - t0) > 0.0008 and ratio >= 0.4 * (n1 / n0)):
                        release()
                        continue
                    primary = threads * ops_per_iter * (n1 - n0) / (t1 - t0) / 1e9
                    row = rate_row(
                        suite="vector_register",
                        op=op,
                        dtype=dtype_name,
                        mode="register",
                        primary_unit=unit,
                        primary=primary,
                        samples=[primary],
                        seconds=t1 - t0,
                        threads=threads,
                        nregs=nregs,
                        trip=(n0, n1),
                        note=note,
                        fma_gops=(primary / 2.0) if op == "fma" else None,
                        explore=True,
                    )
                    if best is None or primary > best["primary"]:
                        best = row
                    release()
            if best is not None:
                rows.append(best)
                print_row(best)

        reduce_jobs = [
            (
                "reduce_sum_alu",
                lambda n: "\n".join(
                    f"        x{i} = x{i} + x{(i+1)%n}; x{i} = x{i} - metal::floor(x{i});"
                    for i in range(n)
                ),
            ),
            (
                "reduce_max_alu",
                lambda n: "\n".join(
                    f"        x{i} = metal::max(x{i}, x{(i+1)%n}); x{i} = x{i} * s + c05;"
                    for i in range(n)
                ),
            ),
            (
                "reduce_mean_alu",
                lambda n: "\n".join(
                    f"        x{i} = (x{i} + x{(i+1)%n}) * s; "
                    f"x{i} = x{i} - metal::floor(x{i}) + c05;"
                    for i in range(n)
                ),
            ),
            (
                "reduce_mean_square_alu",
                lambda n: "\n".join(
                    f"        x{i} = (x{i} * x{i} + x{(i+1)%n} * x{(i+1)%n}) * s; "
                    f"x{i} = x{i} * s + c05;"
                    for i in range(n)
                ),
            ),
        ]
        for op, body_fn in reduce_jobs:
            best = None
            for nregs in nreg_choices:
                kernel = metal(
                    f"pk_reg_{op}_{dtype_name}_{nregs}",
                    _vector_source(body_fn(nregs), nregs),
                    ["src", "niter"],
                    ["out"],
                )
                for threads in thread_grid:
                    src = mx.random.uniform(
                        low=0.25, high=1.25, shape=(threads + nregs,), dtype=tmpl_dtype
                    )
                    try:
                        t0, t1, finite = _two_point(
                            kernel, src, threads, tmpl_dtype, n0, n1, repeats, tmpl_dtype
                        )
                    except RuntimeError:
                        continue
                    if not finite or (t1 - t0) <= 0.0008:
                        release()
                        continue
                    primary = threads * nregs * (n1 - n0) / (t1 - t0) / 1e9
                    row = rate_row(
                        suite="vector_register",
                        op=op,
                        dtype=dtype_name,
                        mode="register",
                        primary_unit="Gop/s",
                        primary=primary,
                        samples=[primary],
                        seconds=t1 - t0,
                        threads=threads,
                        nregs=nregs,
                        trip=(n0, n1),
                        explore=True,
                    )
                    if best is None or primary > best["primary"]:
                        best = row
                    release()
            if best is not None:
                rows.append(best)
                print_row(best)

    return rows


def explore_stream(*, warmup: int = 2, repeats: int = 5) -> list[dict]:
    print("\n=== EXPLORE vector_stream ===", flush=True)
    boost_gpu(rounds=12)
    rows: list[dict] = []
    sizes = {
        "stream_cache": [2 << 20, 4 << 20, 8 << 20],
        "stream_dram": [128 << 20, 256 << 20, 384 << 20, 512 << 20],
    }
    focus = [
        ("add", lambda a, b, c, s: a + b, 3, "Gop/s", 1),
        ("mul", lambda a, b, c, s: a * b, 3, "Gop/s", 1),
        ("sub", lambda a, b, c, s: a - b, 3, "Gop/s", 1),
        ("neg", lambda a, b, c, s: -a, 2, "Gop/s", 1),
        ("exp", lambda a, b, c, s: mx.exp(a * mx.array(0.25, dtype=a.dtype)), 2, "Gop/s", 1),
        ("div", lambda a, b, c, s: a / b, 3, "Gop/s", 1),
        ("reciprocal", lambda a, b, c, s: mx.reciprocal(a), 2, "Gop/s", 1),
        ("rsqrt", lambda a, b, c, s: mx.rsqrt(c), 2, "Gop/s", 1),
        ("sigmoid", lambda a, b, c, s: mx.sigmoid(a), 2, "Geval/s", 1),
        ("silu", lambda a, b, c, s: nn.silu(a), 2, "Geval/s", 1),
        ("sin", lambda a, b, c, s: mx.sin(a), 2, "Geval/s", 1),
        ("cos", lambda a, b, c, s: mx.cos(a), 2, "Geval/s", 1),
        ("mul_scalar", lambda a, b, c, s: a * s, 2, "Gop/s", 1),
        ("add_scalar", lambda a, b, c, s: a + s, 2, "Gop/s", 1),
        ("fma_muladd_dst", lambda a, b, c, s: a * b + c, 4, "GFLOP/s", 2),
        ("sincos", lambda a, b, c, s: (mx.sin(a), mx.cos(a)), 4, "Gpair/s", 1),
        ("min", lambda a, b, c, s: mx.minimum(a, b), 3, "Gop/s", 1),
        ("max", lambda a, b, c, s: mx.maximum(a, b), 3, "Gop/s", 1),
    ]

    # Peak hunt focuses on fp16 (LLM path); fp32 optional via FP32=1.
    _dtypes = (("fp16", mx.float16), ("fp32", mx.float32)) if __import__("os").environ.get("PEAK_FP32") else (("fp16", mx.float16),)
    for dtype_name, dtype in _dtypes:
        eb = elem_bytes(dtype)
        best_by: dict[tuple, dict] = {}
        for mode, szs in sizes.items():
            for n in szs:
                if dtype_name == "fp32" and n > 256 << 20:
                    continue
                a = mx.random.uniform(0.25, 1.5, (n,), dtype=dtype)
                b = mx.random.uniform(0.5, 2.0, (n,), dtype=dtype)
                c = mx.random.uniform(0.25, 4.0, (n,), dtype=dtype)
                s = mx.array(1.25, dtype=dtype)
                mx.eval(a, b, c, s)
                for op, fn, byte_mul, unit, scale in focus:
                    samples = sync_samples(
                        lambda fn=fn, a=a, b=b, c=c, s=s: fn(a, b, c, s),
                        warmup=warmup,
                        repeats=repeats,
                    )
                    seconds = trimmed_mean(samples)
                    count = n * scale
                    primary = count / seconds / 1e9
                    nbytes = byte_mul * n * eb
                    row = rate_row(
                        suite="vector_stream",
                        op=op,
                        dtype=dtype_name,
                        mode=mode,
                        primary_unit=unit,
                        primary=primary,
                        samples=[count / t / 1e9 for t in samples],
                        seconds=seconds,
                        gbps=nbytes / seconds / GB,
                        elements=n,
                        explore=True,
                    )
                    key = (op, dtype_name, mode)
                    if key not in best_by or primary > best_by[key]["primary"]:
                        best_by[key] = row
                # row broadcast
                width = 2048
                if n % width == 0:
                    mat = a.reshape(n // width, width)
                    rv = mx.random.uniform(0.5, 2.0, (1, width), dtype=dtype)
                    cv = mx.random.uniform(0.5, 2.0, (n // width, 1), dtype=dtype)
                    mx.eval(mat, rv, cv)
                    for op, fn, byte_mul in (
                        ("mul_row_broadcast", lambda m=mat, v=rv: m * v, 3),
                        ("add_row_broadcast", lambda m=mat, v=cv: m + v, 3),
                    ):
                        samples = sync_samples(fn, warmup=warmup, repeats=repeats)
                        seconds = trimmed_mean(samples)
                        primary = n / seconds / 1e9
                        row = rate_row(
                            suite="vector_stream",
                            op=op,
                            dtype=dtype_name,
                            mode=mode,
                            primary_unit="Gop/s",
                            primary=primary,
                            samples=[n / t / 1e9 for t in samples],
                            seconds=seconds,
                            gbps=byte_mul * n * eb / seconds / GB,
                            elements=n,
                            explore=True,
                        )
                        key = (op, dtype_name, mode)
                        if key not in best_by or primary > best_by[key]["primary"]:
                            best_by[key] = row
                release(a, b, c)

        for width in (512, 1024, 2048, 4096, 8192, 16384):
            rows_n = max(1, (96 << 20) // (width * eb))
            mat = mx.random.uniform(0.25, 1.5, (rows_n, width), dtype=dtype)
            mx.eval(mat)
            n_in = rows_n * width
            for op, fn in (
                ("reduce_sum", lambda m=mat: mx.sum(m, axis=-1)),
                ("reduce_max", lambda m=mat: mx.max(m, axis=-1)),
                ("reduce_mean", lambda m=mat: mx.mean(m, axis=-1)),
                ("reduce_mean_square", lambda m=mat: mx.mean(m * m, axis=-1)),
            ):
                samples = sync_samples(fn, warmup=warmup, repeats=repeats)
                seconds = trimmed_mean(samples)
                primary = n_in / seconds / 1e9
                row = rate_row(
                    suite="vector_stream",
                    op=op,
                    dtype=dtype_name,
                    mode="stream_rows",
                    primary_unit="Gelem/s",
                    primary=primary,
                    samples=[n_in / t / 1e9 for t in samples],
                    seconds=seconds,
                    gbps=n_in * eb / seconds / GB,
                    row_width=width,
                    explore=True,
                )
                key = (op, dtype_name, "stream_rows")
                if key not in best_by or primary > best_by[key]["primary"]:
                    best_by[key] = row
            release(mat)

        for row in sorted(best_by.values(), key=lambda r: (r["op"], r["mode"])):
            rows.append(row)
            print_row(row)

    return rows


def explore_fused(*, warmup: int = 2, repeats: int = 5) -> list[dict]:
    print("\n=== EXPLORE fused ===", flush=True)
    boost_gpu(rounds=12)
    rows: list[dict] = []
    best_by: dict[tuple, dict] = {}

    def keep(row):
        key = (row["op"], row["dtype"], row["mode"].split("_")[0])  # collapse by family
        # Keep absolute best per op (any mode) for fused peak sheet
        k2 = (row["op"], row["dtype"])
        if k2 not in best_by or row["primary"] > best_by[k2]["primary"]:
            best_by[k2] = row

    width = 6144
    for b in (16, 64, 256, 1024, 4096, 16384):
        gate = mx.random.normal((b, width), dtype=mx.float16)
        up = mx.random.normal((b, width), dtype=mx.float16)
        packed = mx.concatenate([gate, up], axis=-1)
        mx.eval(gate, up, packed)
        for op, fn, n_read in (
            ("swiglu_two_inputs", lambda g=gate, u=up: nn.silu(g) * u, 3),
            (
                "swiglu_packed",
                lambda p=packed, w=width: nn.silu(p[..., :w]) * p[..., w:],
                2,
            ),
        ):
            samples = sync_samples(fn, warmup=warmup, repeats=repeats)
            seconds = trimmed_mean(samples)
            n_out = b * width
            row = rate_row(
                suite="fused",
                op=op,
                dtype="fp16",
                mode=f"B{b}",
                primary_unit="Gelem/s",
                primary=n_out / seconds / 1e9,
                samples=[n_out / t / 1e9 for t in samples],
                seconds=seconds,
                gbps=(n_read * b * width * 2 + n_out * 2) / seconds / GB,
                explore=True,
            )
            keep(row)
            print_row(row)
        release(gate, up, packed)

    hidden = 2048
    for b in (64, 256, 1024, 4096, 16384, 65536):
        x = mx.random.normal((b, hidden), dtype=mx.float16)
        residual = mx.random.normal((b, hidden), dtype=mx.float16)
        norm = nn.RMSNorm(hidden)
        norm.weight = mx.ones((hidden,), dtype=mx.float16)
        mx.eval(x, residual, norm.weight)
        for op, fn, n_read in (
            ("rmsnorm", lambda x=x, norm=norm: norm(x), 2),
            ("add_rmsnorm", lambda x=x, r=residual, norm=norm: norm(x + r), 3),
        ):
            samples = sync_samples(fn, warmup=warmup, repeats=repeats)
            seconds = trimmed_mean(samples)
            n_out = b * hidden
            row = rate_row(
                suite="fused",
                op=op,
                dtype="fp16",
                mode=f"B{b}",
                primary_unit="Gelem/s",
                primary=n_out / seconds / 1e9,
                samples=[n_out / t / 1e9 for t in samples],
                seconds=seconds,
                gbps=(n_read * b * hidden * 2 + n_out * 2) / seconds / GB,
                explore=True,
            )
            keep(row)
            print_row(row)
        release(x, residual)

    for width in (1024, 4096, 16384, 32768):
        for rows_n in (64, 256, 1024):
            if rows_n * width > 48 << 20:
                continue
            scores = mx.random.normal((rows_n, width), dtype=mx.float16)
            mx.eval(scores)

            def plain(scores=scores):
                return mx.softmax(scores.astype(mx.float32), axis=-1).astype(mx.float16)

            def online(scores=scores):
                x = scores.astype(mx.float32)
                m = mx.max(x, axis=-1, keepdims=True)
                e = mx.exp(x - m)
                return (e / mx.sum(e, axis=-1, keepdims=True)).astype(mx.float16)

            for op, fn in (("softmax", plain), ("softmax_online", online)):
                samples = sync_samples(fn, warmup=warmup, repeats=repeats)
                seconds = trimmed_mean(samples)
                n_score = rows_n * width
                row = rate_row(
                    suite="fused",
                    op=op,
                    dtype="fp16",
                    mode=f"W{width}_R{rows_n}",
                    primary_unit="Gelem/s",
                    primary=n_score / seconds / 1e9,
                    samples=[n_score / t / 1e9 for t in samples],
                    seconds=seconds,
                    gbps=n_score * 4 / seconds / GB,
                    explore=True,
                )
                keep(row)
                print_row(row)
            release(scores)

    head_dim, half = 128, 64
    rope = nn.RoPE(head_dim)
    for n_heads in (16, 32):
        for seq in (1024, 4096, 8192):
            q = mx.random.normal((1, n_heads, seq, head_dim), dtype=mx.float16)
            pos = mx.arange(seq).astype(mx.float32)
            inv = 1.0 / (10000.0 ** (mx.arange(0, half).astype(mx.float32) / half))
            freqs = pos[:, None] * inv[None, :]
            cos = mx.cos(freqs).astype(mx.float16)[None, None, :, :]
            sin = mx.sin(freqs).astype(mx.float16)[None, None, :, :]
            mx.eval(q, cos, sin)

            def rope_nn(q=q, rope=rope):
                return rope(q)

            def rope_pre(q=q, cos=cos, sin=sin):
                x1, x2 = q[..., :half], q[..., half:]
                return mx.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)

            n_pairs = seq * n_heads * half
            for op, fn in (("rope", rope_nn), ("rope_precomputed", rope_pre)):
                samples = sync_samples(fn, warmup=warmup, repeats=repeats)
                seconds = trimmed_mean(samples)
                row = rate_row(
                    suite="fused",
                    op=op,
                    dtype="fp16",
                    mode=f"H{n_heads}_S{seq}",
                    primary_unit="Gpair/s",
                    primary=n_pairs / seconds / 1e9,
                    samples=[n_pairs / t / 1e9 for t in samples],
                    seconds=seconds,
                    gbps=n_heads * seq * head_dim * 4 / seconds / GB,
                    explore=True,
                )
                keep(row)
                print_row(row)
            release(q, cos, sin)

    rows = list(best_by.values())
    print("\n-- fused peaks --", flush=True)
    for row in sorted(rows, key=lambda r: -r["primary"]):
        print_row(row)
    return rows


def explore_layout(*, warmup: int = 2, repeats: int = 5) -> list[dict]:
    print("\n=== EXPLORE layout_gen ===", flush=True)
    boost_gpu(rounds=12)
    best_by: dict[tuple, dict] = {}

    def keep(row):
        k = (row["op"], row["dtype"])
        higher = row["primary_unit"] not in ("ms", "us")
        if k not in best_by:
            best_by[k] = row
        elif higher and row["primary"] > best_by[k]["primary"]:
            best_by[k] = row
        elif not higher and row["primary"] < best_by[k]["primary"]:
            best_by[k] = row

    for row_width, table_rows, label in ((128, 65536, "rope_table"), (2048, 130560, "embedding")):
        table = mx.random.normal((table_rows, row_width), dtype=mx.float16)
        for n_lookup in (4096, 16384, 65536):
            for pattern, idx in (
                ("contiguous", mx.arange(n_lookup, dtype=mx.uint32) % table_rows),
                ("random", mx.random.randint(0, table_rows, (n_lookup,), dtype=mx.uint32)),
                ("repeat", mx.random.randint(0, 32, (n_lookup,), dtype=mx.uint32)),
            ):
                mx.eval(table, idx)
                samples = sync_samples(lambda t=table, i=idx: t[i], warmup=warmup, repeats=repeats)
                seconds = trimmed_mean(samples)
                n_out = n_lookup * row_width
                row = rate_row(
                    suite="layout_gen",
                    op=f"row_gather_{label}_{pattern}",
                    dtype="fp16",
                    mode=f"W{row_width}_N{n_lookup}",
                    primary_unit="Grow/s",
                    primary=n_lookup / seconds / 1e9,
                    samples=[n_lookup / t / 1e9 for t in samples],
                    seconds=seconds,
                    gbps=(n_lookup * 4 + n_out * 4) / seconds / GB,
                    out_gelem_s=n_out / seconds / 1e9,
                    explore=True,
                )
                keep(row)
                print_row(row)
        release(table)

    for s in (2048, 4096, 8192):
        b, h = 1, 2048
        q = mx.random.normal((b, s, h), dtype=mx.float16)
        k = mx.random.normal((b, s, h), dtype=mx.float16)
        v = mx.random.normal((b, s, h), dtype=mx.float16)
        gate = mx.random.normal((b, s, 6144), dtype=mx.float16)
        up = mx.random.normal((b, s, 6144), dtype=mx.float16)
        mx.eval(q, k, v, gate, up)
        jobs = [
            ("concat_qkv", lambda: mx.concatenate([q, k, v], -1), b * s * h * 12),
            (
                "transpose_heads",
                lambda: mx.transpose(q.reshape(b, s, 16, 128), (0, 2, 1, 3)),
                b * s * h * 4,
            ),
            ("pack_gate_up", lambda: mx.concatenate([gate, up], -1), b * s * 6144 * 8),
        ]
        for op, fn, nbytes in jobs:
            samples = sync_samples(fn, warmup=warmup, repeats=repeats)
            seconds = trimmed_mean(samples)
            n_elem = max(nbytes // 4, 1)
            row = rate_row(
                suite="layout_gen",
                op=op,
                dtype="fp16",
                mode=f"S{s}",
                primary_unit="Gelem/s",
                primary=n_elem / seconds / 1e9,
                samples=[n_elem / t / 1e9 for t in samples],
                seconds=seconds,
                gbps=nbytes / seconds / GB,
                explore=True,
            )
            keep(row)
            print_row(row)
        release(q, k, v, gate, up)

    vocab = 130560
    for n_rows in (4, 16, 64, 256):
        logits = mx.random.normal((n_rows, vocab), dtype=mx.float16)
        mx.eval(logits)
        for op, fn, unit, count in (
            ("argmax", lambda: mx.argmax(logits, axis=-1), "Glogit/s", n_rows * vocab),
            ("sample_greedy", lambda: mx.argmax(logits, axis=-1), "token/s", n_rows),
        ):
            samples = sync_samples(fn, warmup=warmup, repeats=repeats)
            seconds = trimmed_mean(samples)
            primary = (n_rows / seconds) if op == "sample_greedy" else count / seconds / 1e9
            row = rate_row(
                suite="layout_gen",
                op=op,
                dtype="fp16",
                mode=f"V{vocab}_R{n_rows}",
                primary_unit=unit,
                primary=primary,
                samples=[primary],
                seconds=seconds,
                gbps=n_rows * vocab * 2 / seconds / GB,
                explore=True,
            )
            keep(row)
            print_row(row)
        # top-p once per size
        def top_p(logits=logits, p=0.9):
            probs = mx.softmax(logits.astype(mx.float32), axis=-1)
            order = mx.argsort(probs, axis=-1)
            sorted_probs = mx.take_along_axis(probs, order, axis=-1)[..., ::-1]
            cdf = mx.cumsum(sorted_probs, axis=-1)
            mask = (cdf <= p) | (mx.arange(vocab)[None, :] == 0)
            return mx.sum(mask.astype(mx.int32), axis=-1)

        samples = sync_samples(top_p, warmup=warmup, repeats=repeats)
        seconds = trimmed_mean(samples)
        row = rate_row(
            suite="layout_gen",
            op="top_p",
            dtype="fp16",
            mode=f"V{vocab}_R{n_rows}",
            primary_unit="Glogit/s",
            primary=n_rows * vocab / seconds / 1e9,
            samples=[n_rows * vocab / t / 1e9 for t in samples],
            seconds=seconds,
            gbps=n_rows * vocab * 2 / seconds / GB,
            explore=True,
        )
        keep(row)
        print_row(row)
        release(logits)

    rows = list(best_by.values())
    print("\n-- layout peaks --", flush=True)
    for row in sorted(rows, key=lambda r: -r["primary"]):
        print_row(row)
    return rows


def explore_mixed(*, warmup: int = 2, repeats: int = 5) -> list[dict]:
    print("\n=== EXPLORE mixed_load ===", flush=True)
    boost_gpu(rounds=16)
    rows: list[dict] = []
    for m, n, k in (
        (2048, 2048, 2048),
        (4096, 4096, 4096),
        (5120, 5120, 5120),
        (6144, 6144, 6144),
        (7168, 7168, 7168),
        (8192, 8192, 8192),
    ):
        a = mx.random.uniform(shape=(m, k), dtype=mx.float16)
        b = mx.random.uniform(shape=(k, n), dtype=mx.float16)
        x = mx.random.uniform(0.25, 1.5, (m * n,), dtype=mx.float16)
        mx.eval(a, b, x)
        flops = 2 * m * n * k
        vops = m * n

        def gemm():
            return a @ b

        def vec():
            return mx.exp(x * mx.array(0.25, dtype=mx.float16))

        def serial():
            return a @ b, mx.exp(x * mx.array(0.25, dtype=mx.float16))

        def interleaved():
            g = a @ b
            v = mx.exp(x * mx.array(0.25, dtype=mx.float16))
            return mx.sum(g) + mx.sum(v) * mx.array(0.0, dtype=mx.float16)

        tg = trimmed_mean(sync_samples(gemm, warmup=warmup, repeats=repeats))
        tv = trimmed_mean(sync_samples(vec, warmup=warmup, repeats=repeats))
        ts = trimmed_mean(sync_samples(serial, warmup=warmup, repeats=repeats))
        ti = trimmed_mean(sync_samples(interleaved, warmup=warmup, repeats=repeats))
        for op, primary, unit, extra in (
            ("gemm_alone", flops / tg / 1e9, "GFLOP/s", {"seconds": tg}),
            ("vector_alone", vops / tv / 1e9, "Gop/s", {"seconds": tv}),
            (
                "serial_gemm_then_vec",
                ts * 1e3,
                "ms",
                {
                    "seconds": ts,
                    "gemm_gflops": flops / ts / 1e9,
                    "slowdown_vs_sum": ts / (tg + tv),
                },
            ),
            (
                "interleaved_graph",
                ti * 1e3,
                "ms",
                {"seconds": ti, "vs_serial": ti / ts},
            ),
        ):
            row = rate_row(
                suite="mixed_load",
                op=op,
                dtype="fp16",
                mode=f"{m}x{n}x{k}",
                primary_unit=unit,
                primary=primary,
                samples=[primary],
                explore=True,
                **extra,
            )
            rows.append(row)
            print_row(row)
        release(a, b, x)
    return rows


FUNCS = {
    "register": explore_register,
    "stream": explore_stream,
    "fused": explore_fused,
    "layout": explore_layout,
    "mixed": explore_mixed,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", action="append", default=None)
    ap.add_argument("--output", type=Path, default=OUT)
    args = ap.parse_args()
    suites = args.suite or ["all"]
    ordered = []
    for s in suites:
        if s == "all":
            ordered.extend(FUNCS)
        elif s in FUNCS and s not in ordered:
            ordered.append(s)
    # unique preserve
    seen, ordered2 = set(), []
    for s in ordered:
        if s not in seen:
            ordered2.append(s)
            seen.add(s)
    ordered = ordered2

    if not mx.metal.is_available():
        raise SystemExit("Metal unavailable")

    print("Peak explore", ordered, flush=True)
    t0 = time.perf_counter()
    all_rows = []
    by_suite = {}
    for s in ordered:
        part = FUNCS[s]()
        by_suite[s] = part
        all_rows.extend(part)
        # incremental save
        payload = {
            "time_local": datetime.now().astimezone().isoformat(timespec="seconds"),
            "suites_done": list(by_suite),
            "n_rows": len(all_rows),
            "rows": all_rows,
            "summary": best_by_op(all_rows),
            "status": "进行中" if s != ordered[-1] else "全部完成",
            "elapsed_s": time.perf_counter() - t0,
            "result_path": str(args.output),
        }
        _save(args.output, payload)
        print(f"[checkpoint] {s} done → {args.output}", flush=True)

    print("\n" + "=" * 72)
    print("极限摘要")
    print("=" * 72)
    cur = None
    for row in best_by_op(all_rows):
        if row["suite"] != cur:
            cur = row["suite"]
            print(f"\n-- {cur}", flush=True)
        print_row(row)
    print(f"\n写入 {args.output}  elapsed={time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
