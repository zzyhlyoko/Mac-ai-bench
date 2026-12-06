"""Re-measure only the previously inflated / miscounted cases."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from .common import GB, boost_gpu, print_row, rate_row, release, sync_samples, trimmed_mean

OUT = Path(__file__).resolve().parent.parent / "results" / "ops_reaudit_suspects.json"


def main():
    if not mx.metal.is_available():
        raise SystemExit("Metal unavailable")
    boost_gpu(12)
    rows = []
    warmup, repeats = 2, 7

    def add(row):
        rows.append(row)
        print_row(row)

    print("=== reaudit suspects ===", flush=True)

    # 1) transpose: view vs contiguous
    b, s, h = 1, 8192, 2048
    q = mx.random.normal((b, s, h), dtype=mx.float16)
    mx.eval(q)
    nbytes_rw = b * s * h * 2 * 2
    n_out = b * s * h

    def view():
        return mx.transpose(q.reshape(b, s, 16, 128), (0, 2, 1, 3))

    def contig():
        return mx.contiguous(mx.transpose(q.reshape(b, s, 16, 128), (0, 2, 1, 3)))

    for op, fn, note in (
        ("transpose_heads_view", view, "未物化 view（对照，GB/s 不可信）"),
        ("transpose_heads", contig, "mx.contiguous 物化后"),
    ):
        samples = sync_samples(fn, warmup=warmup, repeats=repeats)
        sec = trimmed_mean(samples)
        add(
            rate_row(
                suite="layout_gen",
                op=op,
                dtype="fp16",
                mode=f"S{s}",
                primary_unit="Gelem/s",
                primary=n_out / sec / 1e9,
                samples=[n_out / t / 1e9 for t in samples],
                seconds=sec,
                gbps=nbytes_rw / sec / GB,
                nbytes=nbytes_rw,
                note=note,
                reaudit=True,
            )
        )
    release(q)

    # 2) concat / pack with corrected nbytes + out Gelem
    for s in (2048, 8192):
        q = mx.random.normal((1, s, 2048), dtype=mx.float16)
        k = mx.random.normal((1, s, 2048), dtype=mx.float16)
        v = mx.random.normal((1, s, 2048), dtype=mx.float16)
        gate = mx.random.normal((1, s, 6144), dtype=mx.float16)
        up = mx.random.normal((1, s, 6144), dtype=mx.float16)
        mx.eval(q, k, v, gate, up)
        jobs = [
            (
                "concat_qkv",
                lambda: mx.concatenate([q, k, v], -1),
                1 * s * 2048 * 2 * 3 + 1 * s * 6144 * 2,
                1 * s * 6144,
                "3读+1写",
            ),
            (
                "pack_gate_up",
                lambda: mx.concatenate([gate, up], -1),
                1 * s * 6144 * 2 * 2 + 1 * s * 12288 * 2,
                1 * s * 12288,
                "2读+1写",
            ),
        ]
        for op, fn, nbytes, n_out, note in jobs:
            samples = sync_samples(fn, warmup=warmup, repeats=repeats)
            sec = trimmed_mean(samples)
            add(
                rate_row(
                    suite="layout_gen",
                    op=op,
                    dtype="fp16",
                    mode=f"S{s}",
                    primary_unit="Gelem/s",
                    primary=n_out / sec / 1e9,
                    samples=[n_out / t / 1e9 for t in samples],
                    seconds=sec,
                    gbps=nbytes / sec / GB,
                    nbytes=nbytes,
                    note=note,
                    reaudit=True,
                )
            )
        release(q, k, v, gate, up)

    # 3) RMSNorm corrected weight bytes
    hidden = 2048
    for b in (4096, 65536):
        x = mx.random.normal((b, hidden), dtype=mx.float16)
        residual = mx.random.normal((b, hidden), dtype=mx.float16)
        norm = nn.RMSNorm(hidden)
        norm.weight = mx.ones((hidden,), dtype=mx.float16)
        mx.eval(x, residual, norm.weight)
        for op, fn, n_act in (
            ("rmsnorm", lambda: norm(x), 1),
            ("add_rmsnorm", lambda: norm(x + residual), 2),
        ):
            samples = sync_samples(fn, warmup=warmup, repeats=repeats)
            sec = trimmed_mean(samples)
            n_out = b * hidden
            nbytes = (n_act * b * hidden + hidden + n_out) * 2
            add(
                rate_row(
                    suite="fused",
                    op=op,
                    dtype="fp16",
                    mode=f"B{b}",
                    primary_unit="Gelem/s",
                    primary=n_out / sec / 1e9,
                    samples=[n_out / t / 1e9 for t in samples],
                    seconds=sec,
                    gbps=nbytes / sec / GB,
                    nbytes=nbytes,
                    note="weight 计 H 而非 B×H",
                    reaudit=True,
                )
            )
        release(x, residual)

    # 4) row broadcast corrected traffic
    for n in (128 << 20, 256 << 20):
        width = 2048
        rows_n = n // width
        mat = mx.random.uniform(0.25, 1.5, (rows_n, width), dtype=mx.float16)
        rv = mx.random.uniform(0.5, 2.0, (1, width), dtype=mx.float16)
        cv = mx.random.uniform(0.5, 2.0, (rows_n, 1), dtype=mx.float16)
        mx.eval(mat, rv, cv)
        for op, fn, nbytes in (
            ("mul_row_broadcast", lambda: mat * rv, 2 * n * 2 + width * 2),
            ("add_row_broadcast", lambda: mat + cv, 2 * n * 2 + rows_n * 2),
        ):
            samples = sync_samples(fn, warmup=warmup, repeats=repeats)
            sec = trimmed_mean(samples)
            add(
                rate_row(
                    suite="vector_stream",
                    op=op,
                    dtype="fp16",
                    mode="stream_dram",
                    primary_unit="Gop/s",
                    primary=n / sec / 1e9,
                    samples=[n / t / 1e9 for t in samples],
                    seconds=sec,
                    gbps=nbytes / sec / GB,
                    nbytes=nbytes,
                    elements=n,
                    note="广播向量按实际长度计字节",
                    reaudit=True,
                )
            )
        release(mat, rv, cv)

    # 5) embedding gather: no double-count out; note table upper bound
    row_width, table_rows = 2048, 130560
    table = mx.random.normal((table_rows, row_width), dtype=mx.float16)
    n_lookup = 65536
    for pattern, idx in (
        ("contiguous", mx.arange(n_lookup, dtype=mx.uint32) % table_rows),
        ("random", mx.random.randint(0, table_rows, (n_lookup,), dtype=mx.uint32)),
        ("repeat", mx.random.randint(0, 32, (n_lookup,), dtype=mx.uint32)),
    ):
        mx.eval(table, idx)
        samples = sync_samples(lambda: table[idx], warmup=warmup, repeats=repeats)
        sec = trimmed_mean(samples)
        n_out = n_lookup * row_width
        nbytes = n_lookup * 4 + n_out * 2 + n_out * 2  # idx + out + table upper
        add(
            rate_row(
                suite="layout_gen",
                op=f"row_gather_embedding_{pattern}",
                dtype="fp16",
                mode=f"W{row_width}_N{n_lookup}",
                primary_unit="Grow/s",
                primary=n_lookup / sec / 1e9,
                samples=[n_lookup / t / 1e9 for t in samples],
                seconds=sec,
                gbps=nbytes / sec / GB,
                out_gelem_s=n_out / sec / 1e9,
                note="GB/s 含表读上界；repeat 实际更低",
                reaudit=True,
            )
        )
    release(table)

    payload = {
        "time_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "全部完成",
        "n_rows": len(rows),
        "rows": rows,
        "findings": [
            "transpose 未 contiguous 时是 view，GB/s 虚高一个数量级；物化后回到带宽量级",
            "RMSNorm 曾把 weight 按 B×H 计，GB/s 约虚高 1.5×",
            "row broadcast 曾按 3×全长计广播操作数，GB/s 约虚高 1.5×",
            "embedding gather explore 路径曾把输出按 4B 计并可能重复；现统一为 idx+out+表读上界",
        ],
        "result_path": str(OUT),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"\n写入 {OUT}", flush=True)


if __name__ == "__main__":
    main()
