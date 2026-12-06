"""GEMM + vector mixed load: alone / serial / interleaved graph."""

from __future__ import annotations

import mlx.core as mx

from .common import (
    boost_gpu,
    print_row,
    rate_row,
    release,
    sync_samples,
    trimmed_mean,
)


def run_mixed_load(*, quick: bool, warmup: int, repeats: int) -> list[dict]:
    print("计算与向量混合负载", flush=True)
    boost_gpu(rounds=8 if quick else 16)
    rows: list[dict] = []

    sizes = ((2048, 2048, 2048),) if quick else ((2048, 2048, 2048), (4096, 4096, 4096))
    for m, n, k in sizes:
        a = mx.random.uniform(shape=(m, k), dtype=mx.float16)
        b = mx.random.uniform(shape=(k, n), dtype=mx.float16)
        # vector workload sized similarly in bytes to one operand panel
        vlen = m * n
        x = mx.random.uniform(low=0.25, high=1.5, shape=(vlen,), dtype=mx.float16)
        y = mx.random.uniform(low=0.25, high=1.5, shape=(vlen,), dtype=mx.float16)
        mx.eval(a, b, x, y)

        gemm_flops = 2 * m * n * k
        vec_ops = vlen  # exp as 1 op/elem

        def gemm_only(a=a, b=b):
            return a @ b

        def vec_only(x=x):
            return mx.exp(x * mx.array(0.25, dtype=mx.float16))

        def serial(a=a, b=b, x=x):
            g = a @ b
            v = mx.exp(x * mx.array(0.25, dtype=mx.float16))
            return g, v

        def interleaved(a=a, b=b, x=x, y=y):
            # Depend through a light mix so both stay in one eval graph
            g = a @ b
            v = mx.exp(x * mx.array(0.25, dtype=mx.float16))
            # Touch both results without huge extra work
            return mx.sum(g) + mx.sum(v) * mx.array(0.0, dtype=mx.float16)

        # Alone baselines
        t_gemm = sync_samples(gemm_only, warmup=warmup, repeats=repeats)
        t_vec = sync_samples(vec_only, warmup=warmup, repeats=repeats)
        s_gemm = trimmed_mean(t_gemm)
        s_vec = trimmed_mean(t_vec)

        rows.append(
            rate_row(
                suite="mixed_load",
                op="gemm_alone",
                dtype="fp16",
                mode=f"{m}x{n}x{k}",
                primary_unit="GFLOP/s",
                primary=gemm_flops / s_gemm / 1e9,
                samples=[gemm_flops / t / 1e9 for t in t_gemm],
                seconds=s_gemm,
            )
        )
        print_row(rows[-1])
        rows.append(
            rate_row(
                suite="mixed_load",
                op="vector_alone",
                dtype="fp16",
                mode=f"{m}x{n}x{k}",
                primary_unit="Gop/s",
                primary=vec_ops / s_vec / 1e9,
                samples=[vec_ops / t / 1e9 for t in t_vec],
                seconds=s_vec,
            )
        )
        print_row(rows[-1])

        t_serial = sync_samples(serial, warmup=warmup, repeats=repeats)
        s_serial = trimmed_mean(t_serial)
        rows.append(
            rate_row(
                suite="mixed_load",
                op="serial_gemm_then_vec",
                dtype="fp16",
                mode=f"{m}x{n}x{k}",
                primary_unit="ms",
                primary=s_serial * 1e3,
                samples=[t * 1e3 for t in t_serial],
                seconds=s_serial,
                gemm_gflops=gemm_flops / s_serial / 1e9,
                vec_gops=vec_ops / s_serial / 1e9,
                slowdown_vs_sum=(s_serial / (s_gemm + s_vec)),
                note="矩阵与向量吞吐按总时延分列（同窗口）",
            )
        )
        print_row(rows[-1])

        t_inter = sync_samples(interleaved, warmup=warmup, repeats=repeats)
        s_inter = trimmed_mean(t_inter)
        rows.append(
            rate_row(
                suite="mixed_load",
                op="interleaved_graph",
                dtype="fp16",
                mode=f"{m}x{n}x{k}",
                primary_unit="ms",
                primary=s_inter * 1e3,
                samples=[t * 1e3 for t in t_inter],
                seconds=s_inter,
                gemm_gflops=gemm_flops / s_inter / 1e9,
                vec_gops=vec_ops / s_inter / 1e9,
                vs_serial=s_inter / s_serial,
                note="同 eval 图；MLX/Metal 实际重叠有限",
            )
        )
        print_row(rows[-1])
        release(a, b, x, y)

    return rows
