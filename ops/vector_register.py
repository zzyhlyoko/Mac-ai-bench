"""Register-resident vector ALU throughput via Metal kernels (two-point diff)."""

from __future__ import annotations

import time

import mlx.core as mx

from .common import print_row, rate_row, release, trimmed_mean


def metal(name, source, inputs, outputs):
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=outputs,
        source=source,
        compile_options={"math_mode": "fast"},
    )


def launch(kernel, inputs, template, grid, threadgroup, shapes, dtypes):
    return kernel(
        inputs=inputs,
        template=template,
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=shapes,
        output_dtypes=dtypes,
    )


def _load_regs(n: int) -> str:
    return "\n".join(f"    T x{i} = src[tid + {i}u];" for i in range(n))


def _store_regs(n: int) -> str:
    return " + ".join(f"x{i}" for i in range(n))


def _vector_source(body: str, n: int) -> str:
    return f"""
    uint tid = thread_position_in_grid.x;
    uint iters = as_type<uint>(niter[0]);
    T s = T(0.25);
    T one = T(1.0);
    T c15 = T(1.5);
    T c05 = T(0.5);
{_load_regs(n)}
    for (uint i = 0u; i < iters; ++i) {{
{body}
    }}
    out[tid] = {_store_regs(n)};
"""


def _two_point(kernel, src, threads, out_dtype, n0, n1, repeats, tmpl_dtype):
    short = mx.array([n0], dtype=mx.uint32)
    long = mx.array([n1], dtype=mx.uint32)
    mx.eval(src, short, long)

    def once(niter):
        return launch(
            kernel,
            [src, niter],
            [("T", tmpl_dtype)],
            (threads, 1, 1),
            (256, 1, 1),
            [(threads,)],
            [out_dtype],
        )[0]

    mx.eval(once(long))
    mx.synchronize()
    sample = once(long)
    mx.eval(sample)
    finite = bool(mx.all(mx.isfinite(sample)).item())

    def measure(niter):
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            mx.eval(once(niter))
            mx.synchronize()
            samples.append(time.perf_counter() - start)
        return trimmed_mean(samples)

    return measure(short), measure(long), finite


def _body_lines(template: str, n: int) -> str:
    return "\n".join(template.format(i=i) for i in range(n))


# (op, nregs, ops_per_iter, body_template, note, unit_scale_name)
# ops_per_iter = counted ops across all registers per loop trip
SPECS_FP = [
    # Keep values bounded across thousands of trips (avoid inf → invalid two-point).
    (
        "add",
        8,
        8,
        "        x{i} = x{i} + c05; x{i} = x{i} - metal::floor(x{i});",
        "独立加法；floor 回绕不计入",
        "Gop/s",
    ),
    (
        "mul",
        8,
        8,
        "        x{i} = x{i} * c15 + c05; x{i} = x{i} * s + c05;",
        "独立乘法；尾随缩放回绕不计入",
        "Gop/s",
    ),
    (
        "sub",
        8,
        8,
        "        x{i} = x{i} - c05; x{i} = metal::abs(x{i}) + c05;",
        "独立减法；abs 回绕不计入",
        "Gop/s",
    ),
    (
        "neg",
        8,
        8,
        "        x{i} = -x{i};",
        "取负（值在 ±1 内振荡）",
        "Gop/s",
    ),
    (
        "fma",
        8,
        16,
        "        x{i} = x{i} * s + c05;",
        "MulAddDst；计 2 FLOP/lane（也可读作 1 FMA）",
        "GFLOP/s",
    ),
    ("exp", 8, 8, "        x{i} = metal::exp(x{i} * s);", "exp；附加 *0.25 不计入", "Gop/s"),
    ("div", 8, 8, "        x{i} = (x{i} + one) / (x{i} + c15);", "div；附加 2 add 不计入", "Gop/s"),
    ("reciprocal", 8, 8, "        x{i} = one / x{i}; x{i} = x{i} * s + one;", "1/x；回绕不计入", "Gop/s"),
    ("rsqrt", 8, 8, "        x{i} = metal::rsqrt(metal::abs(x{i}) + c05);", "rsqrt(|x|+0.5)", "Gop/s"),
    (
        "sigmoid",
        8,
        8,
        "        x{i} = one / (one + metal::exp(-x{i}));",
        "sigmoid 完整求值计 1",
        "Geval/s",
    ),
    (
        "silu",
        8,
        8,
        "        T z{i} = one / (one + metal::exp(-x{i})); x{i} = x{i} * z{i} + c05;",
        "SiLU 完整求值计 1",
        "Geval/s",
    ),
    ("sin", 8, 8, "        x{i} = metal::sin(x{i});", "sin", "Geval/s"),
    ("cos", 8, 8, "        x{i} = metal::cos(x{i});", "cos", "Geval/s"),
    (
        "min",
        8,
        8,
        "        x{i} = metal::min(x{i}, c15); x{i} = x{i} + s;",
        "逐 lane min；+s 防常量折叠不计入",
        "Gop/s",
    ),
    (
        "max",
        8,
        8,
        "        x{i} = metal::max(x{i}, c05); x{i} = x{i} * s + c05;",
        "逐 lane max；缩放不计入",
        "Gop/s",
    ),
    (
        "mul_scalar",
        8,
        8,
        "        x{i} = x{i} * c15 + c05; x{i} = x{i} * s + c05;",
        "向量×标量（标量常驻）",
        "Gop/s",
    ),
    (
        "add_scalar",
        8,
        8,
        "        x{i} = x{i} + c15; x{i} = x{i} - metal::floor(x{i});",
        "向量+标量",
        "Gop/s",
    ),
]


def run_vector_register(*, quick: bool, repeats: int) -> list[dict]:
    print("向量寄存器（Kirin 口径）", flush=True)
    rows: list[dict] = []
    threads_choices = (
        [256 * 512, 256 * 2048] if quick else [256 * 4096, 256 * 8192, 256 * 12288]
    )
    dtypes = (("fp16", mx.float16),) if quick else (("fp16", mx.float16), ("fp32", mx.float32))
    n0, n1 = (2048, 8192) if quick else (8192, 32768)
    # Peak hunt: nregs=16 lifts mul/fma/neg ~28%; still try 8 for add-bound ops.
    nreg_choices = (8,) if quick else (8, 16)

    for dtype_name, tmpl_dtype in dtypes:
        out_dtype = tmpl_dtype
        for op, base_nregs, ops_per_base, tmpl, note, unit in SPECS_FP:
            best = None
            for nregs in nreg_choices:
                ops_per_iter = (ops_per_base // base_nregs) * nregs
                if op == "silu":
                    body = "\n".join(
                        f"        T z{i} = one / (one + metal::exp(-x{i})); "
                        f"x{i} = x{i} * z{i} + c05;"
                        for i in range(nregs)
                    )
                else:
                    body = _body_lines(tmpl, nregs)
                source = _vector_source(body, nregs)
                kernel = metal(f"reg_{op}_{dtype_name}_{nregs}", source, ["src", "niter"], ["out"])
                for threads in threads_choices:
                    src = mx.random.uniform(
                        low=0.25, high=1.25, shape=(threads + nregs,), dtype=tmpl_dtype
                    )
                    try:
                        t0, t1, finite = _two_point(
                            kernel, src, threads, out_dtype, n0, n1, repeats, tmpl_dtype
                        )
                    except RuntimeError as exc:
                        print(f"  {op:22} {dtype_name} threads={threads} FAIL {exc}", flush=True)
                        continue
                    ratio = t1 / t0 if t0 > 0 else 0.0
                    # Two-point: allow soft scaling (Metal launch overhead) down to ~45% of n1/n0.
                    valid = finite and (t1 - t0) > 0.0005 and ratio >= 0.45 * (n1 / n0)
                    if not valid:
                        print(
                            f"  {op:22} {dtype_name} threads={threads} 无效 "
                            f"(finite={finite} dt={t1-t0:.4f} ratio={ratio:.2f})",
                            flush=True,
                        )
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
                        note=note,
                        fma_gops=(primary / 2.0) if op == "fma" else None,
                    )
                    if best is None or primary > best["primary"]:
                        best = row
                    print_row(row)
                    release()
            if best is not None:
                rows.append(best)

    # Cast kernels without T template
    cast_jobs = [
        (
            "cast_fp16_fp32",
            """
    uint tid = thread_position_in_grid.x;
    uint iters = as_type<uint>(niter[0]);
    half h0 = src[tid];
    float acc = 0.0f;
    for (uint i = 0u; i < iters; ++i) {
        float f = float(h0);
        acc += f;
        h0 = half(f * 0.999f + 0.001f);
    }
    out[tid] = acc;
""",
            mx.float16,
            mx.float32,
            "每元素 1 次 fp16→fp32（保守）",
        ),
        (
            "cast_fp32_fp16",
            """
    uint tid = thread_position_in_grid.x;
    uint iters = as_type<uint>(niter[0]);
    float f0 = src[tid];
    half acc = half(0.0f);
    for (uint i = 0u; i < iters; ++i) {
        half h = half(f0);
        acc = acc + h;
        f0 = float(h) * 0.999f + 0.001f;
    }
    out[tid] = float(acc);
""",
            mx.float32,
            mx.float32,
            "每元素 1 次 fp32→fp16（保守）",
        ),
    ]
    if quick:
        cast_jobs = cast_jobs[:1]

    for op, source, in_dtype, out_dtype, note in cast_jobs:
        kernel = metal(f"reg_{op}", source, ["src", "niter"], ["out"])

        def cast_two_point(kernel=kernel, in_dtype=in_dtype, out_dtype=out_dtype):
            best = None
            for threads in threads_choices:
                src = mx.random.uniform(
                    low=0.25, high=1.25, shape=(threads + 1,), dtype=in_dtype
                )
                short = mx.array([n0], dtype=mx.uint32)
                long = mx.array([n1], dtype=mx.uint32)
                mx.eval(src, short, long)

                def once(niter):
                    return launch(
                        kernel,
                        [src, niter],
                        [],
                        (threads, 1, 1),
                        (256, 1, 1),
                        [(threads,)],
                        [out_dtype],
                    )[0]

                try:
                    mx.eval(once(long))
                    mx.synchronize()
                    sample = once(long)
                    mx.eval(sample)
                    finite = bool(mx.all(mx.isfinite(sample)).item())
                except RuntimeError:
                    continue
                if not finite:
                    continue

                def measure(niter):
                    samples = []
                    for _ in range(repeats):
                        start = time.perf_counter()
                        mx.eval(once(niter))
                        mx.synchronize()
                        samples.append(time.perf_counter() - start)
                    return trimmed_mean(samples)

                t0, t1 = measure(short), measure(long)
                if (t1 - t0) <= 0.001:
                    continue
                primary = threads * 1 * (n1 - n0) / (t1 - t0) / 1e9
                row = rate_row(
                    suite="vector_register",
                    op=op,
                    dtype="fp16" if in_dtype == mx.float16 else "fp32",
                    mode="register",
                    primary_unit="Gop/s",
                    primary=primary,
                    samples=[primary],
                    seconds=t1 - t0,
                    threads=threads,
                    note=note,
                )
                if best is None or primary > best["primary"]:
                    best = row
                print_row(row)
                release()
            return best

        best = cast_two_point()
        if best is not None:
            rows.append(best)

    # Pairwise reduce_* style ALU (independent lane ops; not memory reductions)
    for dtype_name, tmpl_dtype in dtypes:
        for op, body, nregs, ops, note in (
            (
                "reduce_sum_alu",
                "\n".join(
                    f"        x{i} = x{i} + x{(i+1)%8}; "
                    f"x{i} = x{i} - metal::floor(x{i});"
                    for i in range(8)
                ),
                8,
                8,
                "寄存器加法吞吐（非内存归约）；floor 回绕不计入",
            ),
            (
                "reduce_max_alu",
                "\n".join(
                    f"        x{i} = metal::max(x{i}, x{(i+1)%8}); "
                    f"x{i} = x{i} * s + c05;"
                    for i in range(8)
                ),
                8,
                8,
                "寄存器 max 吞吐（非内存归约）",
            ),
            (
                "reduce_mean_alu",
                "\n".join(
                    # sum-pair then scale ≈ mean step; count 1 mean-ish op/lane
                    f"        x{i} = (x{i} + x{(i+1)%8}) * s; "
                    f"x{i} = x{i} - metal::floor(x{i}) + c05;"
                    for i in range(8)
                ),
                8,
                8,
                "寄存器 mean 风格吞吐（配对加再×0.25）；回绕不计入",
            ),
            (
                "reduce_mean_square_alu",
                "\n".join(
                    f"        x{i} = (x{i} * x{i} + x{(i+1)%8} * x{(i+1)%8}) * s; "
                    f"x{i} = x{i} * s + c05;"
                    for i in range(8)
                ),
                8,
                8,
                "寄存器 mean-square 风格吞吐（两平方+缩放）；回绕不计入",
            ),
        ):
            source = _vector_source(body, nregs)
            kernel = metal(f"reg_{op}_{dtype_name}", source, ["src", "niter"], ["out"])
            best = None
            for threads in threads_choices:
                src = mx.random.uniform(
                    low=0.25, high=1.25, shape=(threads + nregs,), dtype=tmpl_dtype
                )
                try:
                    t0, t1, finite = _two_point(
                        kernel, src, threads, tmpl_dtype, n0, n1, repeats, tmpl_dtype
                    )
                except RuntimeError:
                    continue
                if not finite or (t1 - t0) <= 0.001:
                    continue
                primary = threads * ops * (n1 - n0) / (t1 - t0) / 1e9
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
                    note=note,
                )
                if best is None or primary > best["primary"]:
                    best = row
                print_row(row)
                release()
            if best is not None:
                rows.append(best)

    return rows
