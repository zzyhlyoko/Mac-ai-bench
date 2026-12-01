#!/usr/bin/env python3
"""MLX compute and memory bench for this machine.

Counting
- Matrix MAC: one multiply-add is 2 ops, for both fp16 and bf16.
  TFLOPS or TOPS = 2 * M * N * K / seconds / 1e12.
- int8 / int4: MLX affine weight-only quantized matmul. Activations stay
  fp16. The same 2 * M * N * K count. This is the quantized GEMM's achieved
  rate, including dequantization inside the kernel.
- Bandwidth: GPU kernels on unified memory. There is no separate VRAM copy.
  Read counts bytes loaded, write counts bytes stored, both-directions
  counts loads plus stores. GB/s uses 1e9 bytes.
- Vector register rate: the op runs many times on values held in registers.
  Launch overhead is removed by subtracting a short trip count from a long
  one. Extra arithmetic used only to keep values finite is not counted, so
  those rates are conservative.
- Vector streaming rate: one pass over a large array. Reductions and casts
  are usually limited by memory. Exp, div and reciprocal streaming rates are
  reported next to the register rates.

Run from any working directory. See README.md next to this file.

  python compute_bench.py
  python compute_bench.py --quick
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx

OPS_PER_MAC = 2
GB = 1_000_000_000
GIB = 1024**3
HERE = Path(__file__).resolve().parent
RESULT_PATH = HERE / "results" / "compute_bench.json"


def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def sysctl(name):
    return subprocess.check_output(["sysctl", "-n", name], text=True).strip()


def machine_info():
    info = mx.device_info()
    mem = int(sysctl("hw.memsize"))
    return {
        "model": sysctl("machdep.cpu.brand_string"),
        "memory_bytes": mem,
        "gpu": info.get("device_name"),
        "gpu_architecture": info.get("architecture"),
        "gpu_max_buffer_bytes": info.get("max_buffer_length"),
        "gpu_recommended_working_set_bytes": info.get(
            "max_recommended_working_set_size"
        ),
        "python": platform.python_version(),
        "mlx": importlib.metadata.version("mlx"),
    }


def sync_samples(fn, iters, warmup, repeats):
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(iters):
            mx.eval(fn())
        mx.synchronize()
        samples.append((time.perf_counter() - start) / iters)
    return samples


def release(*_arrays):
    gc.collect()
    mx.clear_cache()
    mx.synchronize()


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


READ_SOURCE = r"""
    uint tid = thread_position_in_grid.x;
    uint stride = threads_per_grid.x * 4u;
    const device float4* src4 = reinterpret_cast<const device float4*>(src);
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    float4 a2 = float4(0.0f);
    float4 a3 = float4(0.0f);
    for (uint i = tid * 4u; i + 3u < NVEC; i += stride) {
        a0 += src4[i];
        a1 += src4[i + 1u];
        a2 += src4[i + 2u];
        a3 += src4[i + 3u];
    }
    out[tid] = (a0.x + a0.y + a0.z + a0.w)
             + (a1.x + a1.y + a1.z + a1.w)
             + (a2.x + a2.y + a2.z + a2.w)
             + (a3.x + a3.y + a3.z + a3.w);
"""

WRITE_SOURCE = r"""
    uint tid = thread_position_in_grid.x;
    uint stride = threads_per_grid.x;
    device float4* dst4 = reinterpret_cast<device float4*>(dst);
    float4 value = float4(seed[0]);
    for (uint i = tid; i < NVEC; i += stride) {
        dst4[i] = value;
    }
"""

COPY_SOURCE = r"""
    uint tid = thread_position_in_grid.x;
    uint stride = threads_per_grid.x * 4u;
    const device float4* src4 = reinterpret_cast<const device float4*>(src);
    device float4* dst4 = reinterpret_cast<device float4*>(dst);
    for (uint i = tid * 4u; i + 3u < NVEC; i += stride) {
        float4 v0 = src4[i];
        float4 v1 = src4[i + 1u];
        float4 v2 = src4[i + 2u];
        float4 v3 = src4[i + 3u];
        dst4[i] = v0;
        dst4[i + 1u] = v1;
        dst4[i + 2u] = v2;
        dst4[i + 3u] = v3;
    }
"""


def load_regs(n):
    return "\n".join(f"    T x{i} = src[tid + {i}u];" for i in range(n))


def store_regs(n):
    return " + ".join(f"x{i}" for i in range(n))


def vector_source(body, n):
    return f"""
    uint tid = thread_position_in_grid.x;
    uint iters = as_type<uint>(niter[0]);
    T s = T(0.25);
    T one = T(1.0);
    T c15 = T(1.5);
{load_regs(n)}
    for (uint i = 0u; i < iters; ++i) {{
{body}
    }}
    out[tid] = {store_regs(n)};
"""


def exp_body(n):
    return "\n".join(f"        x{i} = metal::exp(x{i} * s);" for i in range(n))


def div_body(n):
    return "\n".join(
        f"        x{i} = (x{i} + one) / (x{i} + c15);" for i in range(n)
    )


def recip_body(n):
    return "\n".join(f"        x{i} = one / x{i};" for i in range(n))


def add_body(pairs):
    lines = []
    for pair in range(pairs):
        a = pair * 2
        b = a + 1
        lines.append(f"        x{a} = x{a} + x{b};")
        lines.append(f"        x{b} = x{b} - x{a};")
    return "\n".join(lines)


def max_body(pairs):
    lines = []
    for pair in range(pairs):
        a = pair * 2
        b = a + 1
        lines.append(f"        T m{a} = metal::max(x{a}, x{b});")
        lines.append(f"        x{b} = x{a};")
        lines.append(f"        x{a} = m{a};")
    return "\n".join(lines)


def cast_source(n):
    loads = load_regs(n)
    accums = "\n".join(f"    float a{i} = 0.0f;" for i in range(n))
    casts = "\n".join(
        f"        a{i} += static_cast<float>(x{i});" for i in range(n)
    )
    flips = "\n".join(
        "\n".join(
            [
                f"        ushort u{i} = as_type<ushort>(x{i});",
                f"        u{i} ^= ushort(1);",
                f"        x{i} = as_type<T>(u{i});",
            ]
        )
        for i in range(n)
    )
    total = " + ".join(f"a{i}" for i in range(n))
    return f"""
    uint tid = thread_position_in_grid.x;
    uint iters = as_type<uint>(niter[0]);
{loads}
{accums}
    for (uint i = 0u; i < iters; ++i) {{
{casts}
{flips}
    }}
    out[tid] = {total};
"""


def check_qmm():
    length = 128
    weight = mx.arange(4 * length, dtype=mx.float16).reshape(4, length)
    weight = weight * mx.array(0.01, dtype=mx.float16)
    left = mx.ones((2, length), dtype=mx.float16)
    reference = left @ weight.T
    for bits, limit in ((8, 1e-2), (4, 0.2)):
        packed, scales, biases = mx.quantize(weight, group_size=64, bits=bits)
        got = mx.quantized_matmul(
            left,
            packed,
            scales,
            biases,
            transpose=True,
            group_size=64,
            bits=bits,
        )
        mx.eval(got, reference)
        err = float(mx.max(mx.abs(got - reference)).item())
        if err > limit:
            raise RuntimeError(f"int{bits} quantized matmul error {err}")


def check_bandwidth_kernels():
    n_float = 1 << 20
    nvec = n_float // 4
    threads = 256 * 4
    source = mx.random.uniform(shape=(n_float,))
    mx.eval(source)
    reader = metal("check_read", READ_SOURCE, ["src"], ["out"])
    partial = launch(
        reader,
        [source],
        [("NVEC", nvec)],
        (threads, 1, 1),
        (256, 1, 1),
        [(threads,)],
        [mx.float32],
    )[0]
    mx.eval(partial)
    got = float(mx.sum(partial).item())
    ref = float(mx.sum(source).item())
    if abs(got - ref) / max(abs(ref), 1.0) > 1e-4:
        raise RuntimeError(f"read kernel mismatch got={got} ref={ref}")

    seed = mx.array([1.25], dtype=mx.float32)
    writer = metal("check_write", WRITE_SOURCE, ["seed"], ["dst"])
    written = launch(
        writer,
        [seed],
        [("NVEC", nvec)],
        (threads, 1, 1),
        (256, 1, 1),
        [(n_float,)],
        [mx.float32],
    )[0]
    mx.eval(written)
    if abs(float(written[n_float // 2].item()) - 1.25) > 1e-6:
        raise RuntimeError("write kernel mismatch")

    copier = metal("check_copy", COPY_SOURCE, ["src"], ["dst"])
    copied = launch(
        copier,
        [source],
        [("NVEC", nvec)],
        (threads, 1, 1),
        (256, 1, 1),
        [(n_float,)],
        [mx.float32],
    )[0]
    mx.eval(copied)
    err = float(mx.max(mx.abs(copied[:4096] - source[:4096])).item())
    if err > 0:
        raise RuntimeError(f"copy kernel mismatch {err}")
    release()


def gemm_case(dtype, m, n, k, warmup, repeats):
    left = mx.random.uniform(shape=(m, k), dtype=dtype)
    right = mx.random.uniform(shape=(k, n), dtype=dtype)
    mx.eval(left, right)
    samples = sync_samples(lambda: left @ right, iters=1, warmup=warmup, repeats=repeats)
    flops = OPS_PER_MAC * m * n * k
    rates = [flops / t / 1e12 for t in samples]
    got = left @ right
    mx.eval(got)
    if not bool(mx.all(mx.isfinite(got)).item()):
        raise RuntimeError(f"{dtype} matmul produced a non-finite value")
    row = {
        "dtype": str(dtype).split(".")[-1],
        "m": m,
        "n": n,
        "k": k,
        "seconds": median(samples),
        "seconds_min": min(samples),
        "seconds_max": max(samples),
        "tflops": median(rates),
        "tflops_min": min(rates),
        "tflops_max": max(rates),
        "ops_per_mac": OPS_PER_MAC,
    }
    release()
    return row


def quant_case(bits, group, m, n, k, warmup, repeats):
    left = mx.random.uniform(shape=(m, k), dtype=mx.float16)
    weight = mx.random.uniform(shape=(n, k), dtype=mx.float16)
    packed, scales, biases = mx.quantize(weight, group_size=group, bits=bits)
    mx.eval(left, packed, scales, biases)

    def run():
        return mx.quantized_matmul(
            left,
            packed,
            scales,
            biases,
            transpose=True,
            group_size=group,
            bits=bits,
        )

    samples = sync_samples(run, iters=1, warmup=warmup, repeats=repeats)
    flops = OPS_PER_MAC * m * n * k
    rates = [flops / t / 1e12 for t in samples]
    row = {
        "bits": bits,
        "group_size": group,
        "activation": "float16",
        "mode": "affine",
        "m": m,
        "n": n,
        "k": k,
        "seconds": median(samples),
        "tflops": median(rates),
        "tflops_min": min(rates),
        "tflops_max": max(rates),
        "ops_per_mac": OPS_PER_MAC,
    }
    release()
    return row


def thread_list(nbytes, quick):
    if quick:
        return [256 * 512]
    candidates = [256 * 512, 256 * 2048, 256 * 8192]
    nvec = (nbytes // 4) // 4
    return [threads for threads in candidates if nvec % (threads * 4) == 0]


def bandwidth(nbytes, warmup, repeats, quick):
    n_float = nbytes // 4
    nvec = n_float // 4
    source = mx.random.uniform(shape=(n_float,))
    seed = mx.array([1.25], dtype=mx.float32)
    scalar = mx.array(1.25, dtype=mx.float32)
    mx.eval(source, seed, scalar)
    reader = metal("bw_read", READ_SOURCE, ["src"], ["out"])
    writer = metal("bw_write", WRITE_SOURCE, ["seed"], ["dst"])
    copier = metal("bw_copy", COPY_SOURCE, ["src"], ["dst"])
    iters = 2 if quick else 8
    rows = []

    def record(kind, method, threads, samples, counted_bytes):
        rates = [counted_bytes / t / GB for t in samples]
        row = {
            "kind": kind,
            "method": method,
            "threads": threads,
            "bytes": counted_bytes,
            "seconds": median(samples),
            "gbps": median(rates),
            "gbps_min": min(rates),
            "gbps_max": max(rates),
        }
        rows.append(row)
        print(
            f"  {kind:6} {method:16} threads={threads:<8} {median(rates):7.1f} GB/s",
            flush=True,
        )

    for threads in thread_list(nbytes, quick):
        def read_once(threads=threads):
            return launch(
                reader,
                [source],
                [("NVEC", nvec)],
                (threads, 1, 1),
                (256, 1, 1),
                [(threads,)],
                [mx.float32],
            )[0]

        samples = sync_samples(read_once, iters=iters, warmup=warmup, repeats=repeats)
        record("read", "float4 load", threads, samples, nbytes)

        def copy_once(threads=threads):
            return launch(
                copier,
                [source],
                [("NVEC", nvec)],
                (threads, 1, 1),
                (256, 1, 1),
                [(n_float,)],
                [mx.float32],
            )[0]

        samples = sync_samples(copy_once, iters=iters, warmup=1, repeats=repeats)
        record("bidir", "float4 copy", threads, samples, nbytes * 2)

    for threads in thread_list(nbytes, quick):
        def write_once(threads=threads):
            return launch(
                writer,
                [seed],
                [("NVEC", nvec)],
                (threads, 1, 1),
                (256, 1, 1),
                [(n_float,)],
                [mx.float32],
            )[0]

        samples = sync_samples(write_once, iters=iters, warmup=1, repeats=repeats)
        record("write", "float4 store", threads, samples, nbytes)

    samples = sync_samples(lambda: mx.sum(source), iters=iters, warmup=1, repeats=repeats)
    record("read", "mx.sum", 0, samples, nbytes)
    samples = sync_samples(
        lambda: source + scalar, iters=iters, warmup=1, repeats=repeats
    )
    record("bidir", "x + scalar", 0, samples, nbytes * 2)

    check_threads = thread_list(nbytes, quick)[0]
    partial = launch(
        reader,
        [source],
        [("NVEC", nvec)],
        (check_threads, 1, 1),
        (256, 1, 1),
        [(check_threads,)],
        [mx.float32],
    )[0]
    mx.eval(partial)
    got = float(mx.sum(partial).item())
    ref = float(mx.sum(source).item())
    if abs(got - ref) / max(abs(ref), 1.0) > 1e-4:
        raise RuntimeError(f"full read mismatch got={got} ref={ref}")
    written = launch(
        writer,
        [seed],
        [("NVEC", nvec)],
        (check_threads, 1, 1),
        (256, 1, 1),
        [(n_float,)],
        [mx.float32],
    )[0]
    mx.eval(written)
    if abs(float(written[n_float // 2].item()) - 1.25) > 1e-5:
        raise RuntimeError("full write mismatch")
    release()
    return rows


def best_by_kind(rows):
    chosen = {}
    for row in rows:
        current = chosen.get(row["kind"])
        if current is None or row["gbps"] > current["gbps"]:
            chosen[row["kind"]] = row
    return chosen


def streaming_vector(n, warmup, repeats):
    left = mx.random.uniform(low=0.5, high=1.5, shape=(n,), dtype=mx.float16)
    right = mx.random.uniform(low=0.5, high=1.5, shape=(n,), dtype=mx.float16)
    mx.eval(left, right)
    elem = n * 2
    matrix = None
    specs = [
        ("reduce_sum", "full", lambda: mx.sum(left), elem, n),
        ("reduce_max", "full", lambda: mx.max(left), elem, n),
        ("exp", "full", lambda: mx.exp(left), elem * 2, n),
        ("cast_fp16_fp32", "full", lambda: left.astype(mx.float32), elem + n * 4, n),
        ("div", "full", lambda: left / right, elem * 3, n),
        ("reciprocal", "full", lambda: mx.reciprocal(left), elem * 2, n),
    ]
    if n % 4096 == 0:
        matrix = left.reshape(n // 4096, 4096)
        specs.append(
            ("reduce_sum", "rows_4096", lambda: mx.sum(matrix, axis=-1), elem, n)
        )
        specs.append(
            ("reduce_max", "rows_4096", lambda: mx.max(matrix, axis=-1), elem, n)
        )
    rows = []
    for name, shape, fn, nbytes, nops in specs:
        samples = sync_samples(fn, iters=1, warmup=warmup, repeats=repeats)
        seconds = median(samples)
        row = {
            "op": name,
            "shape": shape,
            "dtype": "float16",
            "elements": n,
            "seconds": seconds,
            "gops": nops / seconds / 1e9,
            "gbps": nbytes / seconds / GB,
            "bytes_per_op": nbytes / nops,
        }
        rows.append(row)
        print(
            f"  {name:16} {shape:10} {row['gops']:8.1f} Gop/s  {row['gbps']:7.1f} GB/s",
            flush=True,
        )
    release()
    return rows


def two_point(kernel, src, threads, out_dtype, n0, n1, repeats):
    short = mx.array([n0], dtype=mx.uint32)
    long = mx.array([n1], dtype=mx.uint32)
    mx.eval(src, short, long)

    def once(niter):
        return launch(
            kernel,
            [src, niter],
            [("T", mx.float16)],
            (threads, 1, 1),
            (256, 1, 1),
            [(threads,)],
            [out_dtype],
        )[0]

    for _ in range(2):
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
        return median(samples)

    return measure(short), measure(long), finite


def register_vector(threads_choices, repeats):
    specs = [
        (
            "exp",
            vector_source(exp_body(8), 8),
            8,
            8,
            mx.float16,
            2048,
            8192,
            "metal::exp(x * 0.25)，8 路。每次另有 1 次乘法，不计入。",
        ),
        (
            "div",
            vector_source(div_body(8), 8),
            8,
            8,
            mx.float16,
            2048,
            8192,
            "(x + 1) / (x + 1.5)，8 路。每次另有 2 次加法，不计入。",
        ),
        (
            "reciprocal",
            vector_source(recip_body(8), 8),
            8,
            8,
            mx.float16,
            2048,
            8192,
            "1/x，8 路，无附加算术。",
        ),
        (
            "reduce_sum",
            vector_source(add_body(8), 16),
            16,
            16,
            mx.float16,
            2048,
            8192,
            "成对 x+=y; y-=x，8 对、每对 2 次加法。测的是加法吞吐，不是内存归约。",
        ),
        (
            "reduce_max",
            vector_source(max_body(16), 32),
            32,
            16,
            mx.float16,
            2048,
            8192,
            "16 对独立 max。测的是 max 指令吞吐，不是内存归约。",
        ),
        (
            "cast_fp16_fp32",
            cast_source(8),
            8,
            8,
            mx.float32,
            4096,
            16384,
            "fp16→fp32 后在 fp32 里累加，并用异或翻转 1 个尾数位以免循环被删掉。异或和累加不计入，所以这是保守值。",
        ),
    ]
    rows = []
    for name, source, nregs, ops_per_iter, out_dtype, n0, n1, note in specs:
        kernel = metal(f"vec_{name}_{nregs}", source, ["src", "niter"], ["out"])
        best = None
        attempts = []
        for threads in threads_choices:
            src = mx.random.uniform(
                low=0.25, high=1.25, shape=(threads + nregs,), dtype=mx.float16
            )
            try:
                t0, t1, finite = two_point(
                    kernel, src, threads, out_dtype, n0, n1, repeats
                )
            except RuntimeError as exc:
                detail = next(
                    (line for line in reversed(str(exc).splitlines()) if line.strip()),
                    str(exc),
                )
                attempts.append({"threads": threads, "error": detail})
                print(f"  {name:16} threads={threads} 编译或运行失败", flush=True)
                continue
            ratio = t1 / t0 if t0 > 0 else 0.0
            valid = finite and (t1 - t0) > 0.002 and ratio >= 0.7 * (n1 / n0)
            gops = None
            if valid:
                gops = threads * ops_per_iter * (n1 - n0) / (t1 - t0) / 1e9
            attempts.append(
                {
                    "threads": threads,
                    "seconds_short": t0,
                    "seconds_long": t1,
                    "finite": finite,
                    "valid": valid,
                    "gops": gops,
                }
            )
            shown = f"{gops:.1f} Gop/s" if valid else "无效"
            print(f"  {name:16} threads={threads:<8} {shown}", flush=True)
            if valid and (best is None or gops > best["gops"]):
                best = {"gops": gops, "threads": threads}
            release()
        rows.append(
            {
                "op": name,
                "dtype": "float16",
                "ops_per_iter_per_thread": ops_per_iter,
                "trip_short": n0,
                "trip_long": n1,
                "note": note,
                "gops": None if best is None else best["gops"],
                "threads": None if best is None else best["threads"],
                "attempts": attempts,
            }
        )
    return rows


def fmt_bytes(n):
    if n >= GIB and n % GIB == 0:
        return f"{n // GIB} GiB"
    if n >= GB and n % GB == 0:
        return f"{n // GB} GB"
    return f"{n / GIB:.2f} GiB"


def print_report(payload):
    info = payload["machine"]
    print(flush=True)
    print("算力 bench", flush=True)
    print(f"机型        {info['model']}", flush=True)
    print(f"内存        {fmt_bytes(info['memory_bytes'])}（统一内存）", flush=True)
    print(f"GPU         {info['gpu']}  {info['gpu_architecture']}", flush=True)
    print(f"Python      {info['python']}", flush=True)
    print(f"mlx         {info['mlx']}", flush=True)
    print("计数        矩阵 MAC 一次算 2 个 op", flush=True)
    print(flush=True)

    for key, title in (("fp16", "半精度 fp16 矩阵"), ("bf16", "bf16 矩阵")):
        print(title, flush=True)
        for row in payload[key]:
            print(
                f"  {row['m']}x{row['n']}x{row['k']:<6} "
                f"{row['seconds'] * 1e3:8.2f} ms  {row['tflops']:7.2f} TFLOPS"
                f"  ({row['tflops_min']:.2f}–{row['tflops_max']:.2f})",
                flush=True,
            )
        best = payload[f"{key}_best"]
        print(
            f"  最佳 {best['tflops']:.2f} TFLOPS  形状 {best['m']}x{best['n']}x{best['k']}",
            flush=True,
        )
        print(flush=True)

    for bits in (8, 4):
        print(f"int{bits} 量化矩阵乘（激活 fp16，affine，1 MAC = 2 op）", flush=True)
        for row in payload[f"int{bits}"]:
            print(
                f"  gs={row['group_size']:<3} {row['m']}x{row['n']}x{row['k']:<6} "
                f"{row['seconds'] * 1e3:8.2f} ms  {row['tflops']:7.2f} TOPS"
                f"  ({row['tflops_min']:.2f}–{row['tflops_max']:.2f})",
                flush=True,
            )
        chosen = payload[f"int{bits}_best"]
        print(
            f"  最佳 {chosen['tflops']:.2f} TOPS  gs={chosen['group_size']}"
            f"  形状 {chosen['m']}x{chosen['n']}x{chosen['k']}",
            flush=True,
        )
        print(flush=True)

    print(
        f"主存带宽  工作集 {fmt_bytes(payload['bandwidth_bytes'])}，GB/s = 1e9 字节/秒",
        flush=True,
    )
    print("  单向读只计加载，单向写只计存储，双向计读+写。", flush=True)
    labels = {"read": "单向读", "write": "单向写", "bidir": "双向"}
    best_bw = payload["bandwidth_best"]
    for kind in ("read", "write", "bidir"):
        for row in payload["bandwidth"]:
            if row["kind"] != kind:
                continue
            mark = "  ←" if row is best_bw[kind] else ""
            print(
                f"  {labels[kind]:4} {row['method']:16} {row['gbps']:7.1f} GB/s"
                f"  ({row['gbps_min']:.1f}–{row['gbps_max']:.1f}){mark}",
                flush=True,
            )
    print(flush=True)

    print(f"向量流式  fp16，元素数 {payload['stream_elements']}", flush=True)
    print("  大数组走一遍。归约和 cast 通常顶在带宽上。", flush=True)
    for row in payload["stream"]:
        print(
            f"  {row['op']:16} {row['shape']:10} {row['gops']:8.1f} Gop/s"
            f"  {row['gbps']:7.1f} GB/s",
            flush=True,
        )
    print(flush=True)

    print("向量寄存器算力  用长短两次迭代的时间差，去掉启动开销", flush=True)
    for row in payload["register"]:
        if row["gops"] is None:
            shown = "无效"
        else:
            shown = f"{row['gops']:.1f} Gop/s  threads={row['threads']}"
        print(f"  {row['op']:16} {shown}", flush=True)
        print(f"    {row['note']}", flush=True)
    print(flush=True)
    print(f"结果文件    {payload['result_path']}", flush=True)
    print(f"停止原因    {payload['status']}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="MLX compute and bandwidth bench")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, default=RESULT_PATH)
    return parser.parse_args()


def main():
    args = parse_args()
    if not mx.metal.is_available():
        raise SystemExit("Metal is not available")
    mx.random.seed(0)
    info = machine_info()
    print(f"{info['model']}  {fmt_bytes(info['memory_bytes'])}  mlx {info['mlx']}", flush=True)
    print("检查 kernel", flush=True)
    check_qmm()
    check_bandwidth_kernels()

    if args.quick:
        shapes = [(4096, 4096, 4096)]
        groups = (128,)
        nbytes = 64 * 1024 * 1024
        stream_n = 8 * 1024 * 1024
        warmup, repeats = 1, 2
        threads_choices = [256 * 512]
    else:
        shapes = [
            (4096, 4096, 4096),
            (5120, 5120, 5120),
            (6144, 6144, 6144),
            (7168, 7168, 7168),
            (8192, 8192, 8192),
        ]
        groups = (32, 64, 128)
        nbytes = 1 << 30
        stream_n = 1 << 29
        warmup, repeats = 2, 5
        threads_choices = [256 * 1024, 256 * 4096]

    gemm_rows = {}
    for dtype, label in ((mx.float16, "fp16"), (mx.bfloat16, "bf16")):
        print(f"{label} 矩阵", flush=True)
        rows = []
        for m, n, k in shapes:
            row = gemm_case(dtype, m, n, k, warmup, repeats)
            rows.append(row)
            print(
                f"  {m}x{n}x{k} {row['seconds'] * 1e3:.2f} ms {row['tflops']:.2f} TFLOPS",
                flush=True,
            )
        gemm_rows[label] = rows

    int_rows = {8: [], 4: []}
    for bits in (8, 4):
        print(f"int{bits}", flush=True)
        for m, n, k in shapes:
            for group in groups:
                row = quant_case(bits, group, m, n, k, warmup, repeats)
                int_rows[bits].append(row)
                print(
                    f"  gs={group} {m}x{n}x{k} {row['seconds'] * 1e3:.2f} ms {row['tflops']:.2f} TOPS",
                    flush=True,
                )

    print("带宽", flush=True)
    bandwidth_rows = bandwidth(nbytes, warmup, repeats, args.quick)
    print("向量流式", flush=True)
    stream_rows = streaming_vector(stream_n, warmup, repeats)
    print("向量寄存器", flush=True)
    register_rows = register_vector(threads_choices, repeats)

    payload = {
        "time_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "machine": info,
        "ops_per_mac": OPS_PER_MAC,
        "fp16": gemm_rows["fp16"],
        "fp16_best": max(gemm_rows["fp16"], key=lambda row: row["tflops"]),
        "bf16": gemm_rows["bf16"],
        "bf16_best": max(gemm_rows["bf16"], key=lambda row: row["tflops"]),
        "int8": int_rows[8],
        "int8_best": max(int_rows[8], key=lambda row: row["tflops"]),
        "int4": int_rows[4],
        "int4_best": max(int_rows[4], key=lambda row: row["tflops"]),
        "bandwidth_bytes": nbytes,
        "bandwidth": bandwidth_rows,
        "bandwidth_best": best_by_kind(bandwidth_rows),
        "stream_elements": stream_n,
        "stream": stream_rows,
        "register": register_rows,
        "status": "全部完成",
        "result_path": str(args.output),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print_report(payload)


if __name__ == "__main__":
    main()
