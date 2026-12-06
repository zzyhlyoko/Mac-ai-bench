#!/usr/bin/env python3
"""MLX compute and memory bench for this machine.

Counting
- Matrix MAC: one multiply-add is 2 ops, for both fp16 and bf16.
  TFLOPS or TOPS = 2 * M * N * K / seconds / 1e12.
- int8 / int4: MLX affine weight-only quantized matmul. Activations stay
  fp16. The same 2 * M * N * K count. This is the quantized GEMM's achieved
  rate, including dequantization inside the kernel.
- w8a8: native INT8×INT8→INT32 TensorOps (Metal 4 / M5+). Both operands are
  int8; the accumulator is int32; there is no mid-path dequant. Same
  2 * M * N * K count. Timed with GPU command-buffer timestamps via
  native_int_gemm_bench.mm. Skipped on chips without the kernel path.
- Bandwidth: GPU kernels on unified memory. There is no separate VRAM copy.
  Read counts bytes loaded, write counts bytes stored, both-directions
  counts loads plus stores. GB/s uses 1e9 bytes. Peak search uses GPU
  clock boost, multi-GiB working sets (evict SLC), high-ILP uint4 XOR
  loads, multi-buffer fan-out, STREAM-style triad, and GEMV weight-stream
  probes; report the best steady trimmed-mean per direction.
- SSD to memory: one sequential read of a modest file with the page cache
  bypassed. The file is written once and removed afterwards.
- Vector register rate: the op runs many times on values held in registers.
  Launch overhead is removed by subtracting a short trip count from a long
  one. Extra arithmetic used only to keep values finite is not counted, so
  those rates are conservative.
- Vector streaming rate: one pass over a large array. Reductions and casts
  are usually limited by memory. Exp, div and reciprocal streaming rates are
  reported next to the register rates.
- Depthwise Conv1d: MLX's depthwise_conv_1d kernel, not implicit GEMM.
  One thread per output, kernel_size scalar FMAs accumulated in float.
  Ops = 2 * layers * channels * kernel * outputs. The Gop/s figure is that
  count over wall time; it is not a matrix-unit rate.

Run from any working directory. See README.md next to this file.

  python compute_bench.py
  python compute_bench.py --quick
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import gc
import importlib.metadata
import json
import mmap
import os
import platform
import plistlib
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx

OPS_PER_MAC = 2
GB = 1_000_000_000
GIB = 1024**3
HERE = Path(__file__).resolve().parent
RESULT_PATH = HERE / "results" / "compute_bench.json"
W8A8_METAL = HERE / "kernels" / "w8a8_int32.metal"
W8A8_SOURCE = HERE / "native_int_gemm_bench.mm"
W8A8_BINARY = HERE / ".cache" / "native_int_gemm_bench"


def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def trimmed_mean(values):
    """Drop the smallest and largest sample, then average the rest."""
    ordered = sorted(values)
    if len(ordered) < 3:
        return sum(ordered) / len(ordered)
    kept = ordered[1:-1]
    return sum(kept) / len(kept)


def sysctl(name):
    return subprocess.check_output(
        ["sysctl", "-n", name],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


def _sysctl_int(name):
    return int(sysctl(name))


def machine_info():
    info = mx.device_info()
    clusters = []
    for index in range(8):
        try:
            name = sysctl(f"hw.perflevel{index}.name")
            cores = _sysctl_int(f"hw.perflevel{index}.physicalcpu")
        except (subprocess.CalledProcessError, ValueError):
            break
        if not name:
            break
        clusters.append({"name": name, "physical_cores": cores})
    gpu_cores = None
    gpu_name = info.get("device_name")
    try:
        raw = subprocess.check_output(
            ["system_profiler", "-json", "SPDisplaysDataType"],
            text=True,
        )
        display = json.loads(raw)["SPDisplaysDataType"][0]
        gpu_cores = int(display["sppci_cores"])
        gpu_name = display.get("sppci_model") or gpu_name
    except (subprocess.CalledProcessError, KeyError, IndexError, ValueError, json.JSONDecodeError):
        pass
    return {
        "model": sysctl("machdep.cpu.brand_string"),
        "cpu_physical_cores": _sysctl_int("hw.physicalcpu"),
        "cpu_logical_cores": _sysctl_int("hw.ncpu"),
        "cpu_clusters": clusters,
        "memory_bytes": _sysctl_int("hw.memsize"),
        "gpu": gpu_name,
        "gpu_cores": gpu_cores,
        "gpu_architecture": info.get("architecture"),
        "gpu_max_buffer_bytes": info.get("max_buffer_length"),
        "gpu_recommended_working_set_bytes": info.get(
            "max_recommended_working_set_size"
        ),
        "python": platform.python_version(),
        "mlx": importlib.metadata.version("mlx"),
    }


def cpu_config_text(info):
    parts = [f"{item['physical_cores']} {item['name']}" for item in info["cpu_clusters"]]
    detail = " + ".join(parts)
    total = info["cpu_physical_cores"]
    if detail:
        return f"{total} 核（{detail}）"
    return f"{total} 核"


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


# Legacy float4 add-reduction (kept for comparison).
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

# High-ILP read: 8 independent uint4 XOR streams, minimal ALU dependency.
READ_XOR8_SOURCE = r"""
    uint tid = thread_position_in_grid.x;
    uint stride = threads_per_grid.x * 8u;
    const device uint4* src4 = reinterpret_cast<const device uint4*>(src);
    uint4 a0 = uint4(0u);
    uint4 a1 = uint4(0u);
    uint4 a2 = uint4(0u);
    uint4 a3 = uint4(0u);
    uint4 a4 = uint4(0u);
    uint4 a5 = uint4(0u);
    uint4 a6 = uint4(0u);
    uint4 a7 = uint4(0u);
    for (uint i = tid * 8u; i + 7u < NVEC; i += stride) {
        a0 ^= src4[i];
        a1 ^= src4[i + 1u];
        a2 ^= src4[i + 2u];
        a3 ^= src4[i + 3u];
        a4 ^= src4[i + 4u];
        a5 ^= src4[i + 5u];
        a6 ^= src4[i + 6u];
        a7 ^= src4[i + 7u];
    }
    uint4 t = a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7;
    out[tid] = as_type<float>(t.x ^ t.y ^ t.z ^ t.w);
"""

# Dual-buffer fan-out: keep two address streams in flight.
READ_DUAL_XOR_SOURCE = r"""
    uint tid = thread_position_in_grid.x;
    uint stride = threads_per_grid.x * 4u;
    const device uint4* a4 = reinterpret_cast<const device uint4*>(src_a);
    const device uint4* b4 = reinterpret_cast<const device uint4*>(src_b);
    uint4 x0 = uint4(0u);
    uint4 x1 = uint4(0u);
    uint4 y0 = uint4(0u);
    uint4 y1 = uint4(0u);
    for (uint i = tid * 4u; i + 3u < NVEC; i += stride) {
        x0 ^= a4[i];
        y0 ^= b4[i];
        x1 ^= a4[i + 1u];
        y1 ^= b4[i + 1u];
        x0 ^= a4[i + 2u];
        y0 ^= b4[i + 2u];
        x1 ^= a4[i + 3u];
        y1 ^= b4[i + 3u];
    }
    uint4 t = x0 ^ x1 ^ y0 ^ y1;
    out[tid] = as_type<float>(t.x ^ t.y ^ t.z ^ t.w);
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

# Write with 4-way ILP stores per step.
WRITE_ILP4_SOURCE = r"""
    uint tid = thread_position_in_grid.x;
    uint stride = threads_per_grid.x * 4u;
    device float4* dst4 = reinterpret_cast<device float4*>(dst);
    float4 value = float4(seed[0]);
    for (uint i = tid * 4u; i + 3u < NVEC; i += stride) {
        dst4[i] = value;
        dst4[i + 1u] = value;
        dst4[i + 2u] = value;
        dst4[i + 3u] = value;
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

# STREAM triad: dst = src_b + scalar * src_a  (2 reads + 1 write).
TRIAD_SOURCE = r"""
    uint tid = thread_position_in_grid.x;
    uint stride = threads_per_grid.x * 4u;
    const device float4* a4 = reinterpret_cast<const device float4*>(src_a);
    const device float4* b4 = reinterpret_cast<const device float4*>(src_b);
    device float4* dst4 = reinterpret_cast<device float4*>(dst);
    float4 s = float4(seed[0]);
    for (uint i = tid * 4u; i + 3u < NVEC; i += stride) {
        dst4[i] = b4[i] + s * a4[i];
        dst4[i + 1u] = b4[i + 1u] + s * a4[i + 1u];
        dst4[i + 2u] = b4[i + 2u] + s * a4[i + 2u];
        dst4[i + 3u] = b4[i + 3u] + s * a4[i + 3u];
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
    source_b = mx.random.uniform(shape=(n_float,))
    seed = mx.array([1.25], dtype=mx.float32)
    mx.eval(source, source_b, seed)

    # XOR read must touch every uint and finish without faulting.
    reader = metal("check_read_xor8", READ_XOR8_SOURCE, ["src"], ["out"])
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
    if not bool(mx.all(mx.isfinite(partial)).item()):
        raise RuntimeError("xor8 read kernel produced a non-finite value")

    dual = metal("check_read_dual", READ_DUAL_XOR_SOURCE, ["src_a", "src_b"], ["out"])
    dual_out = launch(
        dual,
        [source, source_b],
        [("NVEC", nvec)],
        (threads, 1, 1),
        (256, 1, 1),
        [(threads,)],
        [mx.float32],
    )[0]
    mx.eval(dual_out)
    if not bool(mx.all(mx.isfinite(dual_out)).item()):
        raise RuntimeError("dual xor read kernel produced a non-finite value")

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

    writer4 = metal("check_write_ilp4", WRITE_ILP4_SOURCE, ["seed"], ["dst"])
    written4 = launch(
        writer4,
        [seed],
        [("NVEC", nvec)],
        (threads, 1, 1),
        (256, 1, 1),
        [(n_float,)],
        [mx.float32],
    )[0]
    mx.eval(written4)
    if abs(float(written4[0].item()) - 1.25) > 1e-6:
        raise RuntimeError("write ilp4 kernel mismatch")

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

    triad = metal("check_triad", TRIAD_SOURCE, ["src_a", "src_b", "seed"], ["dst"])
    triad_out = launch(
        triad,
        [source, source_b, seed],
        [("NVEC", nvec)],
        (threads, 1, 1),
        (256, 1, 1),
        [(n_float,)],
        [mx.float32],
    )[0]
    mx.eval(triad_out)
    # dst = b + 1.25 * a  (spot-check a few elements)
    ref = source_b[:64] + 1.25 * source[:64]
    err = float(mx.max(mx.abs(triad_out[:64] - ref)).item())
    if err > 1e-4:
        raise RuntimeError(f"triad kernel mismatch {err}")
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
        "seconds": trimmed_mean(samples),
        "seconds_min": min(samples),
        "seconds_max": max(samples),
        "tflops": trimmed_mean(rates),
        "tflops_min": min(rates),
        "tflops_max": max(rates),
        "tflops_samples": rates,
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
        "seconds": trimmed_mean(samples),
        "tflops": trimmed_mean(rates),
        "tflops_samples": rates,
        "tflops_min": min(rates),
        "tflops_max": max(rates),
        "ops_per_mac": OPS_PER_MAC,
    }
    release()
    return row


def apple_chip_generation():
    """Return Apple Silicon generation number (5 for M5), or 0 if unknown."""
    try:
        brand = sysctl("machdep.cpu.brand_string")
    except subprocess.CalledProcessError:
        return 0
    import re

    match = re.match(r"Apple M(\d+)", brand)
    return int(match.group(1)) if match else 0


def ensure_w8a8_binary():
    """Compile native_int_gemm_bench.mm if missing or stale. Return path or None."""
    if not W8A8_SOURCE.is_file() or not W8A8_METAL.is_file():
        return None
    W8A8_BINARY.parent.mkdir(parents=True, exist_ok=True)
    need = True
    if W8A8_BINARY.is_file():
        bin_mtime = W8A8_BINARY.stat().st_mtime
        need = bin_mtime < W8A8_SOURCE.stat().st_mtime
    if not need:
        return W8A8_BINARY
    cmd = [
        "clang++",
        "-std=c++17",
        "-O3",
        "-fobjc-arc",
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
        str(W8A8_SOURCE),
        "-o",
        str(W8A8_BINARY),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        detail = ""
        if isinstance(exc, subprocess.CalledProcessError):
            detail = (exc.stderr or exc.stdout or "").strip()
        raise RuntimeError(f"failed to build W8A8 bench binary: {detail or exc}") from exc
    return W8A8_BINARY


def w8a8_supported():
    """True when this Mac can run the native INT8 TensorOps path."""
    if apple_chip_generation() < 5:
        return False
    if not W8A8_SOURCE.is_file() or not W8A8_METAL.is_file():
        return False
    return True


def w8a8_cases(shapes, warmup, repeats):
    """Run native W8A8 INT8×INT8→INT32 GEMM via the Metal helper binary."""
    binary = ensure_w8a8_binary()
    if binary is None:
        raise RuntimeError("W8A8 sources missing")
    # Metal library compile + first dispatch need a few warmups beyond MLX GEMM.
    w8_warmup = max(int(warmup), 5)
    cmd = [
        str(binary),
        "--metal",
        str(W8A8_METAL),
        "--json",
        "--warmup",
        str(w8_warmup),
        "--repeats",
        str(repeats),
    ]
    for m, n, k in shapes:
        cmd.extend(["--shape", f"{m},{n},{k}"])
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    payload = json.loads(proc.stdout)
    rows = payload.get("rows") or []
    if not rows:
        raise RuntimeError("W8A8 bench returned no rows")
    return rows


def thread_list(nbytes, quick, vecs_per_step=4):
    """Thread counts that evenly tile NVEC for a given per-step vector width."""
    nvec = (nbytes // 4) // 4  # float4 / uint4 vectors in the buffer
    if quick:
        candidates = [256 * 512, 256 * 2048]
    else:
        candidates = [
            256 * 256,
            256 * 512,
            256 * 1024,
            256 * 2048,
            256 * 4096,
            256 * 8192,
            256 * 16384,
        ]
    out = []
    for threads in candidates:
        if threads > nvec:
            continue
        if nvec % (threads * vecs_per_step) == 0:
            out.append(threads)
    return out or [256 * 512]


def pick_bandwidth_bytes(memory_bytes, quick):
    """Pick a working set large enough to miss SLC but leave headroom."""
    if quick:
        return 64 * 1024 * 1024
    # Prefer 4 GiB on ≥32 GiB machines; else 2 GiB; floor 1 GiB.
    if memory_bytes >= 48 * GIB:
        target = 4 * GIB
    elif memory_bytes >= 24 * GIB:
        target = 2 * GIB
    else:
        target = 1 * GIB
    # Dual-buffer / triad needs ~3x resident; clamp to ~1/6 of RAM.
    cap = max(1 * GIB, (memory_bytes // 6) // GIB * GIB)
    nbytes = min(target, cap)
    # Must be divisible by 256*16 floats for the widest thread/ILP grids.
    align = 256 * 16 * 4
    return max(align, nbytes - (nbytes % align))


def boost_gpu_clocks(rounds=24):
    """Burn GEMMs so GPU clocks rise before bandwidth samples."""
    left = mx.random.uniform(shape=(4096, 4096), dtype=mx.float16)
    right = mx.random.uniform(shape=(4096, 4096), dtype=mx.float16)
    mx.eval(left, right)
    for _ in range(rounds):
        mx.eval(left @ right)
        left, right = right, left
    mx.synchronize()
    release(left, right)


def sync_samples_bandwidth(fn, warmup, repeats, inner=2):
    """Extra inner passes amortize launch; longer warmup for steady clocks."""
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(inner):
            mx.eval(fn())
        mx.synchronize()
        samples.append((time.perf_counter() - start) / inner)
    return samples


def gemv_stream_bandwidth(nbytes, warmup, repeats):
    """Decode-like weight stream: many fp16 GEMVs covering ~nbytes of weights."""
    hidden = 2048
    bytes_per_col = hidden * 2
    cols = max(256, (nbytes // bytes_per_col))
    # Keep under a single contiguous allocation limit; chunk into panels.
    panel_cols = min(cols, (512 * 1024 * 1024) // bytes_per_col)
    panels = []
    remaining = cols
    while remaining > 0:
        width = min(panel_cols, remaining)
        panels.append(mx.random.normal((hidden, width), dtype=mx.float16))
        remaining -= width
    vec = mx.random.normal((1, hidden), dtype=mx.float16)
    mx.eval(panels + [vec])
    counted = sum(int(p.size) * 2 for p in panels)

    def once():
        acc = vec @ panels[0]
        for panel in panels[1:]:
            acc = acc + (vec @ panel)
        return mx.sum(acc)

    samples = sync_samples_bandwidth(once, warmup=max(warmup, 3), repeats=repeats, inner=1)
    rates = [counted / t / GB for t in samples]
    release(*panels, vec)
    return {
        "kind": "read",
        "method": "gemv stream",
        "threads": 0,
        "bytes": counted,
        "seconds": trimmed_mean(samples),
        "gbps": trimmed_mean(rates),
        "gbps_samples": rates,
        "gbps_min": min(rates),
        "gbps_max": max(rates),
        "panels": len(panels),
        "hidden": hidden,
    }


def bandwidth(nbytes, warmup, repeats, quick):
    """Hunt peak steady unified-memory bandwidth on this GPU."""
    n_float = nbytes // 4
    nvec = n_float // 4
    print(
        f"  提频预热（GEMM）… 工作集 {fmt_bytes(nbytes)}",
        flush=True,
    )
    boost_gpu_clocks(rounds=8 if quick else 24)

    source = mx.random.uniform(shape=(n_float,))
    source_b = mx.random.uniform(shape=(n_float,))
    dest = mx.zeros((n_float,), dtype=mx.float32)
    seed = mx.array([1.25], dtype=mx.float32)
    scalar = mx.array(1.25, dtype=mx.float32)
    mx.eval(source, source_b, dest, seed, scalar)

    reader_add = metal("bw_read_add", READ_SOURCE, ["src"], ["out"])
    reader_xor = metal("bw_read_xor8", READ_XOR8_SOURCE, ["src"], ["out"])
    reader_dual = metal(
        "bw_read_dual", READ_DUAL_XOR_SOURCE, ["src_a", "src_b"], ["out"]
    )
    writer = metal("bw_write", WRITE_SOURCE, ["seed"], ["dst"])
    writer_ilp = metal("bw_write_ilp4", WRITE_ILP4_SOURCE, ["seed"], ["dst"])
    copier = metal("bw_copy", COPY_SOURCE, ["src"], ["dst"])
    triad = metal("bw_triad", TRIAD_SOURCE, ["src_a", "src_b", "seed"], ["dst"])

    bw_warmup = max(int(warmup), 2 if quick else 5)
    bw_repeats = max(int(repeats), 3 if quick else 9)
    rows = []

    def record(kind, method, threads, samples, counted_bytes, **extra):
        rates = [counted_bytes / t / GB for t in samples]
        row = {
            "kind": kind,
            "method": method,
            "threads": threads,
            "bytes": counted_bytes,
            "seconds": trimmed_mean(samples),
            "gbps": trimmed_mean(rates),
            "gbps_samples": rates,
            "gbps_min": min(rates),
            "gbps_max": max(rates),
        }
        row.update(extra)
        rows.append(row)
        print(
            f"  {kind:6} {method:16} threads={threads:<8} "
            f"{trimmed_mean(rates):7.1f} GB/s"
            f"  ({min(rates):.1f}–{max(rates):.1f})",
            flush=True,
        )

    # --- reads ---
    for threads in thread_list(nbytes, quick, vecs_per_step=8):
        def read_xor(threads=threads):
            return launch(
                reader_xor,
                [source],
                [("NVEC", nvec)],
                (threads, 1, 1),
                (256, 1, 1),
                [(threads,)],
                [mx.float32],
            )[0]

        samples = sync_samples_bandwidth(
            read_xor, warmup=bw_warmup, repeats=bw_repeats, inner=2 if not quick else 1
        )
        record("read", "uint4 xor8", threads, samples, nbytes)

    for threads in thread_list(nbytes, quick, vecs_per_step=4):
        def read_add(threads=threads):
            return launch(
                reader_add,
                [source],
                [("NVEC", nvec)],
                (threads, 1, 1),
                (256, 1, 1),
                [(threads,)],
                [mx.float32],
            )[0]

        samples = sync_samples_bandwidth(
            read_add, warmup=max(2, bw_warmup // 2), repeats=bw_repeats, inner=1
        )
        record("read", "float4 load", threads, samples, nbytes)

        def read_dual(threads=threads):
            return launch(
                reader_dual,
                [source, source_b],
                [("NVEC", nvec)],
                (threads, 1, 1),
                (256, 1, 1),
                [(threads,)],
                [mx.float32],
            )[0]

        samples = sync_samples_bandwidth(
            read_dual, warmup=bw_warmup, repeats=bw_repeats, inner=2 if not quick else 1
        )
        record("read", "dual uint4 xor", threads, samples, nbytes * 2)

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

        samples = sync_samples_bandwidth(
            copy_once, warmup=max(2, bw_warmup // 2), repeats=bw_repeats, inner=1
        )
        record("bidir", "float4 copy", threads, samples, nbytes * 2)

        def triad_once(threads=threads):
            return launch(
                triad,
                [source, source_b, seed],
                [("NVEC", nvec)],
                (threads, 1, 1),
                (256, 1, 1),
                [(n_float,)],
                [mx.float32],
            )[0]

        samples = sync_samples_bandwidth(
            triad_once, warmup=bw_warmup, repeats=bw_repeats, inner=1
        )
        # Triad: 2 reads + 1 write.
        record("bidir", "stream triad", threads, samples, nbytes * 3)

    for threads in thread_list(nbytes, quick, vecs_per_step=1):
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

        samples = sync_samples_bandwidth(
            write_once, warmup=max(2, bw_warmup // 2), repeats=bw_repeats, inner=1
        )
        record("write", "float4 store", threads, samples, nbytes)

    for threads in thread_list(nbytes, quick, vecs_per_step=4):
        def write_ilp(threads=threads):
            return launch(
                writer_ilp,
                [seed],
                [("NVEC", nvec)],
                (threads, 1, 1),
                (256, 1, 1),
                [(n_float,)],
                [mx.float32],
            )[0]

        samples = sync_samples_bandwidth(
            write_ilp, warmup=bw_warmup, repeats=bw_repeats, inner=2 if not quick else 1
        )
        record("write", "float4 store×4", threads, samples, nbytes)

    # MLX builtins as sanity baselines.
    samples = sync_samples_bandwidth(
        lambda: mx.sum(source), warmup=bw_warmup, repeats=bw_repeats, inner=1
    )
    record("read", "mx.sum", 0, samples, nbytes)
    samples = sync_samples_bandwidth(
        lambda: source + scalar, warmup=max(2, bw_warmup // 2), repeats=bw_repeats, inner=1
    )
    record("bidir", "x + scalar", 0, samples, nbytes * 2)
    # Two-array add: closer to dual-issue reads + one write.
    samples = sync_samples_bandwidth(
        lambda: source + source_b,
        warmup=bw_warmup,
        repeats=bw_repeats,
        inner=1,
    )
    record("bidir", "x + y", 0, samples, nbytes * 3)

    # Decode-shaped weight stream (often sustains higher than micro load kernels).
    if not quick:
        print("  gemv 权重流…", flush=True)
        boost_gpu_clocks(rounds=8)
        gemv_row = gemv_stream_bandwidth(nbytes, bw_warmup, bw_repeats)
        rows.append(gemv_row)
        print(
            f"  {gemv_row['kind']:6} {gemv_row['method']:16} threads={gemv_row['threads']:<8} "
            f"{gemv_row['gbps']:7.1f} GB/s"
            f"  ({gemv_row['gbps_min']:.1f}–{gemv_row['gbps_max']:.1f})",
            flush=True,
        )

    # Correctness spot-checks after the timed runs.
    check_threads = thread_list(nbytes, quick, vecs_per_step=4)[0]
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
    xor_out = launch(
        reader_xor,
        [source],
        [("NVEC", nvec)],
        (check_threads, 1, 1),
        (256, 1, 1),
        [(check_threads,)],
        [mx.float32],
    )[0]
    mx.eval(xor_out)
    if not bool(mx.all(mx.isfinite(xor_out)).item()):
        raise RuntimeError("full xor read non-finite")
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
        seconds = trimmed_mean(samples)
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


# One modest file. Writes happen once; timed work is sequential read.
SSD_BYTES = 256 * 1024 * 1024
SSD_CHUNK = 4 * 1024 * 1024
F_NOCACHE = 48


def _disk_description(path):
    try:
        df = subprocess.check_output(["df", "-P", path], text=True).splitlines()[1].split()
        device = df[0]
        plist = subprocess.check_output(["diskutil", "info", "-plist", device])
        info = plistlib.loads(plist)
    except (subprocess.CalledProcessError, IndexError, plistlib.InvalidFileException):
        return {"path": str(path)}
    whole = info.get("ParentWholeDisk") or device
    media = {}
    try:
        media = plistlib.loads(subprocess.check_output(["diskutil", "info", "-plist", whole]))
    except (subprocess.CalledProcessError, plistlib.InvalidFileException):
        media = info
    return {
        "path": str(path),
        "device": device,
        "volume_name": info.get("VolumeName"),
        "media_name": media.get("MediaName") or info.get("MediaName"),
        "solid_state": bool(media.get("SolidState") or info.get("SolidState")),
        "internal": bool(media.get("Internal") or info.get("Internal")),
        "protocol": media.get("BusProtocol") or info.get("BusProtocol"),
        "size_bytes": media.get("TotalSize") or info.get("TotalSize"),
    }


def ssd_to_memory(nbytes, warmup, repeats, directory):
    if nbytes % SSD_CHUNK or SSD_CHUNK % 4096:
        raise RuntimeError("SSD size must be a multiple of the 4 MiB chunk")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
    libc.pread.restype = ctypes.c_ssize_t
    libc.pwrite.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
    libc.pwrite.restype = ctypes.c_ssize_t
    buf = mmap.mmap(-1, SSD_CHUNK)
    ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    pattern = os.urandom(SSD_CHUNK)
    buf[:] = pattern
    fd, path = tempfile.mkstemp(prefix=".ssd-read-", dir=directory)
    try:
        os.ftruncate(fd, nbytes)
        fcntl.fcntl(fd, F_NOCACHE, 1)
        offset = 0
        while offset < nbytes:
            written = libc.pwrite(fd, ptr, SSD_CHUNK, offset)
            if written != SSD_CHUNK:
                err = ctypes.get_errno()
                raise OSError(err, f"SSD write failed at {offset}: {written}")
            offset += SSD_CHUNK
        os.fsync(fd)

        def read_once():
            offset = 0
            while offset < nbytes:
                got = libc.pread(fd, ptr, SSD_CHUNK, offset)
                if got != SSD_CHUNK:
                    err = ctypes.get_errno()
                    raise OSError(err, f"SSD read failed at {offset}: {got}")
                offset += got
            return buf[0]

        for _ in range(warmup):
            read_once()
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            read_once()
            samples.append(time.perf_counter() - start)
        # Keep the last byte live so the reads cannot be skipped.
        checksum = buf[0]
    finally:
        os.close(fd)
        os.remove(path)
    rates = [nbytes / t / GB for t in samples]
    disk = _disk_description(directory)
    return {
        "direction": "ssd_to_memory",
        "bytes": nbytes,
        "chunk_bytes": SSD_CHUNK,
        "bytes_written": nbytes,
        "reads": warmup + repeats,
        "warmup": warmup,
        "repeats": repeats,
        "seconds": trimmed_mean(samples),
        "gbps": trimmed_mean(rates),
        "gbps_min": min(rates),
        "gbps_max": max(rates),
        "gbps_samples": rates,
        "checksum": checksum,
        "cache": "F_NOCACHE",
        "disk": disk,
    }


def depthwise_conv_case(
    channels, kernel, length_in, layers, dtype, warmup, repeats, batch=1
):
    """Time mx.conv1d on the fully-separable path (groups == channels).

    MLX dispatches depthwise_conv_1d: one thread per output element, a
    scalar float FMA loop of length `kernel`. This is not implicit GEMM.
    """
    length_out = length_in - kernel + 1
    if length_out < 1:
        raise RuntimeError("conv input shorter than the kernel")
    weights = [
        mx.random.uniform(shape=(channels, kernel, 1)).astype(dtype)
        for _ in range(layers)
    ]
    inputs = [
        mx.random.uniform(shape=(batch, length_in, channels)).astype(dtype)
        for _ in range(layers)
    ]
    mx.eval(*weights, *inputs)

    def run():
        return [
            mx.conv1d(x, w, stride=1, padding=0, dilation=1, groups=channels)
            for x, w in zip(inputs, weights)
        ]

    samples = sync_samples(run, iters=1, warmup=warmup, repeats=repeats)
    got = run()
    mx.eval(*got)
    if got[0].shape != (batch, length_out, channels):
        raise RuntimeError(f"depthwise conv shape {got[0].shape}")
    if not bool(mx.all(mx.isfinite(got[0])).item()):
        raise RuntimeError("depthwise conv produced a non-finite value")
    macs = layers * batch * channels * kernel * length_out
    flops = OPS_PER_MAC * macs
    elem_bytes = 2 if dtype in (mx.float16, mx.bfloat16) else 4
    # Unique traffic: each input, weight and output element once. The kernel
    # reloads the window for every output, so issued loads are larger when
    # many outputs share inputs; those extra loads hit cache.
    nbytes = layers * (
        batch * (length_in + length_out) * channels + kernel * channels
    ) * elem_bytes
    issued = (
        layers * batch * length_out * channels * (kernel + kernel + 1) * elem_bytes
    )
    gops = [flops / t / 1e9 for t in samples]
    gbps = [nbytes / t / GB for t in samples]
    row = {
        "kernel": "depthwise_conv_1d",
        "dtype": str(dtype).split(".")[-1],
        "channels": channels,
        "kernel_size": kernel,
        "length_in": length_in,
        "length_out": length_out,
        "batch": batch,
        "layers": layers,
        "groups": channels,
        "seconds": trimmed_mean(samples),
        "seconds_min": min(samples),
        "seconds_max": max(samples),
        "gops": trimmed_mean(gops),
        "gops_min": min(gops),
        "gops_max": max(gops),
        "gbps": trimmed_mean(gbps),
        "gbps_min": min(gbps),
        "gbps_max": max(gbps),
        "ops": flops,
        "bytes": nbytes,
        "issued_bytes": issued,
        "ops_per_mac": OPS_PER_MAC,
    }
    release()
    return row


CONV_BYTE_CAP = 2 << 30


def _conv_unique_bytes(dtype, channels, kernel, length_in, length_out, batch, layers):
    elem = 2 if dtype in (mx.float16, mx.bfloat16) else 4
    return layers * (
        batch * (length_in + length_out) * channels + kernel * channels
    ) * elem


def depthwise_conv_sweep(warmup, repeats, quick):
    """Sweep depthwise_conv_1d shapes and keep the fastest Gop/s.

    The first wave varies channels and output length at kernel 4. Later waves
    vary kernel size, then batch and dtype around the fastest shape. A shape
    over 2 GiB is shrunk or skipped.
    """
    seen = set()
    plans = []

    def add(dtype, channels, kernel, length_out, batch=1, layers=1):
        length_in = length_out + kernel - 1
        if length_out < 1 or channels < 1 or batch < 1:
            return
        nbytes = _conv_unique_bytes(
            dtype, channels, kernel, length_in, length_out, batch, layers
        )
        if nbytes > CONV_BYTE_CAP:
            return
        key = (str(dtype), channels, kernel, length_out, batch, layers)
        if key in seen:
            return
        seen.add(key)
        plans.append((dtype, channels, kernel, length_in, layers, batch))

    if quick:
        add(mx.bfloat16, 8192, 4, 1)
        add(mx.bfloat16, 8192, 4, 1024)
    else:
        add(mx.bfloat16, 8192, 4, 1, layers=1)
        add(mx.bfloat16, 8192, 4, 1, layers=30)
        for channels in (1024, 4096, 8192, 16384, 32768):
            for length_out in (128, 512, 2048, 8192, 32768):
                add(mx.bfloat16, channels, 4, length_out)

    rows = []

    def measure(plan):
        dtype, channels, kernel, length_in, layers, batch = plan
        row = depthwise_conv_case(
            channels,
            kernel,
            length_in,
            layers,
            dtype,
            warmup,
            repeats,
            batch=batch,
        )
        rows.append(row)
        print(
            f"  {row['dtype']:8} B={batch:<3} C={channels:<5} K={kernel:<3} "
            f"Tout={row['length_out']:<5} 层={layers:<2} "
            f"{row['seconds'] * 1e3:8.3f} ms {row['gops']:8.1f} Gop/s "
            f"{row['gbps']:7.1f} GB/s",
            flush=True,
        )
        return row

    print("深度可分离 Conv1d  扫形状", flush=True)
    for plan in plans:
        measure(plan)
    if quick or not rows:
        return rows

    def pending():
        done = {
            (
                row["dtype"],
                row["channels"],
                row["kernel_size"],
                row["length_in"],
                row["layers"],
                row["batch"],
            )
            for row in rows
        }
        for plan in plans:
            dtype, channels, kernel, length_in, layers, batch = plan
            key = (
                str(dtype).split(".")[-1],
                channels,
                kernel,
                length_in,
                layers,
                batch,
            )
            if key not in done:
                yield plan

    def fit_length(dtype, channels, kernel, length_out, batch):
        tout = length_out
        while tout >= 128:
            length_in = tout + kernel - 1
            nbytes = _conv_unique_bytes(
                dtype, channels, kernel, length_in, tout, batch, 1
            )
            if nbytes <= CONV_BYTE_CAP:
                return tout
            tout //= 2
        return None

    base = max(rows, key=lambda row: row["gops"])
    channels = base["channels"]
    length_out = base["length_out"]
    print(
        f"  围绕 C={channels} Tout={length_out} 扫核长",
        flush=True,
    )
    for kernel in (1, 8, 12, 16, 20, 24, 32, 64):
        add(mx.bfloat16, channels, kernel, length_out)
    for plan in pending():
        measure(plan)

    peaked = max(rows, key=lambda row: row["gops"])
    print(
        f"  围绕 C={peaked['channels']} K={peaked['kernel_size']} "
        f"Tout={peaked['length_out']} 扫 batch 和 dtype",
        flush=True,
    )
    for batch in (2, 4, 8, 16):
        tout = fit_length(
            mx.bfloat16,
            peaked["channels"],
            peaked["kernel_size"],
            peaked["length_out"],
            batch,
        )
        if tout is not None:
            add(
                mx.bfloat16,
                peaked["channels"],
                peaked["kernel_size"],
                tout,
                batch=batch,
            )
    for dtype in (mx.float16, mx.float32):
        tout = fit_length(
            dtype,
            peaked["channels"],
            peaked["kernel_size"],
            peaked["length_out"],
            1,
        )
        if tout is not None:
            add(dtype, peaked["channels"], peaked["kernel_size"], tout)
    for plan in pending():
        measure(plan)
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
    print(f"CPU         {info['model']}", flush=True)
    print(f"CPU 配置    {cpu_config_text(info)}", flush=True)
    gpu_cores = info.get("gpu_cores")
    gpu_config = f"{gpu_cores} 核" if gpu_cores else "核数未知"
    print(f"GPU         {info['gpu']}  {info['gpu_architecture']}", flush=True)
    print(f"GPU 配置    {gpu_config}", flush=True)
    print(f"内存        {fmt_bytes(info['memory_bytes'])}（统一内存）", flush=True)
    print(f"Python      {info['python']}", flush=True)
    print(f"mlx         {info['mlx']}", flush=True)
    print("计数        矩阵 MAC 一次算 2 个 op", flush=True)
    print("汇总        预热 1 次，测量 5 次，去掉最大和最小后取均值", flush=True)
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

    w8 = payload.get("w8a8") or []
    w8_status = payload.get("w8a8_status") or ""
    print("W8A8 原生整数矩阵乘（INT8×INT8→INT32，无反量化，1 MAC = 2 op）", flush=True)
    if not w8:
        print(f"  跳过  {w8_status or '不可用'}", flush=True)
        print(flush=True)
    else:
        for row in w8:
            print(
                f"  {row['m']}x{row['n']}x{row['k']:<6} "
                f"{row['seconds'] * 1e3:8.2f} ms  {row['tflops']:7.2f} TOPS"
                f"  ({row['tflops_min']:.2f}–{row['tflops_max']:.2f})",
                flush=True,
            )
        best = payload["w8a8_best"]
        print(
            f"  最佳 {best['tflops']:.2f} TOPS  形状 {best['m']}x{best['n']}x{best['k']}",
            flush=True,
        )
        print(flush=True)

    print(
        f"主存带宽  工作集 {fmt_bytes(payload['bandwidth_bytes'])}，GB/s = 1e9 字节/秒",
        flush=True,
    )
    print(
        "  单向读只计加载，单向写只计存储，双向按实际读+写字节计"
        "（triad/x+y 为 2读+1写）。每种写法只列最快线程档；箭头为该方向总冠军。",
        flush=True,
    )
    if payload.get("bandwidth_boost"):
        print("  测量前做了 GEMM 提频预热。", flush=True)
    labels = {"read": "单向读", "write": "单向写", "bidir": "双向"}
    best_bw = payload["bandwidth_best"]
    # Collapse thread sweeps: keep the fastest row per (kind, method).
    method_best = {}
    for row in payload["bandwidth"]:
        key = (row["kind"], row["method"])
        cur = method_best.get(key)
        if cur is None or row["gbps"] > cur["gbps"]:
            method_best[key] = row
    for kind in ("read", "write", "bidir"):
        kind_rows = [
            row for (k, _), row in method_best.items() if k == kind
        ]
        kind_rows.sort(key=lambda row: -row["gbps"])
        for row in kind_rows:
            mark = "  ←" if row is best_bw.get(kind) else ""
            print(
                f"  {labels[kind]:4} {row['method']:16} {row['gbps']:7.1f} GB/s"
                f"  ({row['gbps_min']:.1f}–{row['gbps_max']:.1f}){mark}",
                flush=True,
            )
    print(flush=True)

    ssd = payload["ssd_to_memory"]
    disk = ssd["disk"]
    disk_bits = []
    if disk.get("media_name"):
        disk_bits.append(str(disk["media_name"]))
    if disk.get("protocol"):
        disk_bits.append(str(disk["protocol"]))
    if disk.get("internal"):
        disk_bits.append("内置")
    if disk.get("solid_state"):
        disk_bits.append("固态")
    where = "，".join(disk_bits) if disk_bits else disk.get("device", "")
    print(
        f"SSD → 内存  顺序读 {fmt_bytes(ssd['bytes'])}，绕过页缓存，GB/s = 1e9 字节/秒",
        flush=True,
    )
    print(
        f"  只写入一次 {fmt_bytes(ssd['bytes_written'])}，随后读 {ssd['reads']} 次"
        f"（预热 {ssd['warmup']} 次，测量 {ssd['repeats']} 次）",
        flush=True,
    )
    print(f"  磁盘        {where}", flush=True)
    print(
        f"  读取        {ssd['gbps']:7.1f} GB/s"
        f"  ({ssd['gbps_min']:.1f}–{ssd['gbps_max']:.1f})",
        flush=True,
    )
    print(flush=True)

    print(
        "深度可分离 Conv1d  MLX depthwise_conv_1d，不是矩阵乘",
        flush=True,
    )
    print(
        "  每个输出一个线程，核长次标量乘加，累加在 float。"
        "op = 2 × 批 × 层 × 通道 × 核长 × 输出长度。"
        "GB/s 按输入、权重、输出各计一次。箭头是扫到的最高 Gop/s。",
        flush=True,
    )
    conv_best = payload.get("depthwise_conv_best")
    for row in payload["depthwise_conv"]:
        mark = "  ←" if row is conv_best else ""
        print(
            f"  {row['dtype']:8} B={row['batch']:<3} C={row['channels']:<5} "
            f"K={row['kernel_size']:<3} Tout={row['length_out']:<5} "
            f"层={row['layers']:<2} "
            f"{row['seconds'] * 1e3:8.3f} ms  {row['gops']:8.1f} Gop/s"
            f"  {row['gbps']:7.1f} GB/s"
            f"  ({row['gops_min']:.1f}–{row['gops_max']:.1f}){mark}",
            flush=True,
        )
    if conv_best is not None:
        print(
            f"  最高 {conv_best['gops']:.1f} Gop/s  "
            f"{conv_best['dtype']} B={conv_best['batch']} "
            f"C={conv_best['channels']} K={conv_best['kernel_size']} "
            f"Tout={conv_best['length_out']} 层={conv_best['layers']}",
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
    parser.add_argument(
        "--bandwidth-only",
        action="store_true",
        help="only run the unified-memory bandwidth suite",
    )
    parser.add_argument(
        "--ops-only",
        action="store_true",
        help="only run the Kirin-aligned vector/fused ops suite",
    )
    parser.add_argument(
        "--suite",
        action="append",
        default=None,
        help=(
            "ops suite: all|vector|vector_register|vector_stream|fused|layout|"
            "mixed|legacy (repeatable; legacy = old stream/register benches)"
        ),
    )
    parser.add_argument(
        "--ops-output",
        type=Path,
        default=HERE / "results" / "ops_suite.json",
        help="JSON path for ops suite results",
    )
    parser.add_argument(
        "--no-sync-compute-bench",
        action="store_true",
        help="do not merge ops summary into results/compute_bench.json",
    )
    parser.add_argument("--output", type=Path, default=RESULT_PATH)
    return parser.parse_args()


def main():
    args = parse_args()
    if not mx.metal.is_available():
        raise SystemExit("Metal is not available")
    mx.random.seed(0)
    info = machine_info()
    print(
        f"{info['model']}  {cpu_config_text(info)}  "
        f"GPU {info.get('gpu_cores') or '?'} 核  "
        f"{fmt_bytes(info['memory_bytes'])}  mlx {info['mlx']}",
        flush=True,
    )
    if args.ops_only:
        from ops.runner import run_ops_suite

        suites = args.suite or ["all"]
        run_ops_suite(
            suites=suites,
            quick=args.quick,
            output=args.ops_output,
            machine=info,
            sync_compute_bench=not args.no_sync_compute_bench,
            compute_bench_path=args.output,
        )
        return

    print("检查 kernel", flush=True)
    if not args.bandwidth_only:
        check_qmm()
    check_bandwidth_kernels()

    if args.quick:
        shapes = [(4096, 4096, 4096)]
        groups = (128,)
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
        stream_n = 1 << 29
        warmup, repeats = 1, 5
        threads_choices = [256 * 1024, 256 * 4096]

    nbytes = pick_bandwidth_bytes(info["memory_bytes"], args.quick)

    if args.bandwidth_only:
        print("带宽（极限稳态）", flush=True)
        bandwidth_rows = bandwidth(nbytes, warmup, repeats, args.quick)
        payload = {
            "time_local": datetime.now().astimezone().isoformat(timespec="seconds"),
            "machine": info,
            "ops_per_mac": OPS_PER_MAC,
            "bandwidth_bytes": nbytes,
            "bandwidth_boost": True,
            "bandwidth": bandwidth_rows,
            "bandwidth_best": best_by_kind(bandwidth_rows),
            "status": "bandwidth-only",
            "result_path": str(args.output),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        print()
        print(
            f"主存带宽  工作集 {fmt_bytes(nbytes)}，GB/s = 1e9 字节/秒",
            flush=True,
        )
        print("  测量前 GEMM 提频；每种写法只列最快线程档；箭头为方向总冠军。", flush=True)
        labels = {"read": "单向读", "write": "单向写", "bidir": "双向"}
        best_bw = payload["bandwidth_best"]
        method_best = {}
        for row in bandwidth_rows:
            key = (row["kind"], row["method"])
            cur = method_best.get(key)
            if cur is None or row["gbps"] > cur["gbps"]:
                method_best[key] = row
        for kind in ("read", "write", "bidir"):
            kind_rows = [row for (k, _), row in method_best.items() if k == kind]
            kind_rows.sort(key=lambda row: -row["gbps"])
            for row in kind_rows:
                mark = "  ←" if row is best_bw.get(kind) else ""
                print(
                    f"  {labels[kind]:4} {row['method']:16} {row['gbps']:7.1f} GB/s"
                    f"  ({row['gbps_min']:.1f}–{row['gbps_max']:.1f}){mark}",
                    flush=True,
                )
        print(f"结果已写入 {args.output}", flush=True)
        return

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

    w8a8_rows = []
    w8a8_status = "全部完成"
    print("w8a8", flush=True)
    if not w8a8_supported():
        chip = apple_chip_generation()
        if chip and chip < 5:
            w8a8_status = f"需要 Apple M5+（当前 M{chip}）"
        elif not W8A8_SOURCE.is_file() or not W8A8_METAL.is_file():
            w8a8_status = "缺少 native_int_gemm_bench.mm 或 kernels/w8a8_int32.metal"
        else:
            w8a8_status = "本机不支持原生 W8A8 TensorOps 路径"
        print(f"  跳过  {w8a8_status}", flush=True)
    else:
        try:
            w8a8_rows = w8a8_cases(shapes, warmup, repeats)
            for row in w8a8_rows:
                print(
                    f"  {row['m']}x{row['n']}x{row['k']} "
                    f"{row['seconds'] * 1e3:.2f} ms {row['tflops']:.2f} TOPS",
                    flush=True,
                )
        except (RuntimeError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
            w8a8_status = f"运行失败：{exc}"
            print(f"  失败  {w8a8_status}", flush=True)
            w8a8_rows = []

    print("带宽（极限稳态）", flush=True)
    bandwidth_rows = bandwidth(nbytes, warmup, repeats, args.quick)
    ssd_bytes = 32 * 1024 * 1024 if args.quick else SSD_BYTES
    print(f"SSD → 内存  {fmt_bytes(ssd_bytes)}", flush=True)
    ssd_row = ssd_to_memory(ssd_bytes, warmup, repeats, HERE)
    print(
        f"  {ssd_row['gbps']:.1f} GB/s  写入一次 {fmt_bytes(ssd_row['bytes_written'])}",
        flush=True,
    )
    conv_rows = depthwise_conv_sweep(warmup, repeats, args.quick)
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
        "w8a8": w8a8_rows,
        "w8a8_best": (
            max(w8a8_rows, key=lambda row: row["tflops"]) if w8a8_rows else None
        ),
        "w8a8_status": w8a8_status,
        "bandwidth_bytes": nbytes,
        "bandwidth_boost": True,
        "bandwidth": bandwidth_rows,
        "bandwidth_best": best_by_kind(bandwidth_rows),
        "ssd_to_memory": ssd_row,
        "depthwise_conv": conv_rows,
        "depthwise_conv_best": (
            max(conv_rows, key=lambda row: row["gops"]) if conv_rows else None
        ),
        "stream_elements": stream_n,
        "stream": stream_rows,
        "register": register_rows,
        "w4a4": {
            "op": "w4a4_gemm",
            "dtype": "int4×int4",
            "status": "unsupported",
            "reason": "MLX 无原生 W4A4 TensorOps/量化 matmul 路径；W4A16 见 int4",
        },
        "status": "全部完成",
        "result_path": str(args.output),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print_report(payload)


if __name__ == "__main__":
    main()
