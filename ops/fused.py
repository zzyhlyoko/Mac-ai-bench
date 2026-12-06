"""Fused model ops aligned to MiniCPM5-2B shapes."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .common import (
    GB,
    boost_gpu,
    elem_bytes,
    print_row,
    rate_row,
    release,
    sync_samples,
    trimmed_mean,
)


def _bench(fn, *, count, unit, nbytes, warmup, repeats, **meta):
    samples_t = sync_samples(fn, warmup=warmup, repeats=repeats)
    seconds = trimmed_mean(samples_t)
    primary = count / seconds / 1e9
    return rate_row(
        primary=primary,
        samples=[count / t / 1e9 for t in samples_t],
        seconds=seconds,
        primary_unit=unit,
        gbps=(nbytes / seconds / GB) if nbytes else None,
        nbytes=nbytes,
        **meta,
    )


def run_fused(*, quick: bool, warmup: int, repeats: int) -> list[dict]:
    print("融合算子（MiniCPM5-2B 形状）", flush=True)
    boost_gpu(rounds=8 if quick else 16)
    rows: list[dict] = []

    # ---- SwiGLU width 6144 ----
    width = 6144
    # Larger batches needed to saturate GPU (peak ~B16k).
    batches = (16, 256, 4096, 16384) if not quick else (1, 4)
    for b in batches:
        gate = mx.random.normal((b, width), dtype=mx.float16)
        up = mx.random.normal((b, width), dtype=mx.float16)
        packed = mx.concatenate([gate, up], axis=-1)
        mx.eval(gate, up, packed)

        def swiglu_two(gate=gate, up=up):
            return nn.silu(gate) * up

        def swiglu_packed(packed=packed, width=width):
            g = packed[..., :width]
            u = packed[..., width:]
            return nn.silu(g) * u

        for op, fn, note in (
            ("swiglu_two_inputs", swiglu_two, "独立 gate/up"),
            ("swiglu_packed", swiglu_packed, "gate|up 连续打包"),
        ):
            n_out = b * width
            nbytes = (3 if op.endswith("two_inputs") else 2) * b * width * 2 + n_out * 2
            row = _bench(
                fn,
                count=n_out,
                unit="Gelem/s",
                nbytes=nbytes,
                warmup=warmup,
                repeats=repeats,
                suite="fused",
                op=op,
                dtype="fp16",
                mode=f"B{b}",
                note=note,
            )
            rows.append(row)
            print_row(row)
        release(gate, up, packed)

    # ---- RMSNorm / Add+RMSNorm width 2048 ----
    hidden = 2048
    for b in ((256, 4096, 65536) if not quick else (1, 8)):
        x = mx.random.normal((b, hidden), dtype=mx.float16)
        residual = mx.random.normal((b, hidden), dtype=mx.float16)
        weight = mx.ones((hidden,), dtype=mx.float16)
        norm = nn.RMSNorm(hidden)
        # Load weight into module
        norm.weight = weight
        mx.eval(x, residual, weight)

        def rms(x=x, norm=norm):
            return norm(x)

        def add_rms(x=x, residual=residual, norm=norm):
            return norm(x + residual)

        for op, fn, n_act_read in (
            ("rmsnorm", rms, 1),  # x
            ("add_rmsnorm", add_rms, 2),  # x + residual
        ):
            n_out = b * hidden
            # weight is length-H once, not broadcast as B×H in the byte count.
            nbytes = (n_act_read * b * hidden + hidden + n_out) * 2
            row = _bench(
                fn,
                count=n_out,
                unit="Gelem/s",
                nbytes=nbytes,
                warmup=warmup,
                repeats=repeats,
                suite="fused",
                op=op,
                dtype="fp16",
                mode=f"B{b}",
                note="FP16 I/O, RMSNorm 内部 FP32 统计；GB/s 不含内部 FP32 临时量",
                row_latency_us=(None),
            )
            # per-row latency
            row["row_latency_us"] = row["seconds"] * 1e6 / max(b, 1)
            rows.append(row)
            print_row(row)
        release(x, residual)

    # ---- Softmax 1K/4K/32K ----
    widths = (1024, 4096) if quick else (1024, 4096, 32768)
    rows_n = 32 if quick else 64
    for width in widths:
        scores = mx.random.normal((rows_n, width), dtype=mx.float16)
        # Pregenerated additive mask (half-row style, same for every row)
        pos = mx.arange(width)[None, :]
        pre_mask = mx.where(
            pos > (width // 2),
            mx.array(-1e4, dtype=mx.float16),
            mx.array(0, dtype=mx.float16),
        )
        # Full causal mask broadcast to batch rows: mask[r,j] = -inf if j > r % width
        # Use lower-triangular positions relative to row index mod width.
        row_ids = (mx.arange(rows_n) % width)[:, None]
        col_ids = mx.arange(width)[None, :]
        causal_mask = mx.where(
            col_ids > row_ids,
            mx.array(-1e4, dtype=mx.float16),
            mx.array(0, dtype=mx.float16),
        )
        mx.eval(scores, pre_mask, causal_mask)

        def softmax_plain(scores=scores):
            return mx.softmax(scores.astype(mx.float32), axis=-1).astype(mx.float16)

        def softmax_pre_mask(scores=scores, pre_mask=pre_mask):
            return mx.softmax((scores + pre_mask).astype(mx.float32), axis=-1).astype(
                mx.float16
            )

        def softmax_causal(scores=scores, causal_mask=causal_mask):
            return mx.softmax(
                (scores + causal_mask).astype(mx.float32), axis=-1
            ).astype(mx.float16)

        # Online-style: two-pass max then sum/exp (forces separate reductions)
        def softmax_online(scores=scores):
            x = scores.astype(mx.float32)
            m = mx.max(x, axis=-1, keepdims=True)
            e = mx.exp(x - m)
            s = mx.sum(e, axis=-1, keepdims=True)
            return (e / s).astype(mx.float16)

        for op, fn, note in (
            ("softmax", softmax_plain, "无掩码"),
            ("softmax_masked", softmax_pre_mask, "预生成半行掩码"),
            ("softmax_causal", softmax_causal, "因果掩码（按行下标）"),
            ("softmax_online", softmax_online, "分步 max/sum/exp"),
        ):
            n_score = rows_n * width
            row = _bench(
                fn,
                count=n_score,
                unit="Gelem/s",
                nbytes=n_score * 2 * 2,
                warmup=warmup,
                repeats=repeats,
                suite="fused",
                op=op,
                dtype="fp16",
                mode=f"W{width}",
                note=note,
                scan_gelem_s=None,
            )
            row["row_latency_us"] = row["seconds"] * 1e6 / rows_n
            row["scan_gelem_s"] = row["primary"]  # full scan of score elems
            rows.append(row)
            print_row(row)
        release(scores)

    # ---- RoPE head_dim=128: nn.RoPE (查表+旋转) vs 预计算 cos/sin 旋转 ----
    head_dim = 128
    n_heads = 16
    seqs = (128, 1024) if quick else (128, 1024, 4096)
    rope = nn.RoPE(head_dim)
    half = head_dim // 2
    for seq in seqs:
        # Traditional layout: (B=1, heads, seq, dim)
        q = mx.random.normal((1, n_heads, seq, head_dim), dtype=mx.float16)
        # Precomputed cos/sin tables for positions [0, seq)
        positions = mx.arange(seq).astype(mx.float32)
        # Standard RoPE freqs: theta_i = 10000^{-2i/d}
        inv_freq = 1.0 / (
            10000.0 ** (mx.arange(0, half).astype(mx.float32) / half)
        )
        freqs = positions[:, None] * inv_freq[None, :]  # (seq, half)
        cos = mx.cos(freqs).astype(mx.float16)[None, None, :, :]  # (1,1,seq,half)
        sin = mx.sin(freqs).astype(mx.float16)[None, None, :, :]
        mx.eval(q, cos, sin)

        def rope_nn(q=q, rope=rope):
            return rope(q)

        def rope_precomputed(q=q, cos=cos, sin=sin, half=half):
            x1 = q[..., :half]
            x2 = q[..., half:]
            # Broadcast cos/sin over heads
            y1 = x1 * cos - x2 * sin
            y2 = x1 * sin + x2 * cos
            return mx.concatenate([y1, y2], axis=-1)

        n_pairs = seq * n_heads * half
        nbytes = 1 * n_heads * seq * head_dim * 2 * 2
        for op, fn, note in (
            ("rope", rope_nn, "nn.RoPE 查表+旋转"),
            ("rope_precomputed", rope_precomputed, "预计算 cos/sin 表后旋转"),
        ):
            row = _bench(
                fn,
                count=n_pairs,
                unit="Gpair/s",
                nbytes=nbytes + (seq * half * 2 * 2 if op == "rope_precomputed" else 0),
                warmup=warmup,
                repeats=repeats,
                suite="fused",
                op=op,
                dtype="fp16",
                mode=f"S{seq}",
                note=note,
            )
            rows.append(row)
            print_row(row)
        release(q, cos, sin)

    return rows
