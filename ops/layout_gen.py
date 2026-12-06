"""Layout transforms and generation-side ops."""

from __future__ import annotations

import mlx.core as mx

from .common import (
    GB,
    boost_gpu,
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


def run_layout_gen(*, quick: bool, warmup: int, repeats: int) -> list[dict]:
    print("布局与生成端", flush=True)
    boost_gpu(rounds=8 if quick else 16)
    rows: list[dict] = []

    # ---- FP16 full-row gather: RoPE table 128, Embedding 2048 ----
    for row_width, table_rows, label in (
        (128, 4096 if quick else 65536, "rope_table"),
        (2048, 4096 if quick else 130560, "embedding"),
    ):
        table = mx.random.normal((table_rows, row_width), dtype=mx.float16)
        n_lookup = 2048 if quick else 8192
        for pattern in ("contiguous", "random", "repeat"):
            if pattern == "contiguous":
                idx = mx.arange(n_lookup, dtype=mx.uint32) % table_rows
            elif pattern == "random":
                idx = mx.random.randint(0, table_rows, shape=(n_lookup,), dtype=mx.uint32)
            else:
                # Heavy repeats: 32 unique IDs
                uniq = max(1, min(32, table_rows))
                idx = mx.random.randint(0, uniq, shape=(n_lookup,), dtype=mx.uint32)
            mx.eval(table, idx)

            def gather_rows(table=table, idx=idx):
                return table[idx]

            n_out_elem = n_lookup * row_width
            # Traffic: index + output write + table read estimate.
            # contiguous/random: ≈1 table load per out elem; repeat: unique rows only.
            if pattern == "repeat":
                table_bytes = 32 * row_width * 2
                traffic_note = "表读按 32 唯一行计"
            else:
                table_bytes = n_out_elem * 2
                traffic_note = "表读按每输出元素 1 次计（上界）"
            nbytes = n_lookup * 4 + n_out_elem * 2 + table_bytes
            row = _bench(
                gather_rows,
                count=n_lookup,
                unit="Grow/s",
                nbytes=nbytes,
                warmup=warmup,
                repeats=repeats,
                suite="layout_gen",
                op=f"row_gather_{label}_{pattern}",
                dtype="fp16",
                mode=f"W{row_width}",
                note=f"out Gelem/s≈primary*{row_width}; {traffic_note}",
                out_gelem_s=None,
            )
            row["out_gelem_s"] = n_out_elem / row["seconds"] / 1e9
            rows.append(row)
            print_row(row)
        release(table)

    # ---- KV cache scatter: head_dim=128, n_kv=2 ----
    head_dim = 128
    n_kv = 2
    cache_lens = (1024, 4096) if quick else (1024, 4096, 32768)
    for cache_len in cache_lens:
        # cache: (1, n_kv, cache_len, head_dim) for K and V
        k_cache = mx.zeros((1, n_kv, cache_len, head_dim), dtype=mx.float16)
        v_cache = mx.zeros((1, n_kv, cache_len, head_dim), dtype=mx.float16)
        # single token update at position pos
        pos = cache_len // 2
        k_new = mx.random.normal((1, n_kv, 1, head_dim), dtype=mx.float16)
        v_new = mx.random.normal((1, n_kv, 1, head_dim), dtype=mx.float16)
        mx.eval(k_cache, v_cache, k_new, v_new)

        def scatter_one(k_cache=k_cache, v_cache=v_cache, k_new=k_new, v_new=v_new, pos=pos):
            # slice update via concatenation substitute (MLX has no scatter_update on all versions)
            # Use at-put style: reconstruct with slice assign if supported
            k2 = mx.concatenate(
                [k_cache[:, :, :pos, :], k_new, k_cache[:, :, pos + 1 :, :]], axis=2
            )
            v2 = mx.concatenate(
                [v_cache[:, :, :pos, :], v_new, v_cache[:, :, pos + 1 :, :]], axis=2
            )
            return k2, v2

        batch = 8 if quick else 32
        k_batch = mx.random.normal((1, n_kv, batch, head_dim), dtype=mx.float16)
        v_batch = mx.random.normal((1, n_kv, batch, head_dim), dtype=mx.float16)
        mx.eval(k_batch, v_batch)
        start = max(0, cache_len - batch)

        def scatter_batch(
            k_cache=k_cache,
            v_cache=v_cache,
            k_batch=k_batch,
            v_batch=v_batch,
            start=start,
            batch=batch,
        ):
            k2 = mx.concatenate(
                [k_cache[:, :, :start, :], k_batch, k_cache[:, :, start + batch :, :]],
                axis=2,
            )
            v2 = mx.concatenate(
                [v_cache[:, :, :start, :], v_batch, v_cache[:, :, start + batch :, :]],
                axis=2,
            )
            return k2, v2

        for op, fn, n_upd, note in (
            ("kv_scatter_token", scatter_one, n_kv * head_dim * 2, "单 token K+V"),
            (
                "kv_scatter_batch",
                scatter_batch,
                n_kv * head_dim * 2 * batch,
                f"批量 {batch} token",
            ),
        ):
            nbytes = cache_len * n_kv * head_dim * 2 * 2 * 2  # rough rewrite traffic
            row = _bench(
                fn,
                count=n_upd,
                unit="Gupd/s",
                nbytes=nbytes,
                warmup=warmup,
                repeats=repeats,
                suite="layout_gen",
                op=op,
                dtype="fp16",
                mode=f"C{cache_len}",
                note=note,
            )
            row["token_latency_us"] = row["seconds"] * 1e6
            rows.append(row)
            print_row(row)
        release(k_cache, v_cache)

    # ---- Transpose / Pack / Concat ----
    b, s, h = 1, (512 if quick else 2048), 2048
    # QKV pack: three (b,s,h) -> (b,s,3h)
    q = mx.random.normal((b, s, h), dtype=mx.float16)
    k = mx.random.normal((b, s, h), dtype=mx.float16)
    v = mx.random.normal((b, s, h), dtype=mx.float16)
    mx.eval(q, k, v)

    def concat_qkv(q=q, k=k, v=v):
        return mx.concatenate([q, k, v], axis=-1)

    def transpose_bhsd(q=q):
        # Force materialization: bare transpose is a view and would inflate GB/s.
        x = q.reshape(b, s, 16, 128)
        return mx.contiguous(mx.transpose(x, (0, 2, 1, 3)))

    gate = mx.random.normal((b, s, 6144), dtype=mx.float16)
    up = mx.random.normal((b, s, 6144), dtype=mx.float16)
    mx.eval(gate, up)

    def pack_gate_up(gate=gate, up=up):
        return mx.concatenate([gate, up], axis=-1)

    # nbytes = actual tensor bytes moved; primary = output elements / s
    layout_jobs = (
        ("concat_qkv", concat_qkv, b * s * h * 2 * 3 + b * s * (3 * h) * 2, b * s * (3 * h), "3×读 + 1×写"),
        ("transpose_heads", transpose_bhsd, b * s * h * 2 * 2, b * s * h, "contiguous 物化；读写相加"),
        ("pack_gate_up", pack_gate_up, b * s * 6144 * 2 * 2 + b * s * 12288 * 2, b * s * 12288, "2读+1写"),
    )
    for op, fn, nbytes, n_out, note in layout_jobs:
        row = _bench(
            fn,
            count=n_out,
            unit="Gelem/s",
            nbytes=nbytes,
            warmup=warmup,
            repeats=repeats,
            suite="layout_gen",
            op=op,
            dtype="fp16",
            mode="layout",
            note=note,
        )
        rows.append(row)
        print_row(row)
    release(q, k, v, gate, up)

    # ---- ArgMax / Top-p over 130560 logits ----
    vocab = 130560
    n_rows = 4 if quick else 16
    logits = mx.random.normal((n_rows, vocab), dtype=mx.float16)
    mx.eval(logits)

    def argmax_fn(logits=logits):
        return mx.argmax(logits, axis=-1)

    def top_p_fn(logits=logits, p=0.9):
        # Sort descending, cumsum softmax, cut — generation-style
        x = logits.astype(mx.float32)
        probs = mx.softmax(x, axis=-1)
        order = mx.argsort(probs, axis=-1)
        # gather sorted probs (ascending argsort → flip)
        # MLX argsort ascending; reverse for top-p
        sorted_probs = mx.take_along_axis(probs, order, axis=-1)
        # reverse last axis
        sorted_probs = sorted_probs[..., ::-1]
        cdf = mx.cumsum(sorted_probs, axis=-1)
        mask = cdf <= p
        # keep at least 1
        mask = mask | (mx.arange(vocab)[None, :] == 0)
        return mx.sum(mask.astype(mx.int32), axis=-1)

    def sample_fn(logits=logits):
        idx = mx.argmax(logits, axis=-1)
        return idx

    for op, fn, unit, note in (
        ("argmax", argmax_fn, "Glogit/s", "max+index"),
        ("top_p", top_p_fn, "Glogit/s", "softmax+sort+cumsum"),
        ("sample_greedy", sample_fn, "Gtok/s", "greedy token/s"),
    ):
        count = n_rows * vocab if op != "sample_greedy" else n_rows
        row = _bench(
            fn,
            count=count if op != "sample_greedy" else n_rows,
            unit=unit if op != "sample_greedy" else "token/s",
            nbytes=n_rows * vocab * 2,
            warmup=warmup,
            repeats=repeats,
            suite="layout_gen",
            op=op,
            dtype="fp16",
            mode=f"V{vocab}",
            note=note,
        )
        if op == "sample_greedy":
            # report as tokens/s not Gtok
            row["primary"] = n_rows / row["seconds"]
            row["primary_unit"] = "token/s"
            row["primary_min"] = row["primary"]
            row["primary_max"] = row["primary"]
        row["row_latency_us"] = row["seconds"] * 1e6 / n_rows
        rows.append(row)
        print_row(row)
    release(logits)

    return rows
