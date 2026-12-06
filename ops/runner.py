"""Orchestrate Kirin-aligned ops suites and write JSON."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterable

import mlx.core as mx

from .common import best_by_op, boost_gpu, print_row
from .compat import (
    UNSUPPORTED,
    compat_register_rows,
    compat_stream_rows,
    sync_into_compute_bench,
)
from .fused import run_fused
from .layout_gen import run_layout_gen
from .mixed_load import run_mixed_load
from .vector_register import run_vector_register
from .vector_stream import run_vector_stream

SUITE_FUNCS = {
    "vector": ("vector_register", "vector_stream"),
    "vector_register": ("vector_register",),
    "vector_stream": ("vector_stream",),
    "fused": ("fused",),
    "layout": ("layout_gen",),
    "mixed": ("mixed_load",),
    "legacy": ("legacy",),
    # legacy is opt-in (heavy 512Mi-elem stream); not part of `all`
    "all": ("vector_register", "vector_stream", "fused", "layout_gen", "mixed_load"),
}


def _run_legacy(
    *, quick: bool, warmup: int, repeats: int
) -> tuple[list[dict], list[dict], list[dict]]:
    """Run the original compute_bench stream/register benches (compat path)."""
    import compute_bench as cb

    print("旧版向量流式/寄存器（legacy）", flush=True)
    stream_n = 8 * 1024 * 1024 if quick else 1 << 29
    threads = [256 * 512] if quick else [256 * 1024, 256 * 4096]
    stream = cb.streaming_vector(stream_n, warmup, repeats)
    register = cb.register_vector(threads, repeats)
    rows: list[dict] = []
    for r in stream:
        rows.append(
            {
                "suite": "legacy",
                "op": r["op"],
                "dtype": "fp16",
                "mode": f"legacy_stream_{r['shape']}",
                "primary_unit": "Gop/s",
                "primary": r["gops"],
                "primary_min": r["gops"],
                "primary_max": r["gops"],
                "seconds": r["seconds"],
                "gbps": r.get("gbps"),
                "elements": r.get("elements"),
                "note": "compute_bench.streaming_vector",
            }
        )
        print_row(rows[-1])
    for r in register:
        gops = r.get("gops")
        if gops is None:
            continue
        rows.append(
            {
                "suite": "legacy",
                "op": r["op"],
                "dtype": "fp16",
                "mode": "legacy_register",
                "primary_unit": "Gop/s",
                "primary": gops,
                "primary_min": gops,
                "primary_max": gops,
                "seconds": None,
                "threads": r.get("threads"),
                "note": r.get("note") or "compute_bench.register_vector",
            }
        )
        print_row(rows[-1])
    return rows, stream, register


def run_ops_suite(
    *,
    suites: Iterable[str],
    quick: bool,
    output: Path,
    machine: dict | None = None,
    sync_compute_bench: bool = True,
    compute_bench_path: Path | None = None,
) -> dict:
    if not mx.metal.is_available():
        raise RuntimeError("Metal is not available")

    selected = set()
    for name in suites:
        mapped = SUITE_FUNCS.get(name, (name,))
        if isinstance(mapped, str):
            selected.add(mapped)
        else:
            selected.update(mapped)

    warmup = 1 if quick else 3
    repeats = 3 if quick else 7

    print("=" * 72, flush=True)
    print("Kirin-aligned ops suite", flush=True)
    print(f"suites={sorted(selected)}  quick={quick}", flush=True)
    print("=" * 72, flush=True)
    for item in UNSUPPORTED:
        print(
            f"  unsupported  {item['op']}  ({item['reason']})",
            flush=True,
        )
    boost_gpu(rounds=4 if quick else 12)

    all_rows: list[dict] = []
    legacy_stream: list[dict] = []
    legacy_register: list[dict] = []

    if "vector_register" in selected:
        all_rows.extend(run_vector_register(quick=quick, repeats=repeats))
    if "vector_stream" in selected:
        all_rows.extend(
            run_vector_stream(quick=quick, warmup=warmup, repeats=repeats)
        )
    if "fused" in selected:
        all_rows.extend(run_fused(quick=quick, warmup=warmup, repeats=repeats))
    if "layout_gen" in selected:
        all_rows.extend(
            run_layout_gen(quick=quick, warmup=warmup, repeats=repeats)
        )
    if "mixed_load" in selected:
        all_rows.extend(run_mixed_load(quick=quick, warmup=warmup, repeats=repeats))
    if "legacy" in selected:
        legacy_rows, legacy_stream, legacy_register = _run_legacy(
            quick=quick, warmup=warmup, repeats=repeats
        )
        all_rows.extend(legacy_rows)

    summary = best_by_op(all_rows)
    stream_compat = compat_stream_rows(summary)
    register_compat = compat_register_rows(summary)
    # Prefer measured legacy arrays when the legacy suite ran.
    if legacy_stream:
        stream_compat = legacy_stream
    if legacy_register:
        register_compat = legacy_register

    payload = {
        "time_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "machine": machine,
        "quick": quick,
        "suites": sorted(selected),
        "n_rows": len(all_rows),
        "rows": all_rows,
        "summary": summary,
        "stream": stream_compat,
        "register": register_compat,
        "unsupported": UNSUPPORTED,
        "status": "全部完成",
        "result_path": str(output),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    if sync_compute_bench:
        cb_path = compute_bench_path or (output.parent / "compute_bench.json")
        if sync_into_compute_bench(
            cb_path,
            ops_payload=payload,
            stream_compat=stream_compat,
            register_compat=register_compat,
        ):
            print(f"已同步摘要到 {cb_path}", flush=True)

    print()
    print("=" * 72, flush=True)
    print("摘要（每用例×dtype×mode 取最优；吞吐↑ / 时延↓）", flush=True)
    print("=" * 72, flush=True)

    current_suite = None
    for row in summary:
        if row["suite"] != current_suite:
            current_suite = row["suite"]
            print(f"\n-- {current_suite}", flush=True)
        print_row(row)
    print(f"\n结果已写入 {output}", flush=True)
    return payload
