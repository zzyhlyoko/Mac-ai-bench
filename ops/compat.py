"""Map Kirin ops rows → legacy compute_bench stream/register JSON fields."""

from __future__ import annotations

from typing import Any


# Ops that the old compute_bench stream/register sections reported.
_STREAM_OPS = {
    "reduce_sum",
    "reduce_max",
    "exp",
    "cast_fp16_fp32",
    "div",
    "reciprocal",
}
_REGISTER_OPS = {
    "exp",
    "div",
    "reciprocal",
    "cast_fp16_fp32",
    "reduce_sum_alu",
    "reduce_max_alu",
    "add",
    "mul",
    "fma",
}


def _dtype_legacy(name: str) -> str:
    return {"fp16": "float16", "fp32": "float32", "bf16": "bfloat16"}.get(name, name)


def compat_stream_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build old-style `stream` list from vector_stream summary (fp16 DRAM preferred)."""
    best: dict[str, dict] = {}
    for row in rows:
        if row.get("suite") != "vector_stream":
            continue
        if row.get("dtype") != "fp16":
            continue
        op = row["op"]
        if op not in _STREAM_OPS and not op.startswith("reduce_"):
            continue
        # Prefer large working set; fall back to rows / cache.
        mode = row.get("mode", "")
        rank = {"stream_dram": 3, "stream_rows": 2, "stream_cache": 1}.get(mode, 0)
        cur = best.get(op)
        if cur is None or rank > cur["_rank"] or (
            rank == cur["_rank"] and row["primary"] > cur["gops"]
        ):
            nbytes = row.get("nbytes")
            elems = row.get("elements") or row.get("rows", 1) * row.get("row_width", 1)
            gops = row["primary"]
            # Old stream always labeled Gop/s even for reductions.
            if row["primary_unit"] == "Gelem/s":
                gops = row["primary"]
            best[op] = {
                "op": op if op != "reduce_sum_alu" else "reduce_sum",
                "shape": "full" if mode != "stream_rows" else f"rows_{row.get('row_width', '?')}",
                "dtype": "float16",
                "elements": int(elems) if elems else None,
                "seconds": row["seconds"],
                "gops": gops,
                "gbps": row.get("gbps"),
                "bytes_per_op": (nbytes / elems) if nbytes and elems else None,
                "_rank": rank,
            }
    out = []
    for op in sorted(best):
        row = best[op]
        row.pop("_rank", None)
        out.append(row)
    return out


def compat_register_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build old-style `register` list from vector_register summary (fp16)."""
    best: dict[str, dict] = {}
    for row in rows:
        if row.get("suite") != "vector_register":
            continue
        if row.get("dtype") != "fp16":
            continue
        op = row["op"]
        if op not in _REGISTER_OPS and not op.startswith("reduce_"):
            continue
        # Map ALU reduce names to legacy-ish labels while keeping note.
        legacy_op = {
            "reduce_sum_alu": "reduce_sum",
            "reduce_max_alu": "reduce_max",
            "cast_fp16_fp32": "cast_fp16_fp32",
            "fma": "fma",
        }.get(op, op)
        gops = row["primary"]
        # FMA primary is GFLOP/s (×2); legacy gops field stores that number.
        cur = best.get(legacy_op)
        if cur is None or gops > cur["gops"]:
            best[legacy_op] = {
                "op": legacy_op,
                "dtype": "float16",
                "ops_per_iter_per_thread": None,
                "trip_short": None,
                "trip_long": None,
                "note": row.get("note") or f"from ops suite ({op})",
                "gops": gops,
                "threads": row.get("threads"),
                "attempts": [
                    {
                        "threads": row.get("threads"),
                        "seconds": row.get("seconds"),
                        "finite": True,
                        "valid": True,
                        "gops": gops,
                    }
                ],
                "source_op": op,
                "primary_unit": row.get("primary_unit"),
            }
    return [best[k] for k in sorted(best)]


UNSUPPORTED = [
    {
        "op": "w4a4_gemm",
        "dtype": "int4×int4",
        "status": "unsupported",
        "reason": "MLX 无原生 W4A4 TensorOps/量化 matmul 路径；W4A16 见 compute_bench int4",
    }
]


def sync_into_compute_bench(
    compute_bench_path,
    *,
    ops_payload: dict[str, Any],
    stream_compat: list[dict[str, Any]],
    register_compat: list[dict[str, Any]],
) -> bool:
    """Merge ops summary + compat stream/register + W4A4 marker into compute_bench.json."""
    import json
    from pathlib import Path

    path = Path(compute_bench_path)
    if not path.is_file():
        return False
    data = json.loads(path.read_text())
    data["ops"] = {
        "time_local": ops_payload.get("time_local"),
        "quick": ops_payload.get("quick"),
        "suites": ops_payload.get("suites"),
        "n_rows": ops_payload.get("n_rows"),
        "summary": ops_payload.get("summary"),
        "result_path": ops_payload.get("result_path"),
        "unsupported": ops_payload.get("unsupported", UNSUPPORTED),
    }
    # Prefer richer Kirin-derived compat when present; keep legacy keys alive.
    if stream_compat:
        data["stream_from_ops"] = stream_compat
        if not data.get("stream"):
            data["stream"] = stream_compat
    if register_compat:
        data["register_from_ops"] = register_compat
        if not data.get("register"):
            data["register"] = register_compat
    data["w4a4"] = UNSUPPORTED[0]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return True
