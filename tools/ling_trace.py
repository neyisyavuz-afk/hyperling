"""tools/ling_trace.py - reads the routing trace maya-ling writes with LING_TRACE=<file> (part H).

The engine writes, per position, one fixed-size record: its absolute position, the verify window it belonged to,
its phase (prefill / decode / draft), whether the position was accepted, and for every MoE layer the 8 routed
expert ids with a resident bit each.  The header carries the layer count, the VRAM slots per layer, the expert
blob sizes and the record size, so a reader needs nothing but the file:

    LING_TRACE=/tmp/ling.trace LING_TRACE_MAX_MB=512 maya-ling --serve --gguf MODEL [--mtp ...]
    python3 tools/ling_trace.py /tmp/ling.trace                 # what the file holds
    python3 tools/ling_trace.py /tmp/ling.trace --layers        # VRAM hit rate per layer
    python3 tools/ling_trace.py /tmp/ling.trace --predict       # can layer L's routing predict L+1? (the Q gate)
    python3 tools/ling_trace.py /tmp/ling.trace --dump 20       # the first 20 rows
    python3 tools/ling_trace.py /tmp/ling.trace --json          # the summary as JSON

numpy is used when it is importable (a 50k-row trace then reads in milliseconds); without it the same numbers
come out of the stdlib, record by record.  Both paths read the identical bytes, and --check compares them.

Layout (little endian), as written by ling::prof::Trace in src/ling/ling_prof.hpp:

    0   char[8]  "LNGTRC01"
    8   u32      version (1)
    12  u32      header_bytes
    16  u32      n_layers      (trunk MoE layers, plus the MTP block when it is loaded)
    20  u32      n_dense_lead  (dense FFN layers in front: they do not route, so they are not in a record)
    24  u32      n_expert
    28  u32      n_used        (experts routed per position)
    32  u32      record_bytes  (8 + n_layers * (2 * n_used + 2))
    36  u32      flags         (bit 0: prefill positions are in the file)
    40  u64      reserved
    48  i32      slots[n_layers]       (VRAM slots per layer at start, -1 = none)
    ..  u32      blob_bytes[n_layers]
    ..  records: u32 pos, u16 win, u8 phase, u8 accepted,
                 then per layer n_used u16 ids, then one u16 mask (bit i set = that expert was VRAM resident)

Phase values: 0 prefill, 1 decode, 2 draft.  Accepted: 0 no, 1 yes, 2 not applicable (prefill).
An expert id of 0xffff means "not recorded" (a layer that was fully resident, or a row the engine did not route).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from typing import Iterator, NamedTuple

MAGIC = b"LNGTRC01"
FIXED = 48
PHASE_NAMES = {0: "prefill", 1: "decode", 2: "draft"}
ACCEPT_NAMES = {0: "no", 1: "yes", 2: "n/a"}
NO_EXPERT = 0xFFFF


class Head(NamedTuple):
    version: int
    header_bytes: int
    n_layers: int
    n_dense_lead: int
    n_expert: int
    n_used: int
    record_bytes: int
    flags: int
    slots: list[int]
    blob_bytes: list[int]

    @property
    def has_prefill(self) -> bool:
        return bool(self.flags & 1)


class Row(NamedTuple):
    pos: int
    win: int
    phase: int
    accepted: int
    ids: list[int]          # n_layers * n_used
    mask: list[int]         # n_layers

    def layer_ids(self, layer: int, n_used: int) -> list[int]:
        return self.ids[layer * n_used:(layer + 1) * n_used]


def read_head(path: str) -> Head:
    with open(path, "rb") as f:
        fix = f.read(FIXED)
        if len(fix) < FIXED or fix[:8] != MAGIC:
            raise SystemExit(f"{path}: not a ling trace (magic)")
        version, header_bytes, n_layers, n_dense_lead, n_expert, n_used, record_bytes, flags = struct.unpack_from(
            "<8I", fix, 8)
        if version != 1:
            raise SystemExit(f"{path}: trace version {version} (this reader knows 1)")
        if header_bytes != FIXED + 8 * n_layers:
            raise SystemExit(f"{path}: header of {header_bytes} B does not fit {n_layers} layers")
        if record_bytes != 8 + n_layers * (2 * n_used + 2):
            raise SystemExit(f"{path}: record of {record_bytes} B does not fit {n_layers} x {n_used} experts")
        rest = f.read(header_bytes - FIXED)
        if len(rest) < header_bytes - FIXED:
            raise SystemExit(f"{path}: truncated header")
        slots = list(struct.unpack_from(f"<{n_layers}i", rest, 0))
        blobs = list(struct.unpack_from(f"<{n_layers}I", rest, 4 * n_layers))
    return Head(version, header_bytes, n_layers, n_dense_lead, n_expert, n_used, record_bytes, flags, slots, blobs)


def rows_stdlib(path: str, head: Head) -> Iterator[Row]:
    unpack = struct.Struct("<IHBB").unpack_from
    size = head.record_bytes
    with open(path, "rb") as f:
        f.seek(head.header_bytes)
        while True:
            buf = f.read(size)
            if len(buf) < size:
                return
            pos, win, phase, acc = unpack(buf, 0)
            body = struct.unpack_from(f"<{head.n_layers * (head.n_used + 1)}H", buf, 8)
            ids, mask = [], []
            stride = head.n_used + 1
            for layer in range(head.n_layers):
                base = layer * stride
                ids.extend(body[base:base + head.n_used])
                mask.append(body[base + head.n_used])
            yield Row(pos, win, phase, acc, ids, mask)


def rows_numpy(path: str, head: Head):
    """The same records as one structured array (fields pos, win, phase, acc, body[n_layers, n_used + 1])."""
    import numpy as np

    with open(path, "rb") as f:
        data = f.read()
    count = (len(data) - head.header_bytes) // head.record_bytes
    flat = head.n_layers * (head.n_used + 1)
    dtype = np.dtype({
        "names": ["pos", "win", "phase", "acc", "body"],
        "formats": ["<u4", "<u2", "u1", "u1", ("<u2", (flat,))],
        "offsets": [0, 4, 6, 7, 8],
        "itemsize": head.record_bytes,
    })
    arr = np.frombuffer(data, dtype=dtype, count=count, offset=head.header_bytes)
    body = arr["body"].reshape(count, head.n_layers, head.n_used + 1)
    return arr, body[:, :, :head.n_used], body[:, :, head.n_used]


def have_numpy() -> bool:
    try:
        import numpy  # noqa: F401
    except Exception:
        return False
    return True


def summary(path: str, use_numpy: bool) -> dict:
    head = read_head(path)
    out: dict = {
        "path": path,
        "version": head.version,
        "layers": head.n_layers,
        "dense_lead": head.n_dense_lead,
        "experts": head.n_expert,
        "n_used": head.n_used,
        "record_bytes": head.record_bytes,
        "slots": head.slots,
        "blob_bytes": head.blob_bytes,
        "has_prefill": head.has_prefill,
    }
    hits = [0] * head.n_layers
    picks = [0] * head.n_layers
    phases = {0: 0, 1: 0, 2: 0}
    accepted = {0: 0, 1: 0, 2: 0}
    windows: set[int] = set()
    pos_lo, pos_hi = None, None
    n = 0

    if use_numpy:
        import numpy as np

        arr, ids, mask = rows_numpy(path, head)
        n = int(arr.shape[0])
        for row in arr:
            phases[int(row["phase"])] = phases.get(int(row["phase"]), 0) + 1
            accepted[int(row["acc"])] = accepted.get(int(row["acc"]), 0) + 1
            windows.add(int(row["win"]))
        if n:
            pos_lo, pos_hi = int(arr["pos"].min()), int(arr["pos"].max())
        real = ids != NO_EXPERT                       # (rows, layers, n_used), 0xffff never counted
        picks = [int(v) for v in real.sum(axis=(0, 2))]
        shifts = np.arange(head.n_used, dtype=np.int64)
        bits = (mask.astype(np.int64)[:, :, None] >> shifts) & 1     # resident bit per pick
        hits = [int(v) for v in (bits * real).sum(axis=(0, 2))]
    else:
        for row in rows_stdlib(path, head):
            n += 1
            phases[row.phase] = phases.get(row.phase, 0) + 1
            accepted[row.accepted] = accepted.get(row.accepted, 0) + 1
            windows.add(row.win)
            pos_lo = row.pos if pos_lo is None else min(pos_lo, row.pos)
            pos_hi = row.pos if pos_hi is None else max(pos_hi, row.pos)
            for layer in range(head.n_layers):
                m = row.mask[layer]
                for j, e in enumerate(row.layer_ids(layer, head.n_used)):
                    if e != NO_EXPERT:
                        picks[layer] += 1
                        if (m >> j) & 1:
                            hits[layer] += 1

    out["rows"] = n
    out["windows"] = len(windows)
    out["pos_range"] = [pos_lo, pos_hi]
    out["phases"] = {PHASE_NAMES.get(k, str(k)): v for k, v in phases.items() if v}
    out["accepted"] = {ACCEPT_NAMES.get(k, str(k)): v for k, v in accepted.items() if v}
    out["layer_picks"] = picks
    out["layer_hits"] = hits
    out["layer_hit_rate"] = [round(h / p, 4) if p else None for h, p in zip(hits, picks)]
    total_picks = sum(picks)
    total_hits = sum(hits)
    out["hit_rate"] = round(total_hits / total_picks, 4) if total_picks else None
    out["bytes"] = head.header_bytes + n * head.record_bytes
    return out


def _compact(values: list) -> str:
    """A short form of a per-layer list: '100 x36' when every layer is the same, else a range with the outliers."""
    if not values:
        return "-"
    if len(set(values)) == 1:
        return f"{values[0]} x{len(values)}"
    lo, hi = min(values), max(values)
    return f"{lo}..{hi} ({len(values)} layers)"


def print_summary(s: dict) -> None:
    print(f"{s['path']}: {s['rows']} positions, {s['windows']} windows, "
          f"{s['layers']} MoE layers x {s['n_used']} experts ({s['experts']} per layer)")
    print(f"  {s['record_bytes']} B/record, VRAM slots {_compact(s['slots'])}, "
          f"blob {_compact(s['blob_bytes'])} B per layer")
    lo, hi = s["pos_range"]
    print(f"  positions {lo}..{hi}, file {s['bytes'] / 1048576.0:.1f} MiB")
    if s["phases"]:
        print("  phases: " + ", ".join(f"{k} {v}" for k, v in s["phases"].items()))
    if s["accepted"]:
        dec = s["phases"].get("decode", 0)
        dra = s["phases"].get("draft", 0)
        yes = s["accepted"].get("yes", 0)
        no = s["accepted"].get("no", 0)
        rate = yes / (yes + no) if (yes + no) else 0.0
        print(f"  accepted: {yes} yes, {no} no ({100.0 * rate:.1f}% of the decoded and drafted positions), "
              f"n/a {s['accepted'].get('n/a', 0)}")
        if dra and dec:
            print(f"  draft share: {100.0 * dra / (dra + dec):.1f}% of the decode positions came from drafts")
    if s["hit_rate"] is not None:
        print(f"  VRAM hits: {100.0 * s['hit_rate']:.1f}% of {sum(s['layer_picks'])} picks")


def print_layers(s: dict) -> None:
    print("layer  picks   hits   hit%")
    for layer, (h, p) in enumerate(zip(s["layer_hits"], s["layer_picks"])):
        pct = f"{100.0 * h / p:5.1f}" if p else "    -"
        print(f"{layer:5d} {p:6d} {h:6d}  {pct}")


def predict(path: str, use_numpy: bool, topk: int = 1) -> dict:
    """How well layer L's routing predicts layer L+1's: a transition table (layer, top expert) -> the next layer's
    most frequent experts, learned on the first half of the rows and scored on the second half.  A hit means the
    predicted experts covered at least one of the next layer's picks for that position (Q's prefetch gate)."""
    head = read_head(path)
    table: dict[tuple[int, int], dict[int, int]] = {}
    eval_rows: list[tuple[int, list[int]]] = []
    n = 0
    half = None
    if use_numpy:
        arr, ids, mask = rows_numpy(path, head)
        n = int(arr.shape[0])
        half = n // 2
        top = ids[:, :, 0]
        # train
        for r in range(half):
            for layer in range(head.n_layers - 1):
                key = (layer, int(top[r, layer]))
                counts = table.setdefault(key, {})
                for e in ids[r, layer + 1]:
                    if e != NO_EXPERT:
                        counts[int(e)] = counts.get(int(e), 0) + 1
        for r in range(half, n):
            eval_rows.append((r, [int(x) for x in ids[r].reshape(-1)]))
        pred_top = {}
        for key, counts in table.items():
            ranked = sorted(counts.items(), key=lambda kv: -kv[1])[:topk]
            pred_top[key] = [e for e, _ in ranked]
        hits = [0] * head.n_layers
        picks = [0] * head.n_layers
        for r, flat in eval_rows:
            row_ids = [flat[l * head.n_used:(l + 1) * head.n_used] for l in range(head.n_layers)]
            for layer in range(head.n_layers - 1):
                key = (layer, row_ids[layer][0])
                pred = pred_top.get(key, [])
                nxt = [e for e in row_ids[layer + 1] if e != NO_EXPERT]
                if not nxt:
                    continue
                picks[layer] += 1
                if any(p in nxt for p in pred):
                    hits[layer] += 1
    else:
        all_rows = list(rows_stdlib(path, head))
        n = len(all_rows)
        half = n // 2
        for row in all_rows[:half]:
            for layer in range(head.n_layers - 1):
                key = (layer, row.layer_ids(layer, head.n_used)[0])
                counts = table.setdefault(key, {})
                for e in row.layer_ids(layer + 1, head.n_used):
                    if e != NO_EXPERT:
                        counts[e] = counts.get(e, 0) + 1
        pred_top = {key: [e for e, _ in sorted(c.items(), key=lambda kv: -kv[1])[:topk]] for key, c in table.items()}
        hits = [0] * head.n_layers
        picks = [0] * head.n_layers
        for row in all_rows[half:]:
            for layer in range(head.n_layers - 1):
                key = (layer, row.layer_ids(layer, head.n_used)[0])
                pred = pred_top.get(key, [])
                nxt = [e for e in row.layer_ids(layer + 1, head.n_used) if e != NO_EXPERT]
                if not nxt:
                    continue
                picks[layer] += 1
                if any(p in nxt for p in pred):
                    hits[layer] += 1
    rate = [round(h / p, 4) if p else None for h, p in zip(hits, picks)]
    learned = len(table)
    weighted = (sum(hits), sum(picks))
    return {"rows": n, "trained_on": half, "evaluated_on": n - half, "table_entries": learned,
            "per_layer": rate, "recall": round(weighted[0] / weighted[1], 4) if weighted[1] else None,
            "hits": hits, "picks": picks}


def print_predict(p: dict) -> None:
    print(f"predictor: layer L's top expert -> layer L+1's picks, {p['table_entries']} transitions learned on "
          f"{p['trained_on']} of {p['rows']} rows, scored on {p['evaluated_on']}")
    print("layer  recall")
    for layer, r in enumerate(p["per_layer"]):
        cell = "-" if r is None else f"{100.0 * r:5.1f}%"
        print(f"{layer:5d}  {cell}")
    overall = "-" if p["recall"] is None else f"{100.0 * p['recall']:.1f}%"
    print("overall recall: " + overall + "  (Q's gate: >= 50%)")


def dump(path: str, n: int, use_numpy: bool) -> None:
    head = read_head(path)
    if use_numpy:
        arr, ids, mask = rows_numpy(path, head)
        for r in range(min(n, int(arr.shape[0]))):
            row = arr[r]
            print(f"pos {int(row['pos']):7d} win {int(row['win']):5d} {PHASE_NAMES.get(int(row['phase']), '?'):7s} "
                  f"acc {ACCEPT_NAMES.get(int(row['acc']), '?'):3s} ids {[int(x) for x in ids[r][0]]} "
                  f"mask {int(mask[r][0]):04x}")
        return
    for r, row in enumerate(rows_stdlib(path, head)):
        if r >= n:
            break
        print(f"pos {row.pos:7d} win {row.win:5d} {PHASE_NAMES.get(row.phase, '?'):7s} "
              f"acc {ACCEPT_NAMES.get(row.accepted, '?'):3s} ids {row.layer_ids(0, head.n_used)} "
              f"mask {row.mask[0]:04x}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read a maya-ling routing trace (LING_TRACE=<file>).")
    ap.add_argument("file")
    ap.add_argument("--layers", action="store_true", help="VRAM hit rate per MoE layer")
    ap.add_argument("--predict", action="store_true", help="recall of layer L's routing for layer L+1 (halves)")
    ap.add_argument("--topk", type=int, default=1, help="experts predicted per transition (default 1)")
    ap.add_argument("--dump", type=int, default=0, metavar="N", help="print the first N rows")
    ap.add_argument("--json", action="store_true", help="the summary as JSON")
    ap.add_argument("--stdlib", action="store_true", help="read without numpy (same numbers)")
    ap.add_argument("--check", action="store_true", help="read both ways and compare the summary")
    args = ap.parse_args(argv)

    if not args.file:
        ap.error("a trace file is needed")
    use_numpy = have_numpy() and not args.stdlib

    if args.check:
        a = summary(args.file, use_numpy=True)
        b = summary(args.file, use_numpy=False)
        same = all(a[k] == b[k] for k in ("rows", "windows", "layer_picks", "layer_hits", "phases", "accepted"))
        print(f"numpy and stdlib agree: {same}")
        return 0 if same else 1

    if args.predict:
        print_predict(predict(args.file, use_numpy, args.topk))
        return 0
    if args.dump:
        dump(args.file, args.dump, use_numpy)
        return 0
    s = summary(args.file, use_numpy)
    if args.json:
        print(json.dumps(s, indent=2))
        return 0
    print_summary(s)
    if args.layers:
        print_layers(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
