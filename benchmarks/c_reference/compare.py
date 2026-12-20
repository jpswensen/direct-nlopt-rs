#!/usr/bin/env python3
"""Compare Rust (examples/profile_workloads) and pinned C reference driver output.

usage: compare.py ENGINE [ENGINE ...] < rows.tsv

stdin: TSV rows `label<TAB>c_line<TAB>rust_line_per_engine...`, one row per configuration,
with one Rust column per ENGINE argument, in the same order. A rust_line of the form
`error=<message>` means that engine's Rust run returned an error; it counts as not identical.
stdout: markdown table with, per engine, a parity column and the Rust timing. Parity is
bitwise: x bit patterns, minf (C) / fun (Rust) bit patterns, and nfev. A cell may hold several
runs of the same program (the interleaved rounds of compare_rust_c.sh) joined by `@@`: parity is
checked on the last one, timing is the median of the per-repetition rep_ms of all of them except
the first repetition of each (warm-up).
Exit status is 1 if any engine's row is not bitwise identical.
"""
import statistics
import struct
import sys


def kv(line):
    out = {}
    for tok in line.split():
        if "=" in tok:
            key, val = tok.split("=", 1)
            out[key] = val
    return out


def bits(value):
    return struct.unpack("<Q", struct.pack("<d", float(value)))[0]


def floats(csv):
    return [float(t) for t in csv.split(",") if t]


SEP = "@@"


def median_ms(runs):
    """Median rep_ms over `runs` (parsed lines), the first repetition of each run excluded."""
    reps = []
    for run in runs:
        values = floats(run["rep_ms"])
        reps += values[1:] if len(values) > 1 else values
    return statistics.median(reps)


def engine_cells(c, c_ms, cell):
    """Return (identical, [parity cell, Rust median ms cell, Rust / C cell]) for one engine."""
    parts = cell.split(SEP)
    for part in parts:
        if part.startswith("error="):
            message = part[len("error="):].replace("|", "/")
            return False, [f"NO: Rust error: {message}", "-", "-"]
    r = kv(parts[-1])
    c_x = floats(c["x"])
    r_x = floats(r["x"])
    diffs = []
    if not (len(c_x) == len(r_x) and all(bits(p) == bits(q) for p, q in zip(c_x, r_x))):
        diffs.append("x DIFF")
    if bits(c["minf"]) != bits(r["fun"]):
        diffs.append("minf DIFF")
    if c["nfev"] != r["nfev"]:
        diffs.append(f"nfev C={c['nfev']} Rust={r['nfev']}")
    r_ms = median_ms([kv(p) for p in parts])
    verdict = "yes" if not diffs else "NO: " + ", ".join(diffs)
    ratio = r_ms / c_ms if c_ms > 0 else float("nan")
    return not diffs, [verdict, f"{r_ms:.3f}", f"{ratio:.2f}"]


def main(engines):
    if not engines:
        sys.exit("usage: compare.py ENGINE [ENGINE ...] < rows.tsv")
    header = ["config", "C median ms"]
    for engine in engines:
        header += [f"{engine} identical", f"{engine} Rust median ms", f"{engine} Rust / C"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    mismatches = {engine: 0 for engine in engines}
    for raw in sys.stdin:
        raw = raw.rstrip("\n")
        if not raw:
            continue
        label, c_line, *r_lines = raw.split("\t")
        if len(r_lines) != len(engines):
            sys.exit(f"row {label!r}: expected {len(engines)} Rust columns, got {len(r_lines)}")
        c_runs = [kv(p) for p in c_line.split(SEP)]
        c = c_runs[-1]
        c_ms = median_ms(c_runs)
        cells = [label, f"{c_ms:.3f}"]
        for engine, r_line in zip(engines, r_lines):
            identical, engine_row = engine_cells(c, c_ms, r_line)
            if not identical:
                mismatches[engine] += 1
            cells += engine_row
        print("| " + " | ".join(cells) + " |")
    summary = ", ".join(f"{engine}={mismatches[engine]}" for engine in engines)
    print(f"\nrows not bitwise identical: {summary}")
    return 1 if any(mismatches.values()) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
