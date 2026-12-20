#!/usr/bin/env bash
# Builds the NLOPT DIRECT C reference drivers used by benchmarks/compare_rust_c.sh.
#
# Canonical binaries (no suffix) are the bitwise parity oracle: -O2 -ffp-contract=off
# -fno-fast-math, no -march. Binaries with the _O3 suffix are speed-only references with
# the same FP flags at -O3. They are not used for parity.
#
# The NLOPT sources are the ones build.rs compiles (../nlopt, read-only). Same translation
# units, same include order, so the C reference matches the Rust build.rs reference.
#
# usage: benchmarks/c_reference/build.sh [output_dir]     (default: target/c_reference)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
NLOPT="$ROOT/../nlopt"
OUT="${1:-$ROOT/target/c_reference}"
CC="${CC:-cc}"

DIRECT="$NLOPT/src/algs/direct"
CDIRECT="$NLOPT/src/algs/cdirect"
UTIL="$NLOPT/src/util"
SHIM="$ROOT/nlopt-shim"

for f in "$DIRECT/DIRect.c" "$CDIRECT/cdirect.c" "$UTIL/mt19937ar.c"; do
    [ -f "$f" ] || { echo "missing NLOPT source: $f (expected NLOPT checkout at $NLOPT)" >&2; exit 1; }
done

SOURCES=(
    "$DIRECT/DIRect.c" "$DIRECT/DIRsubrout.c" "$DIRECT/DIRserial.c" "$DIRECT/direct_wrap.c"
    "$CDIRECT/cdirect.c"
    "$UTIL/stop.c" "$UTIL/redblack.c" "$UTIL/qsort_r.c" "$UTIL/mt19937ar.c" "$UTIL/timer.c"
    "$SHIM/nlopt_util_shim.c" "$SHIM/nlopt_trace_shim.c"
)
INCLUDES=("-I$SHIM" "-I$DIRECT" "-I$CDIRECT" "-I$UTIL")
FP_FLAGS=(-ffp-contract=off -fno-fast-math -w)

mkdir -p "$OUT"

build() { # <output name> <driver.c> <opt flags...>
    local name=$1 driver=$2
    shift 2
    "$CC" "$@" "${FP_FLAGS[@]}" "${INCLUDES[@]}" -o "$OUT/$name" "$HERE/$driver" "${SOURCES[@]}" -lm
    echo "built $OUT/$name ($*)"
}

build gablonsky_driver gablonsky_driver.c -O2
build cdirect_driver cdirect_driver.c -O2
build gablonsky_driver_O3 gablonsky_driver.c -O3
build cdirect_driver_O3 cdirect_driver.c -O3
