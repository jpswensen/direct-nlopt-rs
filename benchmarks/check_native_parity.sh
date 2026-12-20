#!/usr/bin/env bash
# Native vs baseline-CPU parity: `.cargo/config.toml` builds the crate with `-C target-cpu=native`.
# This checks that doing so does not change one bit of any differential-test outcome.
#
# usage: benchmarks/check_native_parity.sh
#   Builds test_differential_cdirect and test_differential_gablonsky (feature nlopt-compare:
#   needs a C compiler and the NLOPT checkout in ../nlopt) twice, each in its own target dir:
#     native   default flags (target-cpu=native, from .cargo/config.toml)
#     generic  RUSTFLAGS="" (the target's baseline CPU; replaces the config's rustflags)
#   and runs their default (non-ignored) tests serially. Every matrix prints an FNV-1a digest
#   over all of its outcomes (x, f, nfev, return code, evaluation trace), one for the C
#   reference and one for the Rust run: 8 CDirect matrices and 6 Gablonsky runs (3 suites x 2
#   engines) = 14 digests. The script extracts them from both runs, diffs them, and checks
#   that the builds really got the rustflags above (read from cargo's fingerprint files).
# Env: CARGO_TARGET_DIR (default target); the builds go to $CARGO_TARGET_DIR/parity/{native,generic}.
# Output: stdout verdict; logs and digest lists in $CARGO_TARGET_DIR/parity/.
# Exit 1 on any digest difference, fewer than 14 digests, a failing test, or unexpected rustflags.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
OUT="${CARGO_TARGET_DIR:-target}/parity"
EXPECTED=14

case "${1:-}" in
    "") ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
esac

mkdir -p "$OUT"

# build_and_run <native|generic>: build and run the two suites; log to $OUT/<label>.log
build_and_run() {
    local label=$1
    (
        unset CARGO_ENCODED_RUSTFLAGS CARGO_BUILD_RUSTFLAGS
        if [ "$label" = native ]; then unset RUSTFLAGS; else export RUSTFLAGS=""; fi
        export CARGO_TARGET_DIR="$OUT/$label"
        cargo test --release --features nlopt-compare \
            --test test_differential_cdirect --test test_differential_gablonsky \
            -- --nocapture --test-threads=1
    ) > "$OUT/$label.log" 2>&1 || {
        tail -n 30 "$OUT/$label.log" >&2
        echo "FAIL: $label build or tests failed (full log: $OUT/$label.log)" >&2
        exit 1
    }
}

# digests <log>: "<name> C=<hex> Rust=<hex>", one line per digest, sorted
digests() {
    awk '
        /^=== cdirect differential \[[A-Za-z0-9_]+\]/ {
            s = $0; sub(/^=== cdirect differential \[/, "", s); sub(/\].*/, "", s); name = "cdirect/" s; next
        }
        /^ +digest +C=/ && name != "" { print name, $2, $3; name = ""; next }
        /^\[[A-Za-z0-9_]+\/[A-Za-z]+\] digest C=/ { n = $1; gsub(/[][]/, "", n); print "gablonsky/" n, $3, $4 }
    ' "$1" | sort
}

# recorded_rustflags <label>: the rustflags cargo recorded for the two test binaries
recorded_rustflags() {
    local files=("$OUT/$1"/release/.fingerprint/direct-nlopt-rs-*/test-integration-test-test_differential_*.json)
    [ -e "${files[0]}" ] || { echo "FAIL: no cargo fingerprint files under $OUT/$1" >&2; exit 1; }
    grep -ho '"rustflags":\[[^]]*\]' "${files[@]}" | sort -u || true
}

build_and_run native
build_and_run generic

native_flags="$(recorded_rustflags native)"
generic_flags="$(recorded_rustflags generic)"
echo "native  rustflags: ${native_flags:-<none recorded>}"
echo "generic rustflags: ${generic_flags:-<none recorded>}"
case "$native_flags" in *target-cpu=native*) ;; *)
    echo "FAIL: the native build did not use -C target-cpu=native" >&2; exit 1 ;;
esac
case "$generic_flags" in *target-cpu*)
    echo "FAIL: the generic build still has a target-cpu flag" >&2; exit 1 ;;
esac

digests "$OUT/native.log" > "$OUT/native.digests"
digests "$OUT/generic.log" > "$OUT/generic.digests"
n_native=$(wc -l < "$OUT/native.digests" | tr -d ' ')
n_generic=$(wc -l < "$OUT/generic.digests" | tr -d ' ')
echo "digests found: native $n_native, generic $n_generic (expected at least $EXPECTED)"
if [ "$n_native" -lt "$EXPECTED" ] || [ "$n_generic" -lt "$EXPECTED" ]; then
    echo "FAIL: fewer digests than expected; see $OUT/native.log and $OUT/generic.log" >&2
    exit 1
fi

if diff -u "$OUT/native.digests" "$OUT/generic.digests" > "$OUT/digests.diff"; then
    echo "PASS: all $n_native digests (C and Rust columns) are identical between the native and the baseline-CPU build"
else
    cat "$OUT/digests.diff" >&2
    echo "FAIL: digests differ between the native and the baseline-CPU build" >&2
    exit 1
fi
