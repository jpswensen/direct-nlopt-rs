#!/usr/bin/env bash
# Rust vs the pinned NLOPT C reference: bitwise parity (x, minf, nfev) and timing.
#
# usage: benchmarks/compare_rust_c.sh [--full] [--no-gate] [--engine reference|fast|both]
#   default grid: dims {2,10}, maxfeval {5000}; --full adds maxfeval 50000.
#   Timing is interleaved: each configuration runs ROUNDS (default 3) rounds of [C, then every
#   engine], each process doing REPS repetitions (default 20 for maxfeval <= 5000, else 5). The
#   median is taken over all repetitions except the first of each process (warm-up); parity uses
#   the last repetition of the last round. The load average before and after is recorded.
#   --engine (default both): one Rust column per engine, each checked for parity against C.
#   Unless --no-gate is given, the run waits (up to QUIET_MAX_WAIT seconds, default 600) for
#   no cargo/rustc/nextest processes before timing, and records the state in the output.
# Env: CARGO_TARGET_DIR (default target), QUIET_MAX_WAIT, ROUNDS, REPS.
# Output: stdout and $CARGO_TARGET_DIR/c_reference/compare.md. Exit 1 on any parity mismatch.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}"
OUT="$CARGO_TARGET_DIR/c_reference"
ROUNDS="${ROUNDS:-3}"
SEP='@@'
# repetitions per process: short runs need many to be measurable
reps_for() { if [ "$1" -le 5000 ]; then echo "${REPS:-20}"; else echo "${REPS:-5}"; fi; }
DIMS="2 10"
MAXFEVALS="5000"
GATE=1

ENGINE=both
while [ $# -gt 0 ]; do
    case "$1" in
        --full) MAXFEVALS="5000 50000" ;;
        --no-gate) GATE=0 ;;
        --engine)
            [ $# -ge 2 ] || { echo "--engine needs reference, fast or both" >&2; exit 2; }
            ENGINE="$2"
            shift
            ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
case "$ENGINE" in
    reference|fast) ENGINES="$ENGINE" ;;
    both) ENGINES="reference fast" ;;
    *) echo "--engine must be reference, fast or both (got: $ENGINE)" >&2; exit 2 ;;
esac

busy() {
    local n
    n=$(ps -axo command | grep -E '(^|[/ ])(cargo|rustc|nextest)( |$)' | grep -vc grep || true)
    [ "$n" -gt 0 ]
}

"$HERE/c_reference/build.sh" "$OUT"
cargo build --release --example profile_workloads > "$OUT/cargo_build.log" 2>&1 \
    || { cat "$OUT/cargo_build.log" >&2; exit 1; }

RUST_BIN="$CARGO_TARGET_DIR/release/examples/profile_workloads"
C_GAB="$OUT/gablonsky_driver"
C_CD="$OUT/cdirect_driver"

GATE_STATE="quiet gate not applied (--no-gate)"
if [ "$GATE" -eq 1 ]; then
    waited=0
    max="${QUIET_MAX_WAIT:-600}"
    while busy && [ "$waited" -lt "$max" ]; do
        sleep 5
        waited=$((waited + 5))
    done
    if busy; then quiet=no; else quiet=yes; fi
    GATE_STATE="quiet=$quiet waited=${waited}s"
fi

LOAD_BEFORE="$(uptime)"
ROWS="$OUT/rows.tsv"
: > "$ROWS"
row() { local label="$1" c="$2"; shift 2; { printf '%s\t%s' "$label" "$c"; printf '\t%s' "$@"; printf '\n'; } >> "$ROWS"; }

for dim in $DIMS; do
    for mf in $MAXFEVALS; do
        for func in sphere rosenbrock rastrigin sphere_shift; do
            for pair in "0 GablonskyOriginal" "1 GablonskyLocallyBiased"; do
                read -r algo_c algo_r <<<"$pair"
                reps=$(reps_for "$mf")
                c=""
                rs=()
                for eng in $ENGINES; do rs+=(""); done
                for _round in $(seq "$ROUNDS"); do
                    o=$("$C_GAB" "$func" "$dim" "$mf" "$algo_c" 1e-4 "$reps") \
                        || { echo "C gablonsky_driver failed: $func d=$dim mf=$mf algo=$algo_c" >&2; exit 1; }
                    c="${c:+$c$SEP}$o"
                    i=0
                    for eng in $ENGINES; do
                        r=$(PW_ENGINE=$eng PW_MAGIC_EPS=1e-4 "$RUST_BIN" "$algo_r" "$dim" "$mf" "$reps" "$func" 2>&1) \
                            || r="error=$(printf '%s' "$r" | tr '\t\n' '  ')"
                        rs[$i]="${rs[$i]:+${rs[$i]}$SEP}$r"
                        i=$((i + 1))
                    done
                done
                row "gablonsky $algo_r $func d=$dim mf=$mf" "$c" "${rs[@]}"
            done
        done
        for func in sphere rosenbrock sphere_shift; do
            for triple in "0 Original" "13 LocallyBiased" "16 Randomized"; do
                read -r which algo_r <<<"$triple"
                reps=$(reps_for "$mf")
                c=""
                rs=()
                for eng in $ENGINES; do rs+=(""); done
                for _round in $(seq "$ROUNDS"); do
                    o=$("$C_CD" "$func" "$dim" "$mf" "$which" "$reps" 0) \
                        || { echo "C cdirect_driver failed: $func d=$dim mf=$mf which=$which" >&2; exit 1; }
                    c="${c:+$c$SEP}$o"
                    i=0
                    for eng in $ENGINES; do
                        r=$(PW_ENGINE=$eng PW_MAGIC_EPS=0 "$RUST_BIN" "$algo_r" "$dim" "$mf" "$reps" "$func" 2>&1) \
                            || r="error=$(printf '%s' "$r" | tr '\t\n' '  ')"
                        rs[$i]="${rs[$i]:+${rs[$i]}$SEP}$r"
                        i=$((i + 1))
                    done
                done
                row "cdirect $algo_r $func d=$dim mf=$mf" "$c" "${rs[@]}"
            done
        done
    done
done

status=0
python3 "$HERE/c_reference/compare.py" $ENGINES < "$ROWS" > "$OUT/table.md" || status=$?
{
    echo "# Rust vs pinned NLOPT C reference"
    echo "grid: dims=[$DIMS] maxfeval=[$MAXFEVALS] rounds=$ROUNDS reps=$(reps_for 5000)/$(reps_for 50000) (maxfeval <=5000 / larger) engines=[$ENGINES]; $GATE_STATE"
    echo "load before: $LOAD_BEFORE"
    echo "load after:  $(uptime)"
    echo
    cat "$OUT/table.md"
} > "$OUT/compare.md"
cat "$OUT/compare.md"
exit "$status"
