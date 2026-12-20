#!/usr/bin/env bash
#
# run_performance_report.sh
#
# Runs the comprehensive performance benchmark suite and writes results
# to $CARGO_TARGET_DIR/performance_report.md (default: target/).
#
# Usage:
#   ./run_performance_report.sh
#
# Environment variables:
#   RAYON_NUM_THREADS  - Control parallel thread count (default: all cores)
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Building performance_report example (release) ==="
cargo build --example performance_report --release 2>&1

echo ""
echo "=== Running performance benchmarks ==="
echo "This may take a few minutes..."
echo ""

cargo run --example performance_report --release

echo ""
echo "=== Done ==="
echo "Results written to ${CARGO_TARGET_DIR:-target}/performance_report.md"
