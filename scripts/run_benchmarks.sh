#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build}"
RESULTS_DIR="${RESULTS_DIR:-${ROOT}/results}"
SOC_VERSION="${SOC_VERSION:-Ascend910B1}"
CANN_ROOT="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.0}"
if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ] && [ ! -d "$CANN_ROOT" ]; then
    CANN_ROOT="/usr/local/Ascend/ascend-toolkit/latest"
fi
if [ -d "$CANN_ROOT" ]; then
    CANN_ROOT="$(cd "$CANN_ROOT" && pwd -P)"
fi

mkdir -p "$RESULTS_DIR/plots"
RESULTS_DIR="$(cd "$RESULTS_DIR" && pwd)"
mkdir -p "$BUILD_DIR"
BUILD_DIR="$(cd "$BUILD_DIR" && pwd)"

detect_npu() {
    compgen -G "/dev/davinci*" > /dev/null 2>&1 || return 1
    local smi=""
    smi="$(command -v npu-smi 2>/dev/null || true)"
    if [ -z "$smi" ] && [ -x /usr/local/sbin/npu-smi ]; then
        smi=/usr/local/sbin/npu-smi
    fi
    if [ -n "$smi" ] && ! timeout 8 "$smi" info > /dev/null 2>&1; then
        echo "[run] warning: /dev/davinci* present but npu-smi info failed; trying NPU build anyway" >&2
    fi
    return 0
}

FORCE_MODE="${FORCE_MODE:-auto}"
if [ "$FORCE_MODE" = "auto" ]; then
    if detect_npu; then
        MODE=npu
    else
        MODE=cpu
    fi
elif [ "$FORCE_MODE" = "npu" ] || [ "$FORCE_MODE" = "cpu" ]; then
    MODE="$FORCE_MODE"
else
    echo "[run][ERROR] FORCE_MODE must be auto, cpu or npu (got '$FORCE_MODE')" >&2
    exit 2
fi

echo "[run] project root : $ROOT"
echo "[run] CANN root    : $CANN_ROOT"
echo "[run] run mode     : $MODE (requested: $FORCE_MODE)"
if [ "$MODE" = "cpu" ]; then
    echo "[run] note         : no NPU available -> CPU-debug PV simulator; default calibrated probe scaling"
fi

rm -f "$RESULTS_DIR/metrics.csv" "$RESULTS_DIR/metrics.json" "$RESULTS_DIR/report_manifest.json"

if [ "$MODE" = "npu" ]; then
    if [ -r "$CANN_ROOT/set_env.sh" ]; then
        set +u
        source "$CANN_ROOT/set_env.sh" > /dev/null 2>&1 || true
        set -u
    fi
fi

configure_build() {
    local mode="$1"
    if [ ! -f "$BUILD_DIR/.lab3_run_mode" ] || [ "$(cat "$BUILD_DIR/.lab3_run_mode" 2>/dev/null || true)" != "$mode" ]; then
        rm -rf "$BUILD_DIR"
    fi
    mkdir -p "$BUILD_DIR"
    echo "[run] configuring CMake (RUN_MODE=${mode}, SOC_VERSION=${SOC_VERSION})"
    if ! cmake -S "$ROOT" -B "$BUILD_DIR" \
            -DRUN_MODE="$mode" -DSOC_VERSION="$SOC_VERSION" -DCANN_ROOT="$CANN_ROOT" \
            > "$BUILD_DIR/configure.log" 2>&1; then
        echo "[run][ERROR] CMake configure failed; log follows:" >&2
        tail -40 "$BUILD_DIR/configure.log" >&2
        exit 1
    fi
    echo "[run] building ($(nproc) jobs)"
    if ! cmake --build "$BUILD_DIR" -j "$(nproc)" > "$BUILD_DIR/build.log" 2>&1; then
        echo "[run][ERROR] build failed; log tail follows:" >&2
        tail -60 "$BUILD_DIR/build.log" >&2
        exit 1
    fi
    echo "$mode" > "$BUILD_DIR/.lab3_run_mode"
}

if [ "${SKIP_BUILD:-0}" = "1" ] && [ -x "$BUILD_DIR/gelu_bench" ]; then
    echo "[run] SKIP_BUILD=1: reusing $BUILD_DIR/gelu_bench"
else
    configure_build "$MODE"
fi

BIN="$BUILD_DIR/gelu_bench"
if [ ! -x "$BIN" ]; then
    echo "[run][ERROR] benchmark binary not found: $BIN" >&2
    exit 1
fi

ARGS=(--out-dir "$RESULTS_DIR" --soc-version "$SOC_VERSION")
if [ -n "${SIZES:-}" ]; then
    ARGS+=(--sizes "$SIZES")
fi
if [ -n "${BLOCKS:-}" ]; then
    ARGS+=(--blocks "$BLOCKS")
fi
if [ -n "${UB_BUDGET:-}" ]; then
    ARGS+=(--ub-budget "$UB_BUDGET")
fi

if [ "$MODE" = "npu" ]; then
    WARMUP="${WARMUP:-5}"
    ITERS="${ITERS:-50}"
    ARGS+=(--warmup "$WARMUP" --iters "$ITERS")
    echo "[run] NPU benchmark: warmup=${WARMUP} iters=${ITERS} (full-size literal measurement)"
else
    SIM_WARMUP="${SIM_WARMUP:-1}"
    SIM_ITERS="${SIM_ITERS:-2}"
    SIM_PROBE_ELEMS="${SIM_PROBE_ELEMS:-65000}"
    ARGS+=(--warmup "$SIM_WARMUP" --iters "$SIM_ITERS" --sim-probe-elems "$SIM_PROBE_ELEMS")
    if [ "${EXACT:-0}" = "1" ]; then
        ARGS+=(--exact)
        echo "[run] CPU simulator EXACT mode: literal full-size kernels (expect long runtimes!)"
    else
        echo "[run] CPU simulator calibrated scaling: probe=${SIM_PROBE_ELEMS} elems, warmup=${SIM_WARMUP}, iters=${SIM_ITERS}"
    fi
fi

echo "[run] executing: $BIN ${ARGS[*]}"
set +e
( cd "$BUILD_DIR" && "$BIN" "${ARGS[@]}" ) 2>&1 | tee "$RESULTS_DIR/benchmark.log"
BENCH_RC=${PIPESTATUS[0]}
set -e
if [ "$BENCH_RC" -ne 0 ]; then
    echo "[run][ERROR] benchmark exited with code $BENCH_RC" >&2
    exit "$BENCH_RC"
fi
if [ ! -s "$RESULTS_DIR/metrics.csv" ]; then
    echo "[run][ERROR] metrics.csv was not produced" >&2
    exit 1
fi

bash "$ROOT/scripts/collect_env.sh" "$RESULTS_DIR/env_info.txt"
{
    echo ""
    echo "================================================================================"
    echo "Benchmark invocation"
    echo "================================================================================"
    if [ "$MODE" = "npu" ]; then
        echo "Selected mode: npu (literal hardware measurement, timing_basis=measured)"
        echo "Warmup: ${WARMUP}, timed iterations: ${ITERS}"
    else
        if [ "${EXACT:-0}" = "1" ]; then
            echo "Selected mode: cpu (CPU-debug PV simulator, --exact literal run)"
        else
            echo "Selected mode: cpu (CPU-debug PV simulator, calibrated probe scaling, timing_basis=simulator_pv_scaled)"
            echo "Probe elements: ${SIM_PROBE_ELEMS}, warmup: ${SIM_WARMUP}, timed iterations: ${SIM_ITERS}"
        fi
    fi
    echo "Binary: ${BIN}"
    echo "Command: ${BIN} ${ARGS[*]}"
    echo "Benchmark exit code: ${BENCH_RC}"
} >> "$RESULTS_DIR/env_info.txt"

python3 "$ROOT/scripts/generate_report_assets.py" --results-dir "$RESULTS_DIR"

EXPECTED=(
    "$RESULTS_DIR/env_info.txt"
    "$RESULTS_DIR/metrics.csv"
    "$RESULTS_DIR/metrics.json"
    "$RESULTS_DIR/tables.md"
    "$RESULTS_DIR/plots/plot1_fixedM_gflops.png"
    "$RESULTS_DIR/plots/plot2_fixedM_gbs.png"
    "$RESULTS_DIR/plots/plot3_fixedM_time.png"
    "$RESULTS_DIR/plots/plot1_fixedN_gflops.png"
    "$RESULTS_DIR/plots/plot2_fixedN_gbs.png"
    "$RESULTS_DIR/plots/plot3_fixedN_time.png"
)
MISSING=0
for f in "${EXPECTED[@]}"; do
    if [ ! -s "$f" ]; then
        echo "[run][ERROR] missing expected artifact: $f" >&2
        MISSING=1
    fi
done
if [ "$MISSING" -ne 0 ]; then
    exit 1
fi

echo ""
echo "[run] done. Artifacts in ${RESULTS_DIR}:"
ls -lh "$RESULTS_DIR/env_info.txt" "$RESULTS_DIR/metrics.csv" "$RESULTS_DIR/metrics.json" "$RESULTS_DIR/tables.md"
ls -lh "$RESULTS_DIR/plots"
