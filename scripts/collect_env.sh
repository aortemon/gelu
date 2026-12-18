#!/usr/bin/env bash
# collect_env.sh — collect build/runtime environment information for Lab 3.
#
# Usage:
#   scripts/collect_env.sh [output_file]
# Default output: <project_root>/results/env_info.txt
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-${ROOT}/results/env_info.txt}"
mkdir -p "$(dirname "${OUT}")"

CANN_ROOT="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.0}"
if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ] && [ ! -d "$CANN_ROOT" ]; then
    CANN_ROOT="/usr/local/Ascend/ascend-toolkit/latest"
fi
if [ -d "$CANN_ROOT" ]; then
    CANN_ROOT="$(cd "$CANN_ROOT" && pwd -P)"
fi

section() {
    echo ""
    echo "================================================================================"
    echo "$1"
    echo "================================================================================"
}

run_or_na() {
    local label="$1"
    shift
    echo "\$ $*"
    "$@" 2>&1 || echo "[unavailable / exit code $?]"
}

{
    echo "Laboratory Work 3 — GELU on Ascend C: Environment Information"
    echo "Generated: $(date -u '+%Y-%m-%dT%H:%M:%SZ') (UTC)"
    echo "Host: $(hostname 2>/dev/null || echo unknown)"
    echo "Project root: ${ROOT}"

    section "Operating system / kernel"
    if [ -r /etc/os-release ]; then
        grep -E '^(PRETTY_NAME|NAME|VERSION|ID)=' /etc/os-release || cat /etc/os-release
    fi
    uname -a || true

    section "CPU / memory"
    run_or_na "lscpu" bash -c "lscpu 2>/dev/null | grep -E 'Architecture|Model name|CPU\(s\)|Thread|Core|Socket|MHz' || true"
    run_or_na "free -h" bash -c "free -h 2>/dev/null || cat /proc/meminfo | head -5"

    section "CANN toolkit"
    echo "ASCEND_HOME_PATH (resolved CANN_ROOT): ${CANN_ROOT}"
    if [ -d "$CANN_ROOT" ]; then
        if [ -r "$CANN_ROOT/version.cfg" ]; then
            echo "--- ${CANN_ROOT}/version.cfg ---"
            head -20 "$CANN_ROOT/version.cfg"
        fi
        if [ -r "$CANN_ROOT/compiler/version.info" ]; then
            echo "--- ${CANN_ROOT}/compiler/version.info ---"
            head -20 "$CANN_ROOT/compiler/version.info"
        fi
        echo "--- compiler tools ---"
        ls -l "$CANN_ROOT/x86_64-linux/bin/bisheng" "$CANN_ROOT/x86_64-linux/bin/ccec" 2>&1 || true
        if [ -x "$CANN_ROOT/x86_64-linux/bin/bisheng" ]; then
            "$CANN_ROOT/x86_64-linux/bin/bisheng" --version 2>&1 | head -5
        fi
        if [ -x "$CANN_ROOT/x86_64-linux/bin/ccec" ]; then
            "$CANN_ROOT/x86_64-linux/bin/ccec" --version 2>&1 | head -5
        fi
        echo "--- CPU-debug simulator libraries ---"
        ls -l "$CANN_ROOT/tools/cpudebug/lib64/Ascend910B1/libcpudebug.so" \
              "$CANN_ROOT/tools/cpudebug/lib64/Ascend910B1/libtikcpp_debug.so" \
              "$CANN_ROOT/tools/cpudebug/lib64/libascendc_acl_stub.so" \
              "$CANN_ROOT/x86_64-linux/simulator/dav_2201/lib/libpem_davinci.so" 2>&1 || true
    else
        echo "CANN installation not found at ${CANN_ROOT}"
    fi

    section "Host tools"
    run_or_na "g++" g++ --version
    run_or_na "gcc" gcc --version
    run_or_na "cmake" cmake --version
    run_or_na "make" make --version
    run_or_na "python3" python3 --version
    run_or_na "pip packages" bash -c "python3 -c 'import numpy, pandas, matplotlib; print(\"numpy\", numpy.__version__); print(\"pandas\", pandas.__version__); print(\"matplotlib\", matplotlib.__version__)'"

    section "NPU / Ascend device availability"
    if compgen -G "/dev/davinci*" > /dev/null; then
        echo "Device nodes:"
        ls -l /dev/davinci* 2>&1 || true
    else
        echo "Device nodes: none (/dev/davinci* absent) -> no Ascend NPU available on this machine"
    fi
    NPU_SMI="$(command -v npu-smi 2>/dev/null || true)"
    if [ -z "$NPU_SMI" ] && [ -x /usr/local/sbin/npu-smi ]; then
        NPU_SMI=/usr/local/sbin/npu-smi
    fi
    if [ -n "$NPU_SMI" ]; then
        echo "npu-smi path: ${NPU_SMI}"
        echo "\$ ${NPU_SMI} info"
        timeout 8 "$NPU_SMI" info 2>&1 || echo "[npu-smi info failed / unavailable, exit code $?]"
    else
        echo "npu-smi: not found"
    fi

    section "Build configuration"
    cat <<'EOF'
CMake modes (see CMakeLists.txt):
  -DRUN_MODE=cpu  (default): CPU-debug / PV simulator build using g++ 13 with
      -std=c++17 -O2 -fno-strict-aliasing -Wall -Wextra
      -D__CCE_AICORE__=220 -D__DAV_C220__ -D__NPU_ARCH__=2201
      -D_GLIBCXX_USE_CXX11_ABI=0 -D__CCE_KT_TEST__=1 -DASCENDC_CPU_DEBUG=1
      kernels launched through ICPU_RUN_KF (tikicpulib.h); ACL calls are
      serviced by the CPU-debug ACL stub (libascendc_acl_stub).
  -DRUN_MODE=npu: real Ascend C kernels compiled with CANN bisheng via
      ascendc_library() into libgelu_kernels.so; host driver launches them via
      generated ACLRT_LAUNCH_KERNEL(...) stubs and ACL runtime.
      Target SoC default: Ascend910B1 (__NPU_ARCH__=2201, dav-c220).

Target kernel configuration:
  AIV-only kernels (KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY));
  float32 row-major input/output; 8 vector blocks (blocks can be overridden);
  UB budget for tiling default 184320 bytes (180 KiB of 192 KiB UB);
  ub_tiling: TQue<VECIN,2> + TQue<VECOUT,2> double buffering, tile 7616 floats;
  naive_kernel: single-buffered serial DataCopy with NAIVE_TILE_ELEMS=1024;
  reference: built-in AscendC::Gelu (tanh approximation, cross-check only).
EOF

    section "Simulator timing note"
    cat <<'EOF'
The CANN CPU-debug PV simulator (libpem_davinci) executes the vector pipeline
in a serial software timing model and costs roughly 10-30 microseconds of host
wall time per element per kernel. Literal full-size x 50 iterations is therefore
not practical in the simulator (days for the 8192x1024 sizes).

When no NPU is present, scripts/run_benchmarks.sh builds RUN_MODE=cpu and runs
gelu_bench in its default simulator scaled mode (timing_basis=simulator_pv_scaled):
  * the real kernel binaries are executed on a 65000-element probe tensor per
    version (including a non-tile-multiple tail and multiple tiles per block);
  * simulator launch/fork overhead is measured with an empty launch;
  * per-element cost is taken as (probe_mean - launch_overhead) / probe_elems and
    scaled linearly to every requested (M, N);
  * accuracy is validated over the whole 65000-element probe grid (full [-6, 6]);
  * metrics.csv stores timing_basis, validated_elems and sim_scale_factor.
These GFLOPS/GB/s values characterize the PV simulator model (wall-clock ms in
the scaled units), not real Ascend 910B hardware throughput. On an NPU machine,
scripts/run_benchmarks.sh builds RUN_MODE=npu and records literal full-size
measurements (warmup 5, 50 timed iterations; timing_basis=measured).
EOF
} > "$OUT" 2>&1

echo "[collect_env] wrote ${OUT}"
