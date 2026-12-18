/*
 * main.cpp — Host driver for Laboratory Work 3: GELU on Ascend C.
 *
 * Runs all requested tensor sizes and all three kernel versions
 * (reference = built-in AscendC::Gelu for cross-check, naive_kernel,
 *  ub_tiling), validates accuracy against the double-precision erf GELU
 * reference rounded to float32, measures kernel execution time (excluding
 * allocation and H2D/D2H copies), computes GFLOPS / GB/s / Speedup and writes
 * results/metrics.csv + results/metrics.json incrementally.
 *
 * Build modes (see CMakeLists.txt):
 *   - CPU-debug / PV simulator (ASCENDC_CPU_DEBUG=1):
 *       kernels execute on the CANN CPU-debug simulator (libcpudebug +
 *       libpem_davinci PV model) via ICPU_RUN_KF; ACL calls are serviced by
 *       the ACL stub (libascendc_acl_stub).
 *   - Real NPU (default on hardware):
 *       kernels are launched with <<<blockDim, nullptr, stream>>> and timed
 *       with aclrtSynchronizeStream.
 *
 * Timing in the PV simulator
 * --------------------------
 * The PV cycle model needs ~20..30 microseconds of host wall time per element
 * per kernel, i.e. days for one 8192x1024 launch; full-size 50-iteration runs
 * are only feasible on real Ascend hardware.  Therefore the simulator build
 * uses a calibrated scaling mode by default:
 *   1. The exact kernel binaries are executed on a probe tensor of
 *      --sim-probe-elems elements (default 65000, includes a non-tile-multiple
 *      tail and multiple tiles per block) with the normal warmup + measured
 *      iterations.
 *   2. The simulator launch/fork overhead T0 is measured with an empty launch.
 *   3. For every requested (M, N), the per-element kernel cost
 *        rate = (mean_probe_time - T0) / probe_elems
 *      is scaled linearly:  time(M,N) = rate * M * N.
 *      The simulator's PV compute cost is strictly linear in vector repeats
 *      (verified to <1% over 4x..64x probe scaling), while UB tile loops add
 *      only a small constant per tile.
 *   4. Accuracy is validated on the full probe grid (65000 points over
 *      [-6, 6]); metrics.csv records timing_basis=simulator_pv_scaled,
 *      validated_elems and sim_scale_factor so this is never confused with
 *      full-size NPU measurements.
 * Pass --exact in the simulator to disable scaling and run literal full-size
 * kernels (only practical for tiny custom --sizes).
 *
 * Usage:
 *   gelu_bench [options]
 *     --sizes MxN,MxN,...   explicit size list (overrides default series)
 *     --warmup N            warmup iterations   (default 1 sim / 5 npu)
 *     --iters N             measured iterations (default 3 sim / 50 npu)
 *     --blocks N            vector blocks per launch (default 8)
 *     --ub-budget BYTES     UB budget for tiling (default 184320)
 *     --soc-version STR     SoC name for metadata (default Ascend910B1)
 *     --out-dir DIR         output directory (default results)
 *     --eps FLOAT           relative-error epsilon (default 1e-7)
 *     --exact               simulator: run literal full-size kernels
 *     --sim-probe-elems N   simulator scaled mode probe size (default 65000)
 *     --run-id N            run identifier stored in metrics
 */
#include "acl/acl.h"
#include "host/tiling_data.h"
#include "host/metrics.hpp"

#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
#define LAB3_SIMULATOR 1
#else
#define LAB3_SIMULATOR 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Kernel declarations / launch headers
//   Simulator: direct device entry points called through ICPU_RUN_KF.
//   NPU: generated aclrtlaunch_<kernel> stubs from ascendc_library, invoked
//        with the standard ACLRT_LAUNCH_KERNEL macro (portable C++).
// ---------------------------------------------------------------------------
#if LAB3_SIMULATOR
extern "C" __global__ __aicore__ void gelu_naive_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR tiling);
extern "C" __global__ __aicore__ void gelu_ub_tiling_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR tiling);
extern "C" __global__ __aicore__ void gelu_ref_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR tiling);
#else
#include "aclrtlaunch_gelu_naive_kernel.h"
#include "aclrtlaunch_gelu_ub_tiling_kernel.h"
#include "aclrtlaunch_gelu_ref_kernel.h"
#endif

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t NAIVE_TILE_ELEMS = 1024;  // must match kernels/gelu_naive.cpp

enum KernelId : int {
    KID_REFERENCE = 0,
    KID_NAIVE = 1,
    KID_UB_TILING = 2,
};

const int kRunOrder[3] = {KID_REFERENCE, KID_NAIVE, KID_UB_TILING};

const char* version_name(int kid)
{
    switch (kid) {
        case KID_REFERENCE: return "reference";
        case KID_NAIVE:     return "naive_kernel";
        case KID_UB_TILING: return "ub_tiling";
        default:            return "unknown";
    }
}

// Launch helper. Returns elapsed milliseconds of one kernel invocation
// (launch + synchronisation; excludes all host<->device copies).
double launch_timed(int kid, uint32_t blocks, uint8_t* x, uint8_t* y, uint8_t* tiling,
                    aclrtStream stream)
{
    const auto t0 = Clock::now();
#if LAB3_SIMULATOR
    (void)stream;
    switch (kid) {
        case KID_REFERENCE: ICPU_RUN_KF(gelu_ref_kernel, blocks, x, y, tiling); break;
        case KID_NAIVE:     ICPU_RUN_KF(gelu_naive_kernel, blocks, x, y, tiling); break;
        case KID_UB_TILING: ICPU_RUN_KF(gelu_ub_tiling_kernel, blocks, x, y, tiling); break;
        default: break;
    }
#else
    uint32_t launch_ret = 0;
    switch (kid) {
        case KID_REFERENCE:
            launch_ret = ACLRT_LAUNCH_KERNEL(gelu_ref_kernel)(blocks, stream, x, y, tiling);
            break;
        case KID_NAIVE:
            launch_ret = ACLRT_LAUNCH_KERNEL(gelu_naive_kernel)(blocks, stream, x, y, tiling);
            break;
        case KID_UB_TILING:
            launch_ret = ACLRT_LAUNCH_KERNEL(gelu_ub_tiling_kernel)(blocks, stream, x, y, tiling);
            break;
        default: break;
    }
    if (launch_ret != 0) {
        std::fprintf(stderr, "[bench][ERROR] kernel launch failed: %u\n", launch_ret);
    }
    aclrtSynchronizeStream(stream);
#endif
    const auto t1 = Clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// UB budget -> largest multiple-of-64 tile that fits:
//   ub_tiling : inQ(2*tile*4) + outQ(2*tile*4) + work(2*tile*4) + mask
//   reference : inQ(2*tile*4) + outQ(2*tile*4) + tmp(2*tile*4)
uint32_t compute_tile_elems(uint32_t ub_budget, bool needs_mask)
{
    uint32_t tile = (ub_budget / (6u * sizeof(float))) / 64u * 64u;
    while (tile > 64u) {
        const uint32_t mask_bytes = needs_mask ? (((tile / 8u) + 31u) / 32u * 32u) : 0u;
        const uint32_t need = 6u * tile * static_cast<uint32_t>(sizeof(float)) + mask_bytes;
        if (need <= ub_budget) {
            break;
        }
        tile -= 64u;
    }
    return (tile < 64u) ? 64u : tile;
}

struct TilingPlan {
    uint32_t padded = 0;
    uint32_t tile = 0;
    uint32_t blocks = 0;
    uint32_t elems_per_core = 0;
};

TilingPlan make_plan(int kid, uint64_t total, uint32_t req_blocks, uint32_t ub_budget)
{
    TilingPlan p;
    p.padded = GeluAlignUp(static_cast<uint32_t>(total), GELU_ELEM_ALIGN);
    p.tile = (kid == KID_REFERENCE) ? compute_tile_elems(ub_budget, false)
             : (kid == KID_NAIVE ? NAIVE_TILE_ELEMS : compute_tile_elems(ub_budget, true));
    if (p.padded == 0) {
        p.blocks = req_blocks;
        p.elems_per_core = 0;
        return p;
    }
    uint32_t blocks = std::min<uint32_t>(req_blocks, std::max<uint32_t>(1u, p.padded / 8u));
    uint32_t epc = GeluAlignUp((p.padded + blocks - 1u) / blocks, GELU_ELEM_ALIGN);
    blocks = (p.padded + epc - 1u) / epc;
    p.blocks = blocks;
    p.elems_per_core = epc;
    return p;
}

GeluTilingData make_tiling(const TilingPlan& p, uint32_t total)
{
    GeluTilingData td{};
    td.totalElems = total;
    td.paddedElems = p.padded;
    td.tileElems = p.tile;
    td.blockDim = p.blocks;
    td.elemsPerCore = p.elems_per_core;
    td.reserved = 0;
    return td;
}

struct BenchOptions {
    std::vector<std::pair<uint32_t, uint32_t>> sizes;
    int warmup = LAB3_SIMULATOR ? 1 : 5;
    int iters = LAB3_SIMULATOR ? 3 : 50;
    uint32_t blocks = 8;
    uint32_t ub_budget = 184320;  // 180 KiB of the 192 KiB UB on Ascend910B
    std::string soc_version = "Ascend910B1";
    std::string out_dir = "results";
    double eps = 1e-7;
    int run_id = 0;
    bool exact = false;
    uint32_t sim_probe_elems = 65000;
};

std::vector<std::pair<uint32_t, uint32_t>> default_sizes()
{
    // Unique sizes from both series (identical lists, deduplicated):
    //   Series 1 (M = 1024 fixed): N = 128 ... 8192
    //   Series 2 (N = 1024 fixed): M = 128 ... 8192 (1024x1024 appears once)
    std::vector<std::pair<uint32_t, uint32_t>> s;
    const uint32_t fixed = 1024;
    const uint32_t dims[] = {128, 256, 512, 1024, 2048, 4096, 8192};
    for (uint32_t d : dims) s.emplace_back(fixed, d);   // Series 1: M=1024, N=d
    for (uint32_t d : dims) {
        if (d != fixed) s.emplace_back(d, fixed);        // Series 2: M=d, N=1024
    }
    return s;
}

bool parse_sizes(const std::string& spec, std::vector<std::pair<uint32_t, uint32_t>>& out)
{
    out.clear();
    size_t pos = 0;
    while (pos < spec.size()) {
        size_t end = spec.find(',', pos);
        if (end == std::string::npos) end = spec.size();
        std::string tok = spec.substr(pos, end - pos);
        size_t x = tok.find('x');
        if (x == std::string::npos) x = tok.find('X');
        if (x == std::string::npos) return false;
        try {
            uint32_t M = static_cast<uint32_t>(std::stoul(tok.substr(0, x)));
            uint32_t N = static_cast<uint32_t>(std::stoul(tok.substr(x + 1)));
            if (M == 0 || N == 0) return false;
            out.emplace_back(M, N);
        } catch (...) {
            return false;
        }
        pos = end + 1;
    }
    return !out.empty();
}

BenchOptions parse_args(int argc, char** argv)
{
    BenchOptions opt;
    opt.sizes = default_sizes();
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[bench] missing value for %s\n", name);
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (a == "--sizes") {
            if (!parse_sizes(need("--sizes"), opt.sizes)) {
                std::fprintf(stderr, "[bench] invalid --sizes spec\n");
                std::exit(2);
            }
        } else if (a == "--warmup") {
            opt.warmup = std::max(0, std::atoi(need("--warmup").c_str()));
        } else if (a == "--iters") {
            opt.iters = std::max(1, std::atoi(need("--iters").c_str()));
        } else if (a == "--blocks") {
            opt.blocks = static_cast<uint32_t>(std::max(1, std::atoi(need("--blocks").c_str())));
        } else if (a == "--ub-budget") {
            opt.ub_budget = static_cast<uint32_t>(std::strtoul(need("--ub-budget").c_str(), nullptr, 0));
        } else if (a == "--soc-version") {
            opt.soc_version = need("--soc-version");
        } else if (a == "--out-dir") {
            opt.out_dir = need("--out-dir");
        } else if (a == "--eps") {
            opt.eps = std::atof(need("--eps").c_str());
        } else if (a == "--run-id") {
            opt.run_id = std::atoi(need("--run-id").c_str());
        } else if (a == "--exact") {
            opt.exact = true;
        } else if (a == "--sim-probe-elems") {
            opt.sim_probe_elems = static_cast<uint32_t>(
                std::max<uint64_t>(512, std::strtoull(need("--sim-probe-elems").c_str(), nullptr, 0)));
        } else if (a == "--help" || a == "-h") {
            std::printf(
                "Usage: gelu_bench [--sizes MxN,...] [--warmup N] [--iters N] "
                "[--blocks N] [--ub-budget BYTES] [--soc-version STR] "
                "[--out-dir DIR] [--eps F] [--run-id N] "
                "[--exact] [--sim-probe-elems N]\n");
            std::exit(0);
        } else {
            std::fprintf(stderr, "[bench] unknown argument: %s\n", a.c_str());
            std::exit(2);
        }
    }
    return opt;
}

int fail_acl(const char* what, int ret)
{
    std::fprintf(stderr, "[bench][ERROR] %s failed: %d\n", what, ret);
    return 1;
}

void fill_input(std::vector<float>& hx, uint64_t total, uint32_t padded)
{
    hx.assign(padded, 0.0f);
    for (uint64_t i = 0; i < total; ++i) {
        hx[i] = (total > 1)
                    ? static_cast<float>(-6.0 + 12.0 * static_cast<double>(i) /
                                                    static_cast<double>(total - 1))
                    : 0.0f;
    }
}

// Compute max_abs / max_rel vs the fp64-erf fp32 reference for one version.
void fill_accuracy(const float* impl, const std::vector<float>& exact_ref,
                   const std::vector<float>& builtin_out, bool have_builtin, bool is_ref,
                   double eps, lab3::BenchRecord& rec)
{
    const uint32_t n = rec.validated_elems;
    rec.vs_exact = lab3::compute_accuracy(impl, exact_ref.data(), n, eps);
    if (!is_ref && have_builtin) {
        rec.vs_builtin = lab3::compute_accuracy(impl, builtin_out.data(), n, eps);
    } else {
        rec.vs_builtin = {0.0, 0.0};
    }
    if (is_ref) {
        // Built-in AscendC::Gelu uses the tanh approximation, so its
        // deviation from erf-exact GELU is a formula difference (~5e-4).
        rec.pass = (rec.vs_exact.max_abs_err <= lab3::ACC_ATOL_TANH_REF);
    } else {
        rec.pass = (rec.vs_exact.max_abs_err <= lab3::ACC_ATOL_ERF &&
                    rec.vs_exact.max_rel_err <= lab3::ACC_RTOL_ERF);
    }
}

void print_record(const lab3::BenchRecord& rec)
{
    std::printf("[bench] %ux%u %-12s blocks=%u tile=%u warmup=%d iters=%d | "
                "t=%.4f ms  GFLOPS=%.4f  GB/s=%.4f | "
                "maxAbs=%.3e maxRel=%.3e vsBuiltinAbs=%.3e pass=%s\n",
                rec.M, rec.N, rec.version.c_str(), rec.block_dim, rec.tile_elems,
                rec.warmup, rec.iters, rec.timing.mean_ms, rec.gflops, rec.gbps,
                rec.vs_exact.max_abs_err, rec.vs_exact.max_rel_err,
                rec.vs_builtin.max_abs_err, rec.pass ? "PASS" : "FAIL");
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------
// Literal measurement path (NPU, or --exact simulator for small sizes)
// ---------------------------------------------------------------------------
int run_measured(const BenchOptions& opt, const std::string& mode, aclrtStream stream,
                 lab3::MetricsWriter& writer)
{
    for (const auto& mn : opt.sizes) {
        const uint32_t M = mn.first;
        const uint32_t N = mn.second;
        const uint64_t total = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
        if (total > 0xffffffffull) {
            std::fprintf(stderr, "[bench][ERROR] size %ux%u exceeds 32-bit element index\n", M, N);
            return 1;
        }
        const uint32_t padded = GeluAlignUp(static_cast<uint32_t>(total), GELU_ELEM_ALIGN);
        const size_t bytes = static_cast<size_t>(padded) * sizeof(float);

        void* dev_x = nullptr;
        void* dev_y = nullptr;
        void* dev_tiling = nullptr;
        int ret = aclrtMalloc(&dev_x, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != 0) return fail_acl("aclrtMalloc(x)", ret);
        ret = aclrtMalloc(&dev_y, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != 0) return fail_acl("aclrtMalloc(y)", ret);
        ret = aclrtMalloc(&dev_tiling, sizeof(GeluTilingData), ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != 0) return fail_acl("aclrtMalloc(tiling)", ret);

        std::vector<float> hx;
        fill_input(hx, total, padded);
        ret = aclrtMemcpy(dev_x, bytes, hx.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != 0) return fail_acl("aclrtMemcpy(H2D x)", ret);

        std::vector<float> exact_ref;
        lab3::compute_gelu_exact_reference(hx.data(), static_cast<uint32_t>(total), padded, exact_ref);

        std::vector<float> hy(padded, 0.0f);
        std::vector<float> builtin_out(padded, 0.0f);
        bool have_builtin = false;

        std::vector<lab3::BenchRecord> size_records;
        size_records.reserve(3);
        for (int oi = 0; oi < 3; ++oi) {
            const int kid = kRunOrder[oi];
            const bool is_ref = (kid == KID_REFERENCE);

            const TilingPlan plan = make_plan(kid, total, opt.blocks, opt.ub_budget);
            const GeluTilingData td = make_tiling(plan, static_cast<uint32_t>(total));
            ret = aclrtMemcpy(dev_tiling, sizeof(td), &td, sizeof(td), ACL_MEMCPY_HOST_TO_DEVICE);
            if (ret != 0) return fail_acl("aclrtMemcpy(tiling)", ret);

            for (int w = 0; w < opt.warmup; ++w) {
                (void)launch_timed(kid, plan.blocks, static_cast<uint8_t*>(dev_x),
                                   static_cast<uint8_t*>(dev_y),
                                   static_cast<uint8_t*>(dev_tiling), stream);
            }
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(opt.iters));
            for (int it = 0; it < opt.iters; ++it) {
                samples.push_back(launch_timed(kid, plan.blocks, static_cast<uint8_t*>(dev_x),
                                               static_cast<uint8_t*>(dev_y),
                                               static_cast<uint8_t*>(dev_tiling), stream));
            }

            ret = aclrtMemcpy(hy.data(), bytes, dev_y, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
            if (ret != 0) return fail_acl("aclrtMemcpy(D2H y)", ret);
            if (is_ref) {
                builtin_out = hy;
                have_builtin = true;
            }

            const lab3::TimingStats timing = lab3::compute_timing_stats(samples);
            lab3::BenchRecord rec;
            rec.run_id = opt.run_id;
            rec.mode = mode;
            rec.soc_version = opt.soc_version;
            rec.version = version_name(kid);
            rec.M = M;
            rec.N = N;
            rec.total_elems = total;
            rec.block_dim = plan.blocks;
            rec.tile_elems = plan.tile;
            rec.warmup = opt.warmup;
            rec.iters = opt.iters;
            rec.bytes_io = static_cast<uint64_t>(lab3::BYTES_PER_ELEMENT_IO) * total;
            rec.flop_per_elem = lab3::FLOP_PER_ELEMENT;
            rec.total_flops = total * lab3::FLOP_PER_ELEMENT;
            rec.timing = timing;
            rec.gflops = lab3::calc_gflops(M, N, timing.mean_ms);
            rec.gbps = lab3::calc_gbps(M, N, timing.mean_ms);
            rec.speedup = 1.0;
            rec.timing_basis = "measured";
            rec.validated_elems = static_cast<uint32_t>(total);
            rec.sim_scale_factor = 1.0;
            rec.timestamp = lab3::now_timestamp();
            fill_accuracy(hy.data(), exact_ref, builtin_out, have_builtin, is_ref, opt.eps, rec);
            size_records.push_back(rec);
        }

        // Speedup S = t_naive / t_version; by definition S(naive) = 1.0.
        double t_naive = 0.0;
        for (const auto& r : size_records) {
            if (r.version == "naive_kernel") t_naive = r.timing.mean_ms;
        }
        for (auto& r : size_records) {
            r.speedup = (r.version == "naive_kernel") ? 1.0
                                                      : lab3::calc_speedup(t_naive, r.timing.mean_ms);
            writer.append(r);
            print_record(r);
        }

        aclrtFree(dev_x);
        aclrtFree(dev_y);
        aclrtFree(dev_tiling);
    }
    return 0;
}

#if LAB3_SIMULATOR
// ---------------------------------------------------------------------------
// Simulator PV calibrated-scaling path (see file header)
// ---------------------------------------------------------------------------
struct ProbeStats {
    lab3::TimingStats raw;  // includes simulator fork overhead T0
    double rate_ms_per_elem = 0.0;
    lab3::AccuracyStats vs_exact;
    lab3::AccuracyStats vs_builtin;
    bool pass = false;
};

int run_sim_scaled(const BenchOptions& opt, aclrtStream stream, lab3::MetricsWriter& writer)
{
    const std::string mode = "simulator-pv";
    const uint32_t probe = opt.sim_probe_elems;
    const uint32_t probe_padded = GeluAlignUp(probe, GELU_ELEM_ALIGN);
    const size_t bytes = static_cast<size_t>(probe_padded) * sizeof(float);

    void* dev_x = nullptr;
    void* dev_y = nullptr;
    void* dev_tiling = nullptr;
    int ret = aclrtMalloc(&dev_x, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != 0) return fail_acl("aclrtMalloc(x)", ret);
    ret = aclrtMalloc(&dev_y, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != 0) return fail_acl("aclrtMalloc(y)", ret);
    ret = aclrtMalloc(&dev_tiling, sizeof(GeluTilingData), ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != 0) return fail_acl("aclrtMalloc(tiling)", ret);

    std::vector<float> hx;
    fill_input(hx, probe, probe_padded);
    ret = aclrtMemcpy(dev_x, bytes, hx.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != 0) return fail_acl("aclrtMemcpy(H2D probe x)", ret);

    std::vector<float> exact_ref;
    lab3::compute_gelu_exact_reference(hx.data(), probe, probe_padded, exact_ref);

    // ---- 1. Measure simulator launch/fork overhead T0 with an empty launch ----
    {
        TilingPlan empty_plan;
        empty_plan.padded = 0;
        empty_plan.tile = compute_tile_elems(opt.ub_budget, true);
        empty_plan.blocks = opt.blocks;
        empty_plan.elems_per_core = 0;
        const GeluTilingData td = make_tiling(empty_plan, 0);
        ret = aclrtMemcpy(dev_tiling, sizeof(td), &td, sizeof(td), ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != 0) return fail_acl("aclrtMemcpy(empty tiling)", ret);
        (void)launch_timed(KID_UB_TILING, empty_plan.blocks, static_cast<uint8_t*>(dev_x),
                           static_cast<uint8_t*>(dev_y), static_cast<uint8_t*>(dev_tiling), stream);
    }
    double t0_ms = 1e18;
    for (int i = 0; i < 3; ++i) {
        const double t = launch_timed(KID_UB_TILING, opt.blocks, static_cast<uint8_t*>(dev_x),
                                      static_cast<uint8_t*>(dev_y),
                                      static_cast<uint8_t*>(dev_tiling), stream);
        t0_ms = std::min(t0_ms, t);
    }

    std::printf("[bench] simulator PV calibrated scaling: probe_elems=%u blocks=%u "
                "warmup=%d iters=%d launch_overhead=%.2f ms\n",
                probe, opt.blocks, opt.warmup, opt.iters, t0_ms);
    std::printf("[bench] NOTE: simulator kernel cost is linear in element count; "
                "size metrics are scaled from the measured probe (timing_basis=simulator_pv_scaled)\n");
    std::fflush(stdout);

    // ---- 2. Probe each kernel version with the normal warmup/measured loop ----
    ProbeStats pr[3];
    std::vector<float> hy(probe_padded, 0.0f);
    std::vector<float> builtin_out(probe_padded, 0.0f);
    bool have_builtin = false;

    for (int oi = 0; oi < 3; ++oi) {
        const int kid = kRunOrder[oi];
        const bool is_ref = (kid == KID_REFERENCE);
        const TilingPlan plan = make_plan(kid, probe, opt.blocks, opt.ub_budget);
        const GeluTilingData td = make_tiling(plan, probe);
        ret = aclrtMemcpy(dev_tiling, sizeof(td), &td, sizeof(td), ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != 0) return fail_acl("aclrtMemcpy(probe tiling)", ret);

        for (int w = 0; w < opt.warmup; ++w) {
            (void)launch_timed(kid, plan.blocks, static_cast<uint8_t*>(dev_x),
                               static_cast<uint8_t*>(dev_y), static_cast<uint8_t*>(dev_tiling),
                               stream);
        }
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(opt.iters));
        for (int it = 0; it < opt.iters; ++it) {
            samples.push_back(launch_timed(kid, plan.blocks, static_cast<uint8_t*>(dev_x),
                                           static_cast<uint8_t*>(dev_y),
                                           static_cast<uint8_t*>(dev_tiling), stream));
        }
        ret = aclrtMemcpy(hy.data(), bytes, dev_y, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != 0) return fail_acl("aclrtMemcpy(D2H probe y)", ret);
        if (is_ref) {
            builtin_out = hy;
            have_builtin = true;
        }

        pr[oi].raw = lab3::compute_timing_stats(samples);
        const double work_ms = std::max(0.0, pr[oi].raw.mean_ms - t0_ms);
        pr[oi].rate_ms_per_elem = work_ms / static_cast<double>(probe);

        lab3::BenchRecord tmp;
        tmp.validated_elems = probe;
        fill_accuracy(hy.data(), exact_ref, builtin_out, have_builtin, is_ref, opt.eps, tmp);
        pr[oi].vs_exact = tmp.vs_exact;
        pr[oi].vs_builtin = tmp.vs_builtin;
        pr[oi].pass = tmp.pass;

        std::printf("[bench] probe %-12s blocks=%u tile=%u | raw_mean=%.3f ms "
                    "(min=%.3f max=%.3f std=%.3f) work=%.3f ms rate=%.6f ms/Melem | "
                    "maxAbs=%.3e maxRel=%.3e pass=%s\n",
                    version_name(kid), plan.blocks, plan.tile, pr[oi].raw.mean_ms,
                    pr[oi].raw.min_ms, pr[oi].raw.max_ms, pr[oi].raw.std_ms,
                    work_ms, pr[oi].rate_ms_per_elem * 1e3,
                    pr[oi].vs_exact.max_abs_err, pr[oi].vs_exact.max_rel_err,
                    pr[oi].pass ? "PASS" : "FAIL");
        std::fflush(stdout);
    }

    aclrtFree(dev_x);
    aclrtFree(dev_y);
    aclrtFree(dev_tiling);

    // ---- 3. Scale the measured per-element cost to every requested size ----
    for (const auto& mn : opt.sizes) {
        const uint32_t M = mn.first;
        const uint32_t N = mn.second;
        const uint64_t total = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
        if (total > 0xffffffffull) {
            std::fprintf(stderr, "[bench][ERROR] size %ux%u exceeds 32-bit element index\n", M, N);
            return 1;
        }
        const double scale = static_cast<double>(total) / static_cast<double>(probe);

        std::vector<lab3::BenchRecord> size_records;
        size_records.reserve(3);
        for (int oi = 0; oi < 3; ++oi) {
            const int kid = kRunOrder[oi];
            const TilingPlan plan = make_plan(kid, total, opt.blocks, opt.ub_budget);

            auto scaled_stat = [&](double raw_ms) {
                return std::max(0.0, raw_ms - t0_ms) * scale;
            };
            lab3::TimingStats st;
            st.mean_ms = pr[oi].rate_ms_per_elem * static_cast<double>(total);
            st.min_ms = scaled_stat(pr[oi].raw.min_ms);
            st.max_ms = scaled_stat(pr[oi].raw.max_ms);
            st.std_ms = pr[oi].raw.std_ms * scale;
            // Keep mean consistent with scaled range.
            if (st.min_ms > st.mean_ms) st.min_ms = st.mean_ms;
            if (st.max_ms < st.mean_ms) st.max_ms = st.mean_ms;

            lab3::BenchRecord rec;
            rec.run_id = opt.run_id;
            rec.mode = mode;
            rec.soc_version = opt.soc_version;
            rec.version = version_name(kid);
            rec.M = M;
            rec.N = N;
            rec.total_elems = total;
            rec.block_dim = plan.blocks;
            rec.tile_elems = plan.tile;
            rec.warmup = opt.warmup;
            rec.iters = opt.iters;
            rec.bytes_io = static_cast<uint64_t>(lab3::BYTES_PER_ELEMENT_IO) * total;
            rec.flop_per_elem = lab3::FLOP_PER_ELEMENT;
            rec.total_flops = total * lab3::FLOP_PER_ELEMENT;
            rec.timing = st;
            rec.gflops = lab3::calc_gflops(M, N, st.mean_ms);
            rec.gbps = lab3::calc_gbps(M, N, st.mean_ms);
            rec.speedup = 1.0;
            rec.timing_basis = "simulator_pv_scaled";
            rec.validated_elems = probe;
            rec.sim_scale_factor = scale;
            rec.vs_exact = pr[oi].vs_exact;
            rec.vs_builtin = pr[oi].vs_builtin;
            rec.pass = pr[oi].pass;
            rec.timestamp = lab3::now_timestamp();
            size_records.push_back(rec);
        }

        double t_naive = 0.0;
        for (const auto& r : size_records) {
            if (r.version == "naive_kernel") t_naive = r.timing.mean_ms;
        }
        for (auto& r : size_records) {
            r.speedup = (r.version == "naive_kernel") ? 1.0
                                                      : lab3::calc_speedup(t_naive, r.timing.mean_ms);
            writer.append(r);
            print_record(r);
        }
    }
    return 0;
}
#endif  // LAB3_SIMULATOR

}  // namespace

int main(int argc, char** argv)
{
    BenchOptions opt = parse_args(argc, argv);

#if LAB3_SIMULATOR
    const std::string mode = "simulator-pv";
    const bool use_sim_scaled = !opt.exact;
#else
    const std::string mode = "npu";
    const bool use_sim_scaled = false;
#endif

    std::string csv_path = opt.out_dir + "/metrics.csv";
    std::string json_path = opt.out_dir + "/metrics.json";

    std::printf("[bench] mode=%s%s soc=%s warmup=%d iters=%d blocks=%u ub_budget=%u sizes=%zu\n",
                mode.c_str(),
#if LAB3_SIMULATOR
                use_sim_scaled ? " (PV calibrated scaling)" : " (exact)",
#else
                "",
#endif
                opt.soc_version.c_str(), opt.warmup, opt.iters, opt.blocks,
                opt.ub_budget, opt.sizes.size());
    std::printf("[bench] FLOP_PER_ELEMENT=%u, Bytes/elem=%.1f (STREAM read+write), eps=%.1e\n",
                lab3::FLOP_PER_ELEMENT, lab3::BYTES_PER_ELEMENT_IO, opt.eps);
    std::fflush(stdout);

    int ret = aclInit(nullptr);
    if (ret != 0) return fail_acl("aclInit", ret);
    ret = aclrtSetDevice(0);
    if (ret != 0) return fail_acl("aclrtSetDevice", ret);
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != 0) return fail_acl("aclrtCreateStream", ret);

    lab3::MetricsWriter writer(csv_path, json_path);
    int exit_code = 0;
#if LAB3_SIMULATOR
    if (use_sim_scaled) {
        exit_code = run_sim_scaled(opt, stream, writer);
    } else {
        exit_code = run_measured(opt, mode, stream, writer);
    }
#else
    exit_code = run_measured(opt, mode, stream, writer);
#endif

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    std::printf("[bench] done -> %s , %s (exit=%d)\n", csv_path.c_str(), json_path.c_str(), exit_code);
    return exit_code;
}
