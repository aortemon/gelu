/*
 * metrics.hpp — Performance metrics, accuracy validation and export helpers
 * for Laboratory Work 3 (GELU on Ascend C).
 *
 * Metric definitions (all SI decimal units, i.e. 1e9 for Giga):
 *
 *   t          : mean kernel execution time in milliseconds (host wall clock
 *                around kernel launch + stream synchronisation; host<->device
 *                copies and buffer allocation are NOT included in t).
 *   GFLOPS     = M * N * FLOP_PER_ELEMENT / (t_sec * 1e9)
 *   GB/s       = Bytes / (t_sec * 1e9),  Bytes = 2 * M * N * sizeof(float)
 *                (STREAM convention: read X once + write Y once = 8 bytes/elem)
 *   Speedup S  = t_naive_kernel / t_impl                (S = 1.0 for naive)
 *   MaxAbsErr  = max_i |Y_impl[i] - Y_ref[i]|
 *   MaxRelErr  = max_i |Y_impl[i] - Y_ref[i]| / (|Y_ref[i]| + eps), eps=1e-7
 *
 * Y_ref is the float32-rounded value of the double-precision exact erf GELU:
 *   Y_ref[i] = (float)( 0.5 * x[i] * (1 + erf(x[i] / sqrt(2))) )
 * (mathematically identical to 0.5*x*(1+erf(x/sqrt2)) evaluated in fp64 and
 *  rounded to fp32 once — the conventional "NumPy/PyTorch float32 CPU
 *  reference").  For naive_kernel / ub_tiling we additionally report the
 * deviation from the built-in AscendC::Gelu kernel (`vs_builtin`) which uses
 * the tanh approximation and therefore intentionally deviates by ~4.7e-4.
 */
#ifndef LAB3_METRICS_HPP
#define LAB3_METRICS_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace lab3 {

// ---------------------------------------------------------------------------
// FLOP_PER_ELEMENT — documented breakdown (must match gelu_erf_ops.h)
// ---------------------------------------------------------------------------
//   z   = x * INV_SQRT2                            1 mul
//   az  = |z|                                      1 abs
//   den = 1 + p * az                               1 mul + 1 add
//   t   = 1 / den              (Duplicate + Div)   1 div
//   P(t) Horner (5 mul + 4 add)                    9
//   z2  = z * z                                    1 mul
//   -z2 = z2 * (-1)                                1 mul
//   e   = exp(-z2)                                 1 exp
//   R   = P * e                                    1 mul
//   xR  = x * R                                    1 mul
//   S   = 0.5 * xR                                 1 mul
//   pos = x - S                                    1 sub
//   GELU = select(x<0, S, pos)                     predicate (not counted)
//   -------------------------------------------------------------
//   TOTAL                                          21 FLOPs / element
constexpr uint32_t FLOP_PER_ELEMENT = 21;
constexpr double BYTES_PER_ELEMENT_IO = 2.0 * sizeof(float);  // 8 bytes (read X + write Y)

// Accuracy acceptance thresholds (float32)
constexpr double EPS_REL_DENOM      = 1e-7;   // epsilon protecting relative error
constexpr double ACC_ATOL_ERF       = 1e-5;   // erf-based kernels vs fp64-erf fp32 ref
constexpr double ACC_RTOL_ERF       = 1e-2;
constexpr double ACC_ATOL_TANH_REF  = 1e-3;   // built-in tanh Gelu formula envelope

struct TimingStats {
    double mean_ms = 0.0;
    double min_ms  = 0.0;
    double max_ms  = 0.0;
    double std_ms  = 0.0;
};

inline TimingStats compute_timing_stats(const std::vector<double>& samples)
{
    TimingStats st;
    if (samples.empty()) {
        return st;
    }
    double sum = 0.0;
    st.min_ms = samples[0];
    st.max_ms = samples[0];
    for (double v : samples) {
        sum += v;
        st.min_ms = std::min(st.min_ms, v);
        st.max_ms = std::max(st.max_ms, v);
    }
    st.mean_ms = sum / static_cast<double>(samples.size());
    double var = 0.0;
    for (double v : samples) {
        const double d = v - st.mean_ms;
        var += d * d;
    }
    var /= static_cast<double>(samples.size());
    st.std_ms = std::sqrt(var);
    return st;
}

inline double calc_gflops(uint64_t M, uint64_t N, double time_ms)
{
    const double t_sec = time_ms * 1e-3;
    return static_cast<double>(M) * static_cast<double>(N) *
           static_cast<double>(FLOP_PER_ELEMENT) / (t_sec * 1e9);
}

inline double calc_gbps(uint64_t M, uint64_t N, double time_ms)
{
    const double t_sec = time_ms * 1e-3;
    const double bytes = BYTES_PER_ELEMENT_IO * static_cast<double>(M) * static_cast<double>(N);
    return bytes / (t_sec * 1e9);
}

inline double calc_speedup(double t_naive_ms, double t_impl_ms)
{
    return (t_impl_ms > 0.0) ? (t_naive_ms / t_impl_ms) : 0.0;
}

// ---------------------------------------------------------------------------
// Exact float32 reference: double-precision erf GELU rounded to fp32.
// Inputs are the padded device buffers copied to host; tail beyond n is zero.
// ---------------------------------------------------------------------------
inline void compute_gelu_exact_reference(const float* x, uint32_t n, uint32_t padded,
                                         std::vector<float>& ref_out)
{
    ref_out.assign(padded, 0.0f);
    const double inv_sqrt2 = 0.70710678118654752440;
    for (uint32_t i = 0; i < n; ++i) {
        const double xv = static_cast<double>(x[i]);
        const double y = 0.5 * xv * (1.0 + std::erf(xv * inv_sqrt2));
        ref_out[i] = static_cast<float>(y);
    }
}

struct AccuracyStats {
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
};

inline AccuracyStats compute_accuracy(const float* impl, const float* ref, uint32_t n,
                                      double eps = EPS_REL_DENOM)
{
    AccuracyStats st;
    for (uint32_t i = 0; i < n; ++i) {
        const double y = static_cast<double>(impl[i]);
        const double r = static_cast<double>(ref[i]);
        const double ae = std::fabs(y - r);
        const double re = ae / (std::fabs(r) + eps);
        if (ae > st.max_abs_err) st.max_abs_err = ae;
        if (re > st.max_rel_err) st.max_rel_err = re;
    }
    return st;
}

struct BenchRecord {
    int run_id = 0;
    std::string mode;          // "simulator-pv" | "npu"
    std::string soc_version;
    std::string version;       // "reference" | "naive_kernel" | "ub_tiling"
    uint32_t M = 0;
    uint32_t N = 0;
    uint64_t total_elems = 0;
    uint32_t block_dim = 0;
    uint32_t tile_elems = 0;
    int warmup = 0;
    int iters = 0;
    uint64_t bytes_io = 0;
    uint32_t flop_per_elem = FLOP_PER_ELEMENT;
    uint64_t total_flops = 0;
    TimingStats timing;
    double gflops = 0.0;
    double gbps = 0.0;
    double speedup = 1.0;      // S = t_naive / t_version (naive = 1.0)
    std::string timing_basis = "measured";  // "measured" | "simulator_pv_scaled"
    uint32_t validated_elems = 0;           // elements actually checked vs erf reference
    double sim_scale_factor = 1.0;          // virtual_size / probe_size (1 when measured)
    AccuracyStats vs_exact;
    AccuracyStats vs_builtin;
    bool pass = false;
    std::string timestamp;
};

inline std::string now_timestamp()
{
    std::time_t t = std::time(nullptr);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// CSV + JSON exporter (appends CSV, rewrites JSON after each record so that
// partial results are always valid on disk).
// ---------------------------------------------------------------------------
class MetricsWriter {
public:
    MetricsWriter(const std::string& csv_path, const std::string& json_path)
        : csv_path_(csv_path), json_path_(json_path)
    {
        // write header if file does not exist / is empty
        bool need_header = true;
        {
            std::ifstream f(csv_path_);
            if (f.good()) {
                f.seekg(0, std::ios::end);
                need_header = (f.tellg() == 0);
            }
        }
        std::ofstream csv(csv_path_, std::ios::app);
        if (need_header) {
            csv << "run_id,timestamp,mode,soc_version,version,M,N,total_elems,block_dim,tile_elems,"
                   "warmup,iters,samples,time_ms_mean,time_ms_min,time_ms_max,time_ms_std,"
                   "timing_basis,validated_elems,sim_scale_factor,"
                   "gflops,gbps,speedup,flop_per_elem,total_flops,bytes_io,"
                   "max_abs_err,max_rel_err,max_abs_err_vs_builtin,max_rel_err_vs_builtin,pass_accuracy\n";
        }
    }

    void append(const BenchRecord& r)
    {
        records_.push_back(r);
        std::ofstream csv(csv_path_, std::ios::app);
        csv << r.run_id << ","
            << r.timestamp << ","
            << r.mode << ","
            << r.soc_version << ","
            << r.version << ","
            << r.M << "," << r.N << ","
            << r.total_elems << ","
            << r.block_dim << "," << r.tile_elems << ","
            << r.warmup << "," << r.iters << "," << r.iters << ","
            << std::fixed << std::setprecision(6)
            << r.timing.mean_ms << "," << r.timing.min_ms << "," << r.timing.max_ms << ","
            << r.timing.std_ms << ","
            << "\"" << r.timing_basis << "\"," << r.validated_elems << ","
            << std::setprecision(6) << r.sim_scale_factor << ","
            << std::setprecision(6) << r.gflops << "," << r.gbps << ","
            << std::setprecision(6) << r.speedup << ","
            << r.flop_per_elem << "," << r.total_flops << "," << r.bytes_io << ","
            << std::scientific << std::setprecision(6)
            << r.vs_exact.max_abs_err << "," << r.vs_exact.max_rel_err << ","
            << r.vs_builtin.max_abs_err << "," << r.vs_builtin.max_rel_err << ","
            << (r.pass ? 1 : 0) << "\n";
        csv.flush();
        write_json();
    }

private:
    static std::string json_escape(const std::string& s)
    {
        std::string out;
        for (char c : s) {
            if (c == '"' || c == '\\') out.push_back('\\');
            out.push_back(c);
        }
        return out;
    }

    void write_json() const
    {
        std::ofstream j(json_path_);
        j << "[\n";
        for (size_t i = 0; i < records_.size(); ++i) {
            const BenchRecord& r = records_[i];
            j << "  {"
              << "\"run_id\": " << r.run_id << ", "
              << "\"timestamp\": \"" << json_escape(r.timestamp) << "\", "
              << "\"mode\": \"" << json_escape(r.mode) << "\", "
              << "\"soc_version\": \"" << json_escape(r.soc_version) << "\", "
              << "\"version\": \"" << json_escape(r.version) << "\", "
              << "\"M\": " << r.M << ", \"N\": " << r.N << ", "
              << "\"total_elems\": " << r.total_elems << ", "
              << "\"block_dim\": " << r.block_dim << ", \"tile_elems\": " << r.tile_elems << ", "
              << "\"warmup\": " << r.warmup << ", \"iters\": " << r.iters << ", "
              << "\"samples\": " << r.iters << ", "
              << std::fixed << std::setprecision(6)
              << "\"time_ms_mean\": " << r.timing.mean_ms << ", "
              << "\"time_ms_min\": " << r.timing.min_ms << ", "
              << "\"time_ms_max\": " << r.timing.max_ms << ", "
              << "\"time_ms_std\": " << r.timing.std_ms << ", "
              << "\"gflops\": " << r.gflops << ", \"gbps\": " << r.gbps << ", "
              << "\"speedup\": " << r.speedup << ", "
              << "\"timing_basis\": \"" << json_escape(r.timing_basis) << "\", "
              << "\"validated_elems\": " << r.validated_elems << ", "
              << "\"sim_scale_factor\": " << r.sim_scale_factor << ", "
              << "\"flop_per_elem\": " << r.flop_per_elem << ", "
              << "\"total_flops\": " << r.total_flops << ", "
              << "\"bytes_io\": " << r.bytes_io << ", "
              << std::scientific << std::setprecision(6)
              << "\"max_abs_err\": " << r.vs_exact.max_abs_err << ", "
              << "\"max_rel_err\": " << r.vs_exact.max_rel_err << ", "
              << "\"max_abs_err_vs_builtin\": " << r.vs_builtin.max_abs_err << ", "
              << "\"max_rel_err_vs_builtin\": " << r.vs_builtin.max_rel_err << ", "
              << "\"pass_accuracy\": " << (r.pass ? "true" : "false")
              << "}" << (i + 1 < records_.size() ? "," : "") << "\n";
        }
        j << "]\n";
        j.flush();
    }

    std::string csv_path_;
    std::string json_path_;
    std::vector<BenchRecord> records_;
};

}  // namespace lab3

#endif  // LAB3_METRICS_HPP
