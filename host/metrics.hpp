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

constexpr uint32_t FLOP_PER_ELEMENT = 21;
constexpr double BYTES_PER_ELEMENT_IO = 2.0 * sizeof(float);

constexpr double EPS_REL_DENOM      = 1e-7;
constexpr double ACC_ATOL_ERF       = 1e-5;
constexpr double ACC_RTOL_ERF       = 1e-2;
constexpr double ACC_ATOL_TANH_REF  = 1e-3;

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
    std::string mode;
    std::string soc_version;
    std::string version;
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
    double speedup = 1.0;
    std::string timing_basis = "measured";
    uint32_t validated_elems = 0;
    double sim_scale_factor = 1.0;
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

class MetricsWriter {
public:
    MetricsWriter(const std::string& csv_path, const std::string& json_path)
        : csv_path_(csv_path), json_path_(json_path)
    {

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

}

#endif
