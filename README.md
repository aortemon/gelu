# Laboratory Work 3 — GELU on Ascend C (`lab3_gelu_ascendc`)

Implementation, validation, and benchmarking of
`GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))` in `float32` for Ascend C
(CANN 9.2.0, target `Ascend910B1` / `dav-c220`, AIV vector kernels).

## Project layout

```
lab3_gelu_ascendc/
├── CMakeLists.txt                  CPU-debug simulator (default) and real-NPU build modes
├── kernels/
│   ├── gelu_erf_ops.h              erf-based GELU from vector primitives (A&S 7.1.26)
│   ├── gelu_naive.cpp              naive_kernel: serial CopyIn -> Compute -> CopyOut
│   ├── gelu_ub_tiling.cpp          ub_tiling: UB tiling + TQue depth-2 double buffering
│   └── gelu_ref.cpp                reference: built-in AscendC::Gelu (cross-check only)
├── host/
│   ├── main.cpp                    benchmark driver (ACL, timing, validation, CSV/JSON)
│   ├── tiling_data.h               GeluTilingData shared host/kernel struct
│   └── metrics.hpp                 FLOP/byte model, accuracy, timing stats, CSV/JSON writer
├── scripts/
│   ├── run_benchmarks.sh           build -> benchmark -> env -> tables/plots
│   ├── collect_env.sh              writes results/env_info.txt
│   └── generate_report_assets.py   writes results/tables.md and results/plots/*.png (300 DPI)
└── results/
    ├── env_info.txt, metrics.csv, metrics.json, tables.md, benchmark.log
    └── plots/plot{1,2,3}_fixed{M,N}_{gflops,gbs,time}.png
```

## Kernels

| Version | Description |
|---|---|
| `reference` | Built-in `AscendC::Gelu` (CANN tanh/rational-exp approximation). Reference/orientation only; deviations from the exact erf formula are documented, not treated as kernel bugs. |
| `naive_kernel` | Own erf implementation using only basic vector primitives. Fixed 1024-float tile, single-buffered `TBuf` buffers, blocking copies and `PipeBarrier<PIPE_ALL>` between CopyIn/Compute/CopyOut. Baseline for speedup `S = 1`. |
| `ub_tiling` | Same erf math, but UB tiling with tile chosen from the UB budget (default 180 KiB → 7616 floats), `TQue<VECIN,2>` / `TQue<VECOUT,2>` depth-2 double buffering, and `AllocTensor/EnQue/DeQue/FreeTensor` pipelining. |

Neither `naive_kernel` nor `ub_tiling` calls `AscendC::Gelu` (or `AscendC::Erf`).

### erf / GELU math

Abramowitz & Stegun 7.1.26 in numerically stable erfc form:

```
z = x / sqrt(2),  a = |z|,  t = 1 / (1 + p*a)
P(t) = t * (a1 + t*(a2 + t*(a3 + t*(a4 + t*a5))))
R = P(t) * exp(-z^2)                       // R = erfc(a)
GELU(x) = (x < 0) ? 0.5*x*R : x - 0.5*x*R  // compare + select
```

Constants: `p = 0.3275911`, `a1 = 0.254829592`, `a2 = -0.284496736`,
`a3 = 1.421413741`, `a4 = -1.453152027`, `a5 = 1.061405429`.
Exact `Div` is used for `t` (Ascend `Reciprocal()` is only a ~12-bit estimate).
The erfc form avoids catastrophic cancellation in the negative tail and reaches
max absolute error `< 5e-7` vs fp64-erf GELU. `FLOP_PER_ELEMENT = 21`
(1 mul for `z`, 1 abs, mul+add for denominator, 1 div, 5 mul + 4 add Horner,
mul for `z^2`, mul for `-z^2`, 1 exp, mul for `R`, mul for `x*R`, mul for
`0.5*...`, 1 sub; compare/select and `Duplicate` are not counted). Details are
in `kernels/gelu_erf_ops.h` and `host/metrics.hpp`.

### Alignment and tails

Inputs are padded up to 8 floats (32 B) in device buffers. Per-block work is
split in 8-float-aligned chunks; kernels handle tile tails via `DataCopy` count
and vector chunks are evaluated in multiples of 64 floats with a final
64-lane chunk for the remaining tail (avoiding the simulator's 256-byte-count
`CompareScalar` restriction). Non-tile-multiple sizes such as 1000, 12345, and
65537 elements were validated.

## Build and run

```bash
# Full pipeline: build, benchmark, collect env, generate tables + plots
scripts/run_benchmarks.sh
```

- On an Ascend NPU machine (`/dev/davinci*` present), the script builds
  `-DRUN_MODE=npu`, compiles the kernels with CANN `ascendc_library()`/bisheng,
  launches them via `ACLRT_LAUNCH_KERNEL`, and measures literal full-size runs
  (`warmup=5`, `iters=50`, `timing_basis=measured`).
- On a machine without an NPU (such as the one used to generate the checked-in
  results), it builds `-DRUN_MODE=cpu` (CPU-debug / PV simulator with g++ and
  `ICPU_RUN_KF`) and runs the calibrated probe/scaling mode described below.

Manual CMake usage:

```bash
cmake -S . -B build -DRUN_MODE=cpu          # default, no NPU needed
cmake --build build -j
./build/gelu_bench --help                   # --sizes, --warmup, --iters, --blocks, --ub-budget, ...

cmake -S . -B build_npu -DRUN_MODE=npu -DSOC_VERSION=Ascend910B1
cmake --build build_npu -j
```

Useful environment overrides for `scripts/run_benchmarks.sh`:
`FORCE_MODE=auto|cpu|npu`, `SIZES=MxN,...`, `WARMUP`, `ITERS`,
`SIM_WARMUP`, `SIM_ITERS`, `SIM_PROBE_ELEMS`, `EXACT=1` (literal simulator run,
only practical for tiny custom sizes), `BLOCKS`, `UB_BUDGET`.

## Benchmark methodology and metrics

- Size list (13 unique sizes in one run):
  - Series 1, `M=1024` fixed: `1024x128`, `1024x256`, `1024x512`, `1024x1024`,
    `1024x2048`, `1024x4096`, `1024x8192`.
  - Series 2, `N=1024` fixed: `128x1024`, `256x1024`, `512x1024`,
    `1024x1024` (shared), `2048x1024`, `4096x1024`, `8192x1024`.
- Timing excludes allocation and H2D/D2H copies; warmup iterations run before
  timed iterations.
- `GFLOPS = M*N*FLOP_PER_ELEMENT / (t_sec*1e9)` with `FLOP_PER_ELEMENT = 21`.
- `GB/s = 8*M*N / (t_sec*1e9)` (STREAM: 4 B read X + 4 B write Y per element).
- `Speedup S = t_naive / t_version`; `S(naive_kernel) = 1.0`.
- Errors are measured against a host `double`-precision `erf` GELU rounded to
  `float32`: `max_abs = max|y - y_ref|`,
  `max_rel = max|y - y_ref|/(|y_ref| + 1e-7)`.
- Pass criteria: erf kernels `max_abs <= 1e-5` and `max_rel <= 1e-2`
  (the relative tail error near `x ≈ -5.2` where GELU ≈ -5e-7 is bounded in
  absolute terms to < 1e-9); built-in `reference` accepted at
  `max_abs <= 1e-3` because its tanh approximation differs from erf GELU by
  ~4.7e-4 by design.

## Simulator timing note (important)

The CANN CPU-debug PV simulator (`libpem_davinci`) runs a serial software
pipeline model costing ~10–30 µs of host wall time per element per kernel, so
literal full-size 50-iteration runs take days. When no NPU is available,
`gelu_bench` therefore uses calibrated probe scaling by default
(`timing_basis=simulator_pv_scaled`):

1. each real kernel binary runs on a 65000-element probe tensor (spanning
   `[-6, 6]`, non-tile-multiple tail, multiple tiles per block) with warmup and
   timed iterations;
2. empty-launch fork overhead `T0` is measured;
3. per-element cost `(probe_mean - T0) / probe_elems` is scaled linearly to
   each `(M, N)`; `metrics.csv` records `validated_elems=65000` and
   `sim_scale_factor = M*N/65000`;
4. accuracy is validated on all 65000 probe elements.

Consequently, the checked-in tables and plots reflect the simulator's PV
latency model (and are flat vs size by construction), **not real Ascend 910B
hardware performance**. Run `scripts/run_benchmarks.sh` on an NPU machine to
regenerate all artifacts with literal hardware measurements
(`timing_basis=measured`).

## Artifacts

`results/tables.md` contains Tables 1–4 (time ms, GFLOPS, GB/s, speedup) and
Table 5 (validation errors), rows = sizes, columns = versions. `results/plots/`
contains six 300-DPI plots:

- fixed `M=1024` (x-axis `N`): `plot1_fixedM_gflops.png`,
  `plot2_fixedM_gbs.png`, `plot3_fixedM_time.png`;
- fixed `N=1024` (x-axis `M`): `plot1_fixedN_gflops.png`,
  `plot2_fixedN_gbs.png`, `plot3_fixedN_time.png`.

Each plot includes all three versions as separate lines with grid, legend,
axis labels, and units. `results/env_info.txt` records the environment, build
configuration, NPU availability, and simulator timing note.
