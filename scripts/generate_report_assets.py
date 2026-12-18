#!/usr/bin/env python3
"""Generate report tables and plots for Laboratory Work 3 (GELU on Ascend C).

Input:
    results/metrics.csv  (produced by gelu_bench)

Outputs:
    results/tables.md               tables 1-4 + validation table
    results/plots/plot1_fixedM_gflops.png
    results/plots/plot2_fixedM_gbs.png
    results/plots/plot3_fixedM_time.png
    results/plots/plot1_fixedN_gflops.png
    results/plots/plot2_fixedN_gbs.png
    results/plots/plot3_fixedN_time.png

All plots are saved at 300 DPI with grid, legend, axis labels and units.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedFormatter, FixedLocator, FuncFormatter, NullLocator

VERSIONS = ["reference", "naive_kernel", "ub_tiling"]
VERSION_LABELS = {
    "reference": "reference (built-in AscendC::Gelu)",
    "naive_kernel": "naive_kernel",
    "ub_tiling": "ub_tiling",
}
VERSION_STYLES = {
    "reference": {"color": "#1f77b4", "marker": "o", "linestyle": "-", "linewidth": 1.8},
    "naive_kernel": {"color": "#d62728", "marker": "s", "linestyle": "--", "linewidth": 1.8},
    "ub_tiling": {"color": "#2ca02c", "marker": "^", "linestyle": "-.", "linewidth": 1.8},
}

DIMS = [128, 256, 512, 1024, 2048, 4096, 8192]


def canonical_sizes() -> list[tuple[int, int]]:
    """Unique benchmark sizes in report order (Series 1 then Series 2)."""
    out: list[tuple[int, int]] = []
    for d in DIMS:
        out.append((1024, d))
    for d in DIMS:
        if d != 1024:
            out.append((d, 1024))
    return out


def fmt_time(v: float) -> str:
    return f"{v:.3f}"


def fmt_metric(v: float) -> str:
    return f"{v:.6f}"


def fmt_speedup(v: float) -> str:
    return f"{v:.3f}"


def fmt_err(v: float) -> str:
    return f"{v:.3e}"


def md_table(headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> str:
    if aligns is None:
        aligns = ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(aligns) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def load_metrics(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"metrics CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"metrics CSV is empty: {csv_path}")

    required = {
        "run_id", "version", "M", "N", "total_elems", "time_ms_mean", "gflops", "gbps",
        "speedup", "max_abs_err", "max_rel_err", "pass_accuracy", "timing_basis",
        "warmup", "iters", "samples", "sim_scale_factor", "validated_elems",
        "flop_per_elem", "max_abs_err_vs_builtin", "mode", "soc_version",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"metrics CSV is missing columns: {missing}")

    # If the CSV contains several benchmark invocations appended together,
    # report only the latest run_id.
    df["run_id"] = pd.to_numeric(df["run_id"], errors="coerce").fillna(-1).astype(int)
    latest = int(df["run_id"].max())
    df = df[df["run_id"] == latest].copy()

    df["version"] = df["version"].astype(str)
    df["M"] = pd.to_numeric(df["M"]).astype(int)
    df["N"] = pd.to_numeric(df["N"]).astype(int)
    for col in [
        "total_elems", "time_ms_mean", "gflops", "gbps", "speedup",
        "max_abs_err", "max_rel_err", "max_abs_err_vs_builtin", "max_rel_err_vs_builtin",
        "pass_accuracy", "sim_scale_factor", "validated_elems", "flop_per_elem",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def ordered_sizes_in_df(df: pd.DataFrame) -> list[tuple[int, int]]:
    present = {(int(m), int(n)) for m, n in zip(df["M"], df["N"])}
    ordered = [s for s in canonical_sizes() if s in present]
    extra = sorted(present - set(ordered), key=lambda s: (s[0] * s[1], s[0], s[1]))
    return ordered + extra


def write_tables(df: pd.DataFrame, tables_path: Path) -> None:
    sizes = ordered_sizes_in_df(df)
    pivot: dict[tuple[int, int], dict[str, pd.Series]] = {}
    for (m, n), grp in df.groupby(["M", "N"], sort=False):
        pivot[(int(m), int(n))] = {str(r["version"]): r for _, r in grp.iterrows()}

    first = df.iloc[0]
    modes = sorted(df["mode"].dropna().astype(str).unique().tolist())
    bases = sorted(df["timing_basis"].dropna().astype(str).unique().tolist())
    socs = sorted(df["soc_version"].dropna().astype(str).unique().tolist())
    warmups = sorted(pd.to_numeric(df["warmup"], errors="coerce").dropna().astype(int).unique().tolist())
    iters = sorted(pd.to_numeric(df["iters"], errors="coerce").dropna().astype(int).unique().tolist())
    validated = sorted(pd.to_numeric(df["validated_elems"], errors="coerce").dropna().astype(int).unique().tolist())
    scales = pd.to_numeric(df["sim_scale_factor"], errors="coerce").dropna()
    sim_scaled = any("simulator" in b for b in bases)
    all_pass = bool((pd.to_numeric(df["pass_accuracy"], errors="coerce").fillna(0) > 0).all())
    n_pass = int((pd.to_numeric(df["pass_accuracy"], errors="coerce").fillna(0) > 0).sum())
    flop = int(first["flop_per_elem"]) if pd.notna(first["flop_per_elem"]) else 0

    lines: list[str] = []
    lines.append("# Laboratory Work 3 — GELU on Ascend C: Results Tables")
    lines.append("")
    lines.append("Generated automatically from `results/metrics.csv` by `scripts/generate_report_assets.py`.")
    lines.append("")
    lines.append(f"- Mode: `{', '.join(modes)}`")
    lines.append(f"- SoC / arch metadata: `{', '.join(socs)}`")
    lines.append(f"- Timing basis: `{', '.join(bases)}`")
    lines.append(f"- Run setup: warmup = {', '.join(map(str, warmups))}, timed iterations = {', '.join(map(str, iters))} "
                 f"(sample count = iterations)")
    lines.append(f"- Operation: `Y = GELU(X) = 0.5 * x * (1 + erf(x / sqrt(2)))`, input/output `float32`, row-major")
    lines.append(f"- Cost model constants: `FLOP_PER_ELEMENT = {flop}`, `BYTES_PER_ELEMENT_IO = 8` "
                 "(STREAM: 4 B read X + 4 B write Y)")
    lines.append("- Series 1: `M = 1024` fixed, `N = 128 ... 8192`; Series 2: `N = 1024` fixed, `M = 128 ... 8192` "
                 "(`1024 x 1024` is shared, so 13 unique sizes total)" if len(sizes) == 13
                 else "- Sizes: all unique `(M, N)` tested in this run are listed below")
    lines.append("")

    if sim_scaled:
        val_txt = ", ".join(map(str, validated)) if validated else "n/a"
        scale_txt = f"{scales.min():.3f} .. {scales.max():.3f}" if len(scales) else "n/a"
        lines.append("> **Important — simulator-scaled timing.** No Ascend NPU is available on this machine, "
                     "so kernels were executed on the CANN CPU-debug PV simulator. Full-size 50-iteration "
                     "simulator runs are infeasible (the software PV model needs ~10–30 µs host time per element), "
                     "so each kernel was run on a probe tensor of "
                     f"{val_txt} elements and its per-element PV cost (minus measured launch/fork overhead) "
                     "was scaled linearly to each `(M, N)` "
                     f"(scale factors {scale_txt}). The tables and plots therefore reflect the simulator's "
                     "PV latency model, **not** real Ascend 910B hardware performance. On an Ascend NPU, "
                     "`RUN_MODE=npu` runs the same kernels with literal full-size measurements "
                     "(`timing_basis=measured`).")
        lines.append("")

    # Table 1: time
    rows = []
    for m, n in sizes:
        r0 = pivot[(m, n)]
        cells = [f"{m} x {n}", f"{int(r0[VERSIONS[0]]['total_elems'])}"]
        for v in VERSIONS:
            cells.append(fmt_time(float(r0[v]["time_ms_mean"])) if v in r0 else "n/a")
        rows.append(cells)
    lines.append("## Table 1. Kernel time (ms)")
    lines.append("")
    lines.append("Mean kernel execution time over the timed iterations; allocation and H2D/D2H copies are excluded.")
    lines.append("")
    lines.append(md_table(["Size (M x N)", "Elements"] + VERSIONS, rows,
                          ["---", "---:", "---:", "---:", "---:"]))
    lines.append("")

    # Table 2: GFLOPS
    rows = []
    for m, n in sizes:
        r0 = pivot[(m, n)]
        cells = [f"{m} x {n}", f"{int(r0[VERSIONS[0]]['total_elems'])}"]
        for v in VERSIONS:
            cells.append(fmt_metric(float(r0[v]["gflops"])) if v in r0 else "n/a")
        rows.append(cells)
    lines.append("## Table 2. Throughput (GFLOPS)")
    lines.append("")
    lines.append("`GFLOPS = M * N * FLOP_PER_ELEMENT / (t_sec * 1e9)`, with `t_sec = time_ms_mean / 1000` "
                 f"and `FLOP_PER_ELEMENT = {flop}`.")
    lines.append("")
    lines.append(md_table(["Size (M x N)", "Elements"] + VERSIONS, rows,
                          ["---", "---:", "---:", "---:", "---:"]))
    lines.append("")

    # Table 3: GB/s
    rows = []
    for m, n in sizes:
        r0 = pivot[(m, n)]
        cells = [f"{m} x {n}", f"{int(r0[VERSIONS[0]]['total_elems'])}"]
        for v in VERSIONS:
            cells.append(fmt_metric(float(r0[v]["gbps"])) if v in r0 else "n/a")
        rows.append(cells)
    lines.append("## Table 3. Effective memory bandwidth (GB/s)")
    lines.append("")
    lines.append("STREAM-style traffic model: `GB/s = 8 * M * N / (t_sec * 1e9)` "
                 "(4 B read `X` + 4 B write `Y` per element).")
    lines.append("")
    lines.append(md_table(["Size (M x N)", "Elements"] + VERSIONS, rows,
                          ["---", "---:", "---:", "---:", "---:"]))
    lines.append("")

    # Table 4: speedup
    rows = []
    for m, n in sizes:
        r0 = pivot[(m, n)]
        cells = [f"{m} x {n}", f"{int(r0[VERSIONS[0]]['total_elems'])}"]
        for v in VERSIONS:
            if v not in r0:
                cells.append("n/a")
            elif v == "naive_kernel":
                cells.append("1.000")
            else:
                cells.append(fmt_speedup(float(r0[v]["speedup"])))
        rows.append(cells)
    lines.append("## Table 4. Speedup S")
    lines.append("")
    lines.append("`S = t_naive / t_version`; by definition `S = 1.000` for `naive_kernel`; "
                 "`S > 1` means the version is faster than `naive_kernel`.")
    lines.append("")
    lines.append(md_table(["Size (M x N)", "Elements"] + VERSIONS, rows,
                          ["---", "---:", "---:", "---:", "---:"]))
    lines.append("")

    # Validation table
    headers = ["Size (M x N)", "Elements"]
    aligns = ["---", "---:"]
    for v in VERSIONS:
        headers += [f"{v} max abs", f"{v} max rel"]
        aligns += ["---:", "---:"]
    rows = []
    for m, n in sizes:
        r0 = pivot[(m, n)]
        cells = [f"{m} x {n}", f"{int(r0[VERSIONS[0]]['total_elems'])}"]
        for v in VERSIONS:
            if v in r0:
                cells += [fmt_err(float(r0[v]["max_abs_err"])), fmt_err(float(r0[v]["max_rel_err"]))]
            else:
                cells += ["n/a", "n/a"]
        rows.append(cells)

    lines.append("## Table 5. Validation against the fp64-erf -> fp32 reference")
    lines.append("")
    lines.append("Errors compare each kernel output against the exact GELU computed in `double` using `erf` "
                 "and rounded to `float32`. `max_rel = max |y - y_ref| / (|y_ref| + 1e-7)`.")
    lines.append("")
    lines.append(md_table(headers, rows, aligns))
    lines.append("")
    lines.append(f"Accuracy checks passed for **{n_pass}/{len(df)}** records"
                 + (" (all pass)." if all_pass else " — see `pass_accuracy` in `metrics.csv`."))
    lines.append("")
    lines.append("Notes on validation:")
    lines.append("- `reference` executes the built-in `AscendC::Gelu`, which implements the tanh "
                 "approximation rather than the erf formula; its ~4.7e-4 max abs deviation from erf-exact "
                 "GELU is the expected formula difference (the harness accepts it with atol 1e-3).")
    lines.append("- `naive_kernel` and `ub_tiling` implement Abramowitz & Stegun 7.1.26 in erfc-based form "
                 "with exact division (no approximate reciprocal). They match erf-exact GELU to <5e-7 abs "
                 "error over the full input range; the max relative error ~1.6e-3 occurs in the far negative "
                 "tail (x around -5.2), where GELU itself is only ~5e-7 and the absolute error is <1e-9. "
                 "Pass criterion: max abs <= 1e-5 and max rel <= 1e-2 (eps = 1e-7).")
    vb = df[df["version"].isin(["naive_kernel", "ub_tiling"])]["max_abs_err_vs_builtin"].dropna()
    if len(vb):
        lines.append(f"- Cross-check `naive_kernel`/`ub_tiling` vs built-in `reference`: "
                     f"max abs difference = {vb.max():.3e} (same tanh-vs-erf formula difference).")
    lines.append("")

    tables_path.parent.mkdir(parents=True, exist_ok=True)
    tables_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] wrote {tables_path}")


def plot_metric(
    df: pd.DataFrame,
    fixed: str,
    x_field: str,
    x_label: str,
    metric: str,
    y_label: str,
    out_path: Path,
    title: str,
) -> None:
    if fixed == "M":
        sub = df[df["M"] == 1024].copy()
    else:
        sub = df[df["N"] == 1024].copy()
    if sub.empty:
        raise ValueError(f"no rows for fixed {fixed}=1024")

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    x_values: set[int] = set()
    for version in VERSIONS:
        vsub = sub[sub["version"] == version].sort_values(x_field)
        if vsub.empty:
            print(f"[report][warn] missing version '{version}' for fixed {fixed}", file=sys.stderr)
            continue
        xs = vsub[x_field].astype(float).to_numpy()
        ys = vsub[metric].astype(float).to_numpy()
        x_values.update(int(x) for x in xs)
        style = VERSION_STYLES[version]
        ax.plot(
            xs,
            ys,
            label=VERSION_LABELS[version],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            markersize=5.5,
            markeredgewidth=0.8,
        )

    ticks = sorted(x_values)
    use_log = len(ticks) > 1 and min(ticks) > 0 and (max(ticks) / min(ticks) >= 8)
    if use_log:
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(min(ticks) / 1.25, max(ticks) * 1.25)
    elif ticks:
        ax.set_xticks(ticks)
        ax.set_xlabel(x_label)
        ax.set_xlim(min(ticks) * 0.85, max(ticks) * 1.15)
    ax.set_xlabel(x_label)

    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, which="major", linestyle="--", linewidth=0.7, alpha=0.55)
    ax.set_axisbelow(True)
    y_fmt = "%.4g" if metric in ("gflops", "gbps") else "%.0f"
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos, f=y_fmt: f % v))
    ymax = float(sub[metric].max())
    ymin = float(sub[metric].min())
    if ymax > 0:
        ax.set_ylim(bottom=0.0, top=ymax * 1.15)
    elif ymin < 0:
        ax.set_ylim(bottom=ymin * 1.15, top=0.0)
    ax.legend(loc="best", frameon=True, framealpha=0.9, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[report] wrote {out_path}")


def make_plots(df: pd.DataFrame, plots_dir: Path) -> None:
    bases = sorted(df["timing_basis"].dropna().astype(str).unique().tolist())
    sim_scaled = any("simulator" in b for b in bases)
    basis_tag = "simulator PV scaled" if sim_scaled else "measured"
    socs = sorted(df["soc_version"].dropna().astype(str).unique().tolist())
    soc_tag = socs[0] if len(socs) == 1 else "Ascend"
    prefix = f"GELU {soc_tag} ({basis_tag})"

    specs = [
        ("fixedM", "M", "N", "N (fixed M = 1024)"),
        ("fixedN", "N", "M", "M (fixed N = 1024)"),
    ]
    for tag, fixed, x_field, x_label in specs:
        plot_metric(
            df, fixed, x_field, x_label, "gflops", "Performance (GFLOPS)",
            plots_dir / f"plot1_{tag}_gflops.png",
            f"{prefix}: Performance vs {x_field}",
        )
        plot_metric(
            df, fixed, x_field, x_label, "gbps", "Effective bandwidth (GB/s)",
            plots_dir / f"plot2_{tag}_gbs.png",
            f"{prefix}: Memory bandwidth vs {x_field}",
        )
        plot_metric(
            df, fixed, x_field, x_label, "time_ms_mean", "Time (ms)",
            plots_dir / f"plot3_{tag}_time.png",
            f"{prefix}: Time vs {x_field}",
        )


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(root / "results"),
                        help="directory containing metrics.csv (default: <project>/results)")
    args = parser.parse_args()

    results_dir = Path(args.results_dir).resolve()
    df = load_metrics(results_dir / "metrics.csv")
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    write_tables(df, results_dir / "tables.md")
    make_plots(df, plots_dir)

    # Small machine-readable manifest of what was generated.
    manifest = {
        "source": str(results_dir / "metrics.csv"),
        "rows": int(len(df)),
        "sizes": [[int(m), int(n)] for m, n in ordered_sizes_in_df(df)],
        "versions": VERSIONS,
        "timing_basis": sorted(df["timing_basis"].dropna().astype(str).unique().tolist()),
        "tables": "tables.md",
        "plots": sorted(p.name for p in plots_dir.glob("plot*.png")),
    }
    (results_dir / "report_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
