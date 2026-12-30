"""Plot the benchmark CSVs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLES = {
    "flat": ("Flat", "#555555", "s"),
    "ivf": ("IVF", "#0072B2", "o"),
    "hnsw": ("HNSW", "#D55E00", "^"),
}
Rows = list[dict[str, str]]


def read(path: Path) -> Rows:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Wrote {path}")


def recall_vs_latency(rows: Rows, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for kind in ("ivf", "hnsw"):
        label, color, marker = STYLES[kind]
        points = [r for r in rows if r["index"] == kind]
        x = [float(r["latency_ms"]) for r in points]
        y = [float(r["recall_at_10"]) for r in points]
        ax.plot(x, y, marker=marker, color=color, label=label)
        for r, px, py in zip(points, x, y):
            ax.annotate(
                r["param_value"],
                (px, py),
                xytext=(4, -10),
                textcoords="offset points",
                fontsize=7,
                color=color,
            )
    for r in rows:
        if r["index"] == "flat":
            ax.axvline(float(r["latency_ms"]), ls="--", color="#555555", label="Flat (exact)")
    ax.set(
        xscale="log",
        xlabel="Mean query latency (ms)",
        ylabel="Recall@10",
        title=f"Recall vs latency (N={int(rows[0]['N']):,}; labels: nprobe / ef_search)",
    )
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, out / "recall_vs_latency.png")


def line_by_n(rows: Rows, column: str, ylabel: str, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for kind, (label, color, marker) in STYLES.items():
        points = sorted((int(r["N"]), float(r[column])) for r in rows if r["index"] == kind)
        if points:
            ax.plot(*zip(*points), marker=marker, color=color, label=label)
    ax.set(xscale="log", yscale="log", xlabel="Dataset size N", ylabel=ylabel, title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, path)


def build_time_and_memory(rows: Rows, out: Path) -> None:
    sizes = sorted({int(r["N"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    panels = [("build_time_s", "Build time (s)"), ("memory_mb", "Index memory (MB)")]
    for ax, (column, ylabel) in zip(axes, panels):
        for offset, (kind, (label, color, _)) in enumerate(STYLES.items()):
            values = {int(r["N"]): float(r[column]) for r in rows if r["index"] == kind}
            xs = [i + (offset - 1) * 0.26 for i, n in enumerate(sizes) if n in values]
            ax.bar(xs, [values[n] for n in sizes if n in values], 0.26, color=color, label=label)
        ax.set_xticks(range(len(sizes)), [f"{n:,}" for n in sizes])
        ax.set(yscale="log", xlabel="Dataset size N", ylabel=ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
    save(fig, out / "build_time_and_memory.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    out = parser.parse_args().results
    scaling = read(out / "scaling_results.csv")
    sweep_path = out / "sweep_results.csv"
    if sweep_path.exists():
        recall_vs_latency(read(sweep_path), out)
    line_by_n(
        scaling,
        "latency_ms",
        "Mean query latency (ms)",
        "Query latency vs dataset size",
        out / "scaling_latency.png",
    )
    line_by_n(scaling, "speedup", "Speedup over Flat (x)", "Speedup vs N", out / "speedup.png")
    build_time_and_memory(scaling, out)


if __name__ == "__main__":
    main()