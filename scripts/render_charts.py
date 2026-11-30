"""Render three deterministic release charts from compact archived metadata.

Run with: uv run --with matplotlib python scripts/render_charts.py --root . --out-dir /tmp/charts
Matplotlib is optional and imported only when rendering. Completed-request latency,
routing and TCO figures are the locked release-brief values; ledger summaries retain
all attempts and must not be substituted for completed-request latency statistics.
"""

import argparse
import json
import math
from pathlib import Path

SLATE = "#64748B"
INDIGO = "#6366F1"
VIOLET = "#7C3AED"
ROSE = "#E11D48"
INK = "#1E293B"

# Filenames distinguish compact seeds, which share the same ledger arm name.
ARMS = {
    "Arm 0": ("arm0_naive_ddl_qwen3_4b", 49.67, None),
    "Arm 1": ("arm1_schema_card_qwen3_4b", 53.91, 8.40),
    "Arm 2 v3": ("arm2_v3_prompt_opt_qwen3_4b", 56.91, 7.60),
    "Arm 3b (s42)": ("arm3b_compact_v2_seed42_e2", 58.60, 6.40),
    "Arm 3a (s42)": ("arm3a_matched_v2_seed42_e2", 60.89, 5.20),
    "Arm 3b (s123)": ("arm3b_compact_v2_seed123_e2", 57.50, None),
    "Arm 4 v3": ("arm4_v3_frontier_gpt61_sol_medium", 66.49, 81.60),
}


def load_chart_data(root: Path) -> dict:
    """Load and validate headline EX and denominators without importing matplotlib."""
    manifest = json.loads((Path(root) / "results/ledger_manifest.json").read_text())
    if manifest["schema_version"] != "bird-ledger-manifest-v1":
        raise ValueError("Unexpected ledger manifest schema_version")
    entries = {entry["relative_path"]: entry["summary"] for entry in manifest["ledgers"]}
    if len(entries) != len(manifest["ledgers"]):
        raise ValueError("Duplicate ledger relative_path")
    data = {}
    for index, (split, n) in enumerate((("sealed_test", 1534), ("sealed_minidev", 500)), 1):
        data[split] = {}
        for name, arm in ARMS.items():
            expected = arm[index]
            if expected is None:
                continue
            path = f"{split}/{arm[0]}.jsonl"
            if path not in entries:
                raise ValueError(f"Missing {path}")
            summary = entries[path]
            for key in ("total_cost_usd", "ex", "timeout_rate", "sql_timeout_rate"):
                value = summary[key]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"{split}: {name} {key} must be finite and non-negative")
                if key != "total_cost_usd" and value > 1:
                    raise ValueError(f"{split}: {name} {key} must be in [0.0, 1.0]")
            if summary["n"] != n or not math.isclose(
                summary["ex"] * 100, expected, rel_tol=0, abs_tol=0.005
            ):
                raise ValueError(f"{split}: {name} EX or n disagrees with locked results")
            data[split][name] = {
                "n": summary["n"], "ex_pct": summary["ex"] * 100,
                "unit_cost_usd": summary["total_cost_usd"] * 1000 / summary["n"],
                "sql_timeouts": round(summary["sql_timeout_rate"] * summary["n"]),
            }
    # These completed-only statistics are explicitly supplied by the release brief.
    data["latency"] = [
        {"label": label, "p50": p50, "p95": p95, "color": color}
        for label, p50, p95, color in [
            ("L4 / Arm 2 v3", 3354, 5664, ROSE),
            ("L4 / Arm 3a", 3080, 4691, ROSE),
            ("L4 / Arm 3b", 2422, 3911, ROSE),
            ("OpenAI / gpt-6.1-sol med", 2722, 5270, SLATE),
            ("H100 / Arm 3a", 501, 764, INDIGO),
            ("H100 / Arm 2 v3", 424, 692, INDIGO),
            ("H100 / Arm 3b", 387, 647, INDIGO),
        ]
    ]
    data["routing"] = [
        {"label": label, "ex_pct": ex, "frontier_pct": calls, "color": color}
        for label, ex, calls, color in [
            ("Arm 3a only", 47.20, 0, INDIGO),
            ("Arm 5 post-exec", 55.95, 13.0, VIOLET),
            ("Matched-rate random", 62.43, 52.9, SLATE),
            ("Arm 5b score >= 3", 67.65, 35.6, VIOLET),
            ("Arm 5b score >= 2", 70.55, 50.6, VIOLET),
            ("Pure Frontier Arm 4", 70.21, 100, ROSE),
        ]
    ]
    data["tco"] = {
        "Pure Arm 4": [65.6, 656, 6560, 65598],
        "Zero-SFT Arm 5": [12.9, 129, 1286, 12863],
        "SFT Arm 5 ($0/ex organic logs)": [12.7, 119, 1179, 9170],
        "SFT Arm 5 ($5/ex SME)": [4656, 4762, 5822, 13813],
        "SFT Arm 5 ($15/ex SME)": [13943, 14049, 15109, 23100],
    }
    return data


def _style(ax, grid_axis="both"):
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#CBD5E1")
    ax.tick_params(length=0, pad=7)
    ax.grid(axis=grid_axis, color="#E5E7EB", linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)


def _callout(ax, text, xy, xytext, color=INK, coords="data"):
    ax.annotate(text, xy=xy, xytext=xytext, textcoords=coords,
                fontsize=9, color=color, va="center", linespacing=1.5,
                bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": "none", "alpha": 0.96},
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8,
                            "connectionstyle": "angle3,angleA=0,angleB=90"})


def _pareto(plt, data):
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.18, top=0.82)
    fig.suptitle("Accuracy at the cost of deployment", x=0.09, y=0.97,
                 ha="left", fontsize=17, fontweight="bold")
    fig.text(0.09, 0.89, "sealed_test: n=1,534 across 11 unseen databases", color=SLATE)
    points = {name: (row["unit_cost_usd"], row["ex_pct"])
              for name, row in data["sealed_test"].items() if name != "Arm 3b (s123)"}
    points.update({"Arm 5 Zero-SFT": (1.00, 63.75), "Arm 5 (SFT)": (0.81, 66.36)})
    frontier = ["Arm 0", "Arm 1", "Arm 2 v3", "Arm 3a (s42)",
                "Arm 5 (SFT)", "Arm 4 v3"]
    ax.plot(*zip(*(points[name] for name in frontier), strict=True),
            linestyle="--", color="#A5B4FC", linewidth=1.4, zorder=1)
    for name, (cost, ex) in points.items():
        color = VIOLET if "Arm 5" in name else ROSE if "Arm 4" in name else (
            INDIGO if "Arm 3" in name else SLATE)
        ax.scatter(cost, ex, color=color, s=70 if "Arm 5" in name else 48,
                   edgecolors="white", linewidth=1, zorder=3)
    for name, position in {"Arm 0": (0.087, 48), "Arm 1": (0.065, 53.6),
                           "Arm 2 v3": (0.19, 55.5), "Arm 3b (s42)": (0.22, 59),
                           "Arm 5 Zero-SFT": (1.35, 61.3)}.items():
        _callout(ax, name, points[name], position)
    _callout(ax, "Arm 3a (s42)\n0 SQLite timeouts", points["Arm 3a (s42)"],
             (0.065, 65), INDIGO)
    _callout(ax, "Arm 5 (SFT)\n99.8% of Frontier at 8.1x lower cost", points["Arm 5 (SFT)"],
             (0.32, 68), VIOLET)
    _callout(ax, "Arm 4 v3\n51 SQLite 30s timeouts", points["Arm 4 v3"], (2.1, 57.5), ROSE)
    ax.set(xscale="log", xlim=(0.06, 10), ylim=(46, 70),
           xlabel="Unit cost per 1k requests (USD, log scale)", ylabel="Execution accuracy (EX)")
    ax.set_xticks([0.06, 0.1, 0.2, 0.5, 1, 2, 5, 10])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value:g}"))
    ax.yaxis.set_major_formatter(PercentFormatter())
    _style(ax)
    fig.text(0.09, 0.04, "4B arms: offline H100 batch cost. Frontier: realized API cost. Dashed: Pareto path.",
             fontsize=8, color=SLATE)
    return fig


def _latency(plt, data):
    from matplotlib.ticker import FuncFormatter

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 4.8),
                                     gridspec_kw={"width_ratios": [1.42, 1]})
    fig.subplots_adjust(left=0.21, right=0.98, bottom=0.20, top=0.75, wspace=0.30)
    fig.suptitle("H100 reverses the L4 latency and cost penalty", x=0.035, y=0.97,
                 ha="left", fontsize=16, fontweight="bold")
    fig.text(0.035, 0.89, "Warm HTTP streaming E2E: completed n=49-50 across 10 DBs; OpenAI sealed_test n=1,534",
             fontsize=9, color=SLATE)
    for i, row in enumerate(data["latency"]):
        left.barh(i, row["p50"], height=0.56, color=row["color"], alpha=0.9)
        left.errorbar(row["p50"], i, xerr=[[0], [row["p95"] - row["p50"]]],
                      fmt="none", color=row["color"], capsize=4, linewidth=1.3)
        left.text(row["p50"] - 55, i, f"{row['p50']:,}", ha="right", va="center",
                  fontsize=8, fontweight="bold", color="white")
        left.text(row["p95"] + 90, i, f"{row['p95']:,}", va="center", fontsize=8, color=SLATE)
    left.set_yticks(range(7), [row["label"] for row in data["latency"]], fontsize=8.5)
    left.invert_yaxis()
    left.axvline(2722, color=SLATE, linestyle="--", linewidth=0.9, zorder=0)
    left.set(xlim=(0, 6650), xlabel="Latency (ms): p50 bars, p95 caps")
    left.set_title("Warm online latency", loc="left", fontsize=11, pad=13, fontweight="bold")
    left.set_xticks([0, 2000, 4000, 6000])
    left.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    _style(left, "x")
    labels = ["Arm 2 v3", "Arm 3a", "Arm 3b"]
    # Rounded cost figures supplied by the brief, based on unrounded measured latency.
    for i, (l4, h100, cheaper) in enumerate([(0.745, 0.465, 38), (0.684, 0.549, 20),
                                           (0.538, 0.425, 21)]):
        right.barh(i - 0.17, l4, height=0.28, color=ROSE, label="L4" if i == 0 else None)
        right.barh(i + 0.17, h100, height=0.28, color=INDIGO, label="H100" if i == 0 else None)
        for y, value in ((i - 0.17, l4), (i + 0.17, h100)):
            right.text(value - 0.025, y, f"${value:.3f}", color="white", fontsize=8,
                       va="center", ha="right", fontweight="bold")
        right.text(0.79, i, f"-{cheaper}%\non H100", fontsize=8, va="center", color=INDIGO)
    right.set_yticks(range(3), labels, fontsize=9)
    right.invert_yaxis()
    right.set(xlim=(0, 1.02), xlabel="Active compute cost (USD / 1k requests)")
    right.set_title("Serverless bf16 compute cost", loc="left", fontsize=11, pad=13, fontweight="bold")
    right.set_xticks([0, 0.25, 0.5, 0.75, 1])
    right.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value:g}"))
    right.legend(loc="upper left", bbox_to_anchor=(0, -0.21), ncol=2,
                 frameon=False, fontsize=8)
    _style(right, "x")
    fig.text(0.035, 0.045,
             "Cost = p50 E2E seconds x GPU USD/s x 1,000. L4: USD 0.000222/s; H100: USD 0.001097/s.\n"
             "Warm Modal probes exclude external internet RTT; cohorts differ from the OpenAI evaluation.",
             fontsize=8, color=SLATE, linespacing=1.6)
    return fig


def _routing(plt, data):
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.8, 4.9))
    fig.subplots_adjust(left=0.065, right=0.97, bottom=0.23, top=0.74, wspace=0.29)
    fig.suptitle("Routing gains depend on workload and labeling economics", x=0.03, y=0.97,
                 ha="left", fontsize=16, fontweight="bold")
    fig.text(0.03, 0.89,
             "Left: Mixed 75/25 workload (n=2,034, Arm 3a -> gpt-6.1-sol med). "
             "Right: standard BI monthly TCO (6-month label amortization).",
             fontsize=9, color=SLATE)
    for i, row in enumerate(data["routing"]):
        left.bar(i, row["ex_pct"], color=row["color"], width=0.68)
        left.text(i, row["ex_pct"] + 3.5, f"{row['ex_pct']:.2f}%", color=INK, fontsize=8,
                  ha="center", fontweight="bold")
        calls = f"{row['frontier_pct']:.1f}" if row["frontier_pct"] not in (0, 100) else str(
            row["frontier_pct"])
        left.text(i, row["ex_pct"] / 2, f"{calls}%\ncalls", ha="center", va="center",
                  color="white", fontsize=8, linespacing=1.6)
    left.set_xticks(range(6), ["Arm 3a\nonly", "Arm 5\npost-exec", "Matched-rate\nrandom",
                              "Arm 5b\nscore >= 3", "Arm 5b\nscore >= 2", "Pure Frontier\nArm 4"],
                      fontsize=7.5)
    left.axhline(70.21, color=ROSE, linestyle="--", linewidth=1)
    left.set(ylim=(0, 82), ylabel="Execution accuracy (EX)")
    left.yaxis.set_major_formatter(PercentFormatter())
    left.set_title("Accuracy and total Frontier calls", loc="left", fontsize=11,
                   pad=13, fontweight="bold")
    _style(left, "y")
    volumes = [10000, 100000, 1000000, 10000000]
    colors = [ROSE, SLATE, VIOLET, INDIGO, "#A78BFA"]
    for (label, values), color, marker in zip(data["tco"].items(), colors, ["o", "s", "o", "^", "D"], strict=True):
        right.plot(volumes, values, marker=marker, markersize=4, linewidth=1.6,
                   color=color, label=label)
    right.set(xscale="log", yscale="log", xlim=(8000, 14000000), ylim=(7, 180000),
              xlabel="Monthly requests (log scale)", ylabel="Monthly TCO (USD, log scale)")
    right.set_xticks(volumes, ["10k", "100k", "1M", "10M"])
    right.set_yticks([10, 100, 1000, 10000, 100000])
    right.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value:,.0f}"))
    right.set_title("Monthly total cost of ownership", loc="left", fontsize=11,
                    pad=13, fontweight="bold")
    _style(right)
    right.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.24), frameon=False,
                 fontsize=7, ncol=2, columnspacing=1.3, handlelength=2)
    _callout(right, "$5/ex SFT beats pure Frontier\nabove ~863k requests/mo", (1000000, 5822),
             (17000, 55000), INDIGO)
    _callout(right, "10M: organic SFT $9,170\nwith dedicated H100", (10000000, 9170),
             (150000, 70), VIOLET)
    fig.text(0.03, 0.055, "Bar labels show EX and total Frontier call %.\n"
             "Pure Frontier reference: 70.21% EX.", fontsize=8, color=SLATE, linespacing=1.6)
    return fig


def render_charts(root: Path, out_dir: Path) -> list[Path]:
    """Render reproducible 220 dpi PNG files using the headless Agg backend."""
    data = load_chart_data(root)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": SLATE, "ytick.color": INK,
                         "figure.facecolor": "white", "axes.unicode_minus": False}):
        for name, draw in (("pareto_accuracy_cost.png", _pareto),
                           ("latency_l4_vs_h100.png", _latency),
                           ("routing_and_tco.png", _routing)):
            fig = draw(plt, data)
            path = out_dir / name
            try:
                fig.savefig(path, dpi=220, facecolor="white", metadata={"Software": "Prompt or Tune"})
            finally:
                plt.close(fig)
            paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        paths = render_charts(args.root, args.out_dir)
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        parser.exit(1, "Matplotlib is required: uv run --with matplotlib python scripts/render_charts.py "
                    "--root . --out-dir /tmp/charts\n")
    for path in paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
