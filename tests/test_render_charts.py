import json
import runpy
import shutil
import struct
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/render_charts.py"


def chart_api():
    return runpy.run_path(str(SCRIPT))


@pytest.fixture
def archive_root(tmp_path):
    results = tmp_path / "results"
    (results / "sft_runs").mkdir(parents=True)
    for relative in ("ledger_manifest.json", "sft_runs/arm3a_matched_v2_seed42.json"):
        shutil.copyfile(ROOT / "results" / relative, results / relative)
    return tmp_path


@pytest.mark.parametrize("content", [
    None, "{broken", "[]", "{}",
    *[json.dumps({"estimated_gpu_cost_usd": value, "token_stats": {"kept_examples": 1}})
      for value in (0, -1, float("nan"), float("inf"), "5", True)],
    *[json.dumps({"estimated_gpu_cost_usd": 1, "token_stats": {"kept_examples": value}})
      for value in (0, -1, 1.5, True, "5", float("inf"))],
])
def test_chart_loader_rejects_missing_or_invalid_sft_archive(archive_root, content):
    path = archive_root / "results/sft_runs/arm3a_matched_v2_seed42.json"
    if content is None:
        path.unlink()
    else:
        path.write_text(content)
    with pytest.raises(ValueError, match=r"arm3a_matched_v2_seed42\.json"):
        chart_api()["load_chart_data"](archive_root)


def test_chart_data_matches_locked_results_and_full_denominator_cost():
    data = chart_api()["load_chart_data"](ROOT)
    expected_test = {
        "Arm 0": 49.67, "Arm 1": 53.91, "Arm 2 v3": 56.91,
        "Arm 3a (s42)": 60.89, "Arm 3b (s42)": 58.60,
        "Arm 3b (s123)": 57.50, "Arm 4 v3": 66.49,
    }
    for name, ex in expected_test.items():
        assert round(data["sealed_test"][name]["ex_pct"], 2) == ex
        assert data["sealed_test"][name]["n"] == 1534
    for name, ex in {"Arm 1": 8.4, "Arm 2 v3": 7.6, "Arm 3a (s42)": 5.2,
                     "Arm 3b (s42)": 6.4, "Arm 4 v3": 81.6}.items():
        assert data["sealed_minidev"][name]["ex_pct"] == pytest.approx(ex)
        assert data["sealed_minidev"][name]["n"] == 500
    assert data["sealed_test"]["Arm 0"]["unit_cost_usd"] == pytest.approx(0.0795777134)
    assert data["sealed_test"]["Arm 4 v3"]["unit_cost_usd"] == pytest.approx(6.5598174707)
    assert data["sealed_test"]["Arm 3a (s42)"]["sql_timeouts"] == 0
    assert data["sealed_test"]["Arm 4 v3"]["sql_timeouts"] == 51
    assert data["latency"][0]["p50"] == 3354
    assert data["routing"][4]["ex_pct"] == 70.55


@pytest.mark.parametrize(("split", "field", "value"), [
    ("sealed_test", "ex", 0.99), ("sealed_minidev", "ex", 0.99),
    ("sealed_test", "n", 1), ("sealed_minidev", "n", 1),
])
def test_chart_loader_rejects_inconsistent_headlines(tmp_path, split, field, value):
    results = tmp_path / "results"
    results.mkdir()
    manifest = json.loads((ROOT / "results/ledger_manifest.json").read_text())
    entry = next(e for e in manifest["ledgers"]
                 if e["split"] == split and e["arms"] == ["arm4_frontier"])
    entry["summary"][field] = value
    (results / "ledger_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=split):
        chart_api()["load_chart_data"](tmp_path)


@pytest.mark.parametrize("split", ["sealed_test", "sealed_minidev"])
@pytest.mark.parametrize(("field", "value"), [
    ("total_cost_usd", float("nan")), ("total_cost_usd", float("inf")),
    ("total_cost_usd", -1),
    *[(field, value) for field in ("ex", "timeout_rate", "sql_timeout_rate")
      for value in (float("nan"), float("inf"), -0.1, 2.0)],
])
def test_chart_loader_rejects_invalid_numbers(tmp_path, split, field, value):
    results = tmp_path / "results"
    results.mkdir()
    manifest = json.loads((ROOT / "results/ledger_manifest.json").read_text())
    entry = next(e for e in manifest["ledgers"]
                 if e["split"] == split and e["arms"] == ["arm4_frontier"])
    entry["summary"][field] = value
    (results / "ledger_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=split):
        chart_api()["load_chart_data"](tmp_path)


@pytest.mark.parametrize("rate", [0.0, 1.0])
def test_chart_loader_accepts_zero_cost_and_boundary_timeout_rates(archive_root, rate):
    results = archive_root / "results"
    manifest = json.loads((ROOT / "results/ledger_manifest.json").read_text())
    entry = next(e for e in manifest["ledgers"]
                 if e["split"] == "sealed_test" and e["arms"] == ["arm4_frontier"])
    entry["summary"].update(total_cost_usd=0, timeout_rate=rate, sql_timeout_rate=rate)
    (results / "ledger_manifest.json").write_text(json.dumps(manifest))
    row = chart_api()["load_chart_data"](archive_root)["sealed_test"]["Arm 4 v3"]
    assert row["unit_cost_usd"] == 0
    assert row["sql_timeouts"] == (0 if rate == 0 else 1534)


def test_chart_loader_needs_only_compact_ledger_and_sft_archives(archive_root):
    assert chart_api()["load_chart_data"](archive_root) == chart_api()["load_chart_data"](ROOT)


def test_completed_probe_latency_and_mean_serverless_costs():
    data = chart_api()["load_chart_data"](ROOT)
    matched = next(row for row in data["latency"] if row["label"] == "H100 / Arm 3a")
    assert (matched["p50"], matched["p95"]) == (500, 764)
    for row, expected in zip(data["serverless_compute"], [
        ("Arm 2 v3", 0.8250017816, 0.4983225975, 39.6),
        ("Arm 3a", 0.7443557294, 0.6000314230, 19.4),
        ("Arm 3b", 0.5548405404, 0.4537858600, 18.2),
    ], strict=True):
        assert row["label"] == expected[0]
        assert (row["l4"], row["h100"]) == pytest.approx(expected[1:3], abs=1e-9)
        assert row["saving_pct"] == pytest.approx(expected[3], abs=0.05)


def test_symmetrical_tco_applies_same_serving_choice_to_both_cascades():
    result = chart_api()["compute_symmetrical_tco"](
        a4_unit_cost_usd=10, h100_arm2_sl_per_1k=2, h100_arm3a_sl_per_1k=1,
        arm2_escalated_frontier_per_1k=1, arm3a_escalated_frontier_per_1k=0.5,
        sft_gpu_cost_usd=60, kept_examples=12, dedicated_h100_mo=20,
        amort_months=3, volumes=(1000, 100000),
    )
    assert result["tco_meta"]["volumes"] == (1000, 100000)
    assert result["tco"] == {
        "Pure Arm 4": [10, 1000], "Zero-SFT Arm 5": [3, 120],
        "SFT Arm 5 ($0/ex organic logs)": [21.5, 90],
        "SFT Arm 5 ($5/ex SME)": [41.5, 110],
        "SFT Arm 5 ($15/ex SME)": [81.5, 150],
    }
    assert result["tco_meta"]["be_5_vs_a4_req_mo"] == pytest.approx(4705.882352941177)


def test_chart_data_uses_exact_archive_derived_symmetrical_tco():
    data = chart_api()["load_chart_data"](ROOT)
    assert data["sft_gpu_cost_usd"] == 5.819439779037979
    assert data["kept_examples"] == 5572
    assert data["tco_meta"]["volumes"] == (10_000, 100_000, 1_000_000, 10_000_000)
    expected = {
        "Pure Arm 4": [65.60, 655.98, 6559.82, 65598.17],
        "Zero-SFT Arm 5": [13.95, 139.49, 1394.90, 11849.25],
        "SFT Arm 5 ($0/ex organic logs)": [13.81, 129.32, 1284.52, 9719.66],
        "SFT Arm 5 ($5/ex SME)": [4657.14, 4772.66, 5927.85, 14362.99],
        "SFT Arm 5 ($15/ex SME)": [13943.81, 14059.32, 15214.52, 23649.66],
    }
    assert data["tco"].keys() == expected.keys()
    for label, values in expected.items():
        assert data["tco"][label] == pytest.approx(values, abs=0.05)
    assert data["tco_meta"]["be_5_vs_a4_req_mo"] == pytest.approx(880225, abs=1)


def test_tco_recomputes_training_amortization_from_selected_archive(archive_root):
    path = archive_root / "results/sft_runs/arm3a_matched_v2_seed42.json"
    sft = json.loads(path.read_text())
    sft["estimated_gpu_cost_usd"] += 60
    sft["token_stats"]["kept_examples"] += 12
    path.write_text(json.dumps(sft))
    original = chart_api()["load_chart_data"](ROOT)
    updated = chart_api()["load_chart_data"](archive_root)
    for label, increase in (("SFT Arm 5 ($0/ex organic logs)", 10),
                            ("SFT Arm 5 ($5/ex SME)", 20),
                            ("SFT Arm 5 ($15/ex SME)", 40)):
        assert updated["tco"][label] == pytest.approx(
            [cost + increase for cost in original["tco"][label]])
    assert updated["tco_meta"]["be_5_vs_a4_req_mo"] > original["tco_meta"]["be_5_vs_a4_req_mo"]


def test_tco_break_even_uses_earlier_dedicated_crossover(archive_root):
    path = archive_root / "results/sft_runs/arm3a_matched_v2_seed42.json"
    sft = json.loads(path.read_text())
    sft["token_stats"]["kept_examples"] *= 10
    path.write_text(json.dumps(sft))
    data = chart_api()["load_chart_data"](archive_root)
    assert data["tco_meta"]["be_5_vs_a4_req_mo"] == pytest.approx(8_392_665, abs=1)


@pytest.fixture
def figure_renderer(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    figures = {}

    def capture_figure(figure, path, **kwargs):
        figures[Path(path).name] = figure

    monkeypatch.setattr(Figure, "savefig", capture_figure)

    def render(root):
        figures.clear()
        chart_api()["render_charts"](root, tmp_path)
        return figures.copy()

    return render


@pytest.fixture
def chart_figures(figure_renderer):
    return figure_renderer(ROOT)


def test_cascade_points_and_callouts_follow_archive_costs(archive_root, figure_renderer):
    load = chart_api()["load_chart_data"]
    original = load(archive_root)
    assert original["cascade"]["points"]["Arm 5 Zero-SFT"] == pytest.approx(
        (1.0049, 63.75), abs=0.0001)
    assert original["cascade"]["points"]["Arm 5 (SFT)"] == pytest.approx(
        (0.8068, 66.36), abs=0.0001)
    assert original["cascade"]["pct_of_frontier"] == pytest.approx(99.8, abs=0.01)
    assert original["cascade"]["cheaper_x"] == pytest.approx(8.1, abs=0.05)
    path = archive_root / "results/ledger_manifest.json"
    manifest = json.loads(path.read_text())
    entry = next(e for e in manifest["ledgers"] if e["relative_path"] ==
                 "sealed_test/arm4_v3_frontier_gpt61_sol_medium.jsonl")
    entry["summary"]["total_cost_usd"] *= 2
    entry["summary"]["sql_timeout_rate"] = 10 / 1534
    path.write_text(json.dumps(manifest))
    updated = load(archive_root)
    assert updated["tco"]["Pure Arm 4"] == pytest.approx(
        [2 * cost for cost in original["tco"]["Pure Arm 4"]])
    assert updated["cascade"]["points"]["Arm 5 (SFT)"][0] == pytest.approx(1.4903, abs=0.0001)
    assert updated["cascade"]["points"]["Arm 5 Zero-SFT"][0] == pytest.approx(1.9015, abs=0.0001)
    assert updated["cascade"]["cheaper_x"] == pytest.approx(8.8031, abs=0.0001)
    assert updated["tco_meta"]["be_5_vs_a4_req_mo"] == pytest.approx(416434, abs=1)
    figures = figure_renderer(archive_root)
    pareto = figures["pareto_accuracy_cost.png"].axes[0]
    assert "Arm 5 (SFT)\n99.8% of Frontier at 8.8x lower cost" in [
        text.get_text() for text in pareto.texts]
    assert "Arm 4 v3\n10 SQLite 30s timeouts" in [text.get_text() for text in pareto.texts]
    assert any(point.get_offsets()[0, 0] == pytest.approx(1.4903, abs=0.0001)
               for point in pareto.collections)
    tco = figures["routing_and_tco.png"].axes[1]
    callout = next(text for text in tco.texts if text.get_text().startswith("$5/ex"))
    assert callout.get_text() == "$5/ex SFT beats pure Frontier\nabove ~416k requests/mo"
    assert callout.xy == (1_000_000, updated["tco"]["SFT Arm 5 ($5/ex SME)"][2])


def test_routing_uses_dynamic_tco_points_and_callouts(chart_figures):
    data = chart_api()["load_chart_data"](ROOT)
    right = chart_figures["routing_and_tco.png"].axes[1]
    for line, values in zip(right.lines, data["tco"].values(), strict=True):
        assert line.get_xdata() == pytest.approx(data["tco_meta"]["volumes"])
        assert line.get_ydata() == pytest.approx(values)
    callouts = {text.get_text(): text.xy for text in right.texts}
    assert callouts["$5/ex SFT beats pure Frontier\nabove ~880k requests/mo"] == (
        1_000_000, data["tco"]["SFT Arm 5 ($5/ex SME)"][2])
    assert callouts["10M: organic SFT $9,720\nwith dedicated H100"] == (
        10_000_000, data["tco"]["SFT Arm 5 ($0/ex organic logs)"][3])
    assert any("Symmetrical" in text.get_text() and "mean serverless compute" in text.get_text()
               for text in chart_figures["routing_and_tco.png"].texts)


def test_routing_renders_no_break_even_when_frontier_cost_is_zero(archive_root, figure_renderer):
    path = archive_root / "results/ledger_manifest.json"
    manifest = json.loads(path.read_text())
    entry = next(e for e in manifest["ledgers"]
                 if e["split"] == "sealed_test" and e["arms"] == ["arm4_frontier"])
    entry["summary"]["total_cost_usd"] = 0
    path.write_text(json.dumps(manifest))
    figures = figure_renderer(archive_root)
    right = figures["routing_and_tco.png"].axes[1]
    assert "$5/ex SFT never beats\npure Frontier" in [text.get_text() for text in right.texts]


@pytest.mark.parametrize("reset_canvas", [False, True])
def test_chart_text_has_no_collisions_or_clipping(chart_figures, reset_canvas):
    from matplotlib.backend_bases import FigureCanvasBase
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.text import Text

    for name, fig in chart_figures.items():
        if reset_canvas:
            # Reproduce canvas detachment after closing figures on Linux.
            FigureCanvasBase(fig)
            assert type(fig.canvas) is FigureCanvasBase
        fig.set_dpi(220)
        FigureCanvasAgg(fig)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # Matplotlib keeps Text objects for ticks outside the view without drawing them.
        undrawn = set()
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                low, high = sorted(axis.get_view_interval())
                for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                    if not low <= tick.get_loc() <= high:
                        undrawn.update((tick.label1, tick.label2))
        bounds = []
        for text in fig.findobj(Text):
            if text in undrawn or not text.get_visible() or not text.get_text().strip():
                continue
            box = (text.get_bbox_patch().get_extents() if text.get_bbox_patch()
                   else text.get_window_extent(renderer))
            assert fig.bbox.contains(box.x0, box.y0), (name, text.get_text(), "clipped")
            assert fig.bbox.contains(box.x1, box.y1), (name, text.get_text(), "clipped")
            bounds.append((text.get_text(), box))
        collisions = [(a, b) for (a, box_a), (b, box_b) in combinations(bounds, 2)
                      if box_a.overlaps(box_b)]
        assert not collisions, (name, collisions)


def test_pareto_hull_excludes_dominated_arm_but_keeps_its_point_and_label(chart_figures):
    ax = chart_figures["pareto_accuracy_cost.png"].axes[0]
    frontier = ax.lines[0]
    assert frontier.get_ydata() == pytest.approx([49.67, 53.91, 56.91, 60.89, 66.36, 66.49],
                                                abs=0.005)
    assert all(a < b for a, b in zip(frontier.get_xdata()[:-1], frontier.get_xdata()[1:],
                                   strict=True))
    assert any(point.get_offsets()[0, 1] == pytest.approx(58.60, abs=0.005)
               for point in ax.collections)
    assert "Arm 3b (s42)" in [text.get_text() for text in ax.texts]


def test_latency_footnote_uses_plain_currency_text(chart_figures):
    texts = [text.get_text() for text in chart_figures["latency_l4_vs_h100.png"].texts]
    footnote = next(text for text in texts if text.startswith("Cost ="))
    assert footnote == (
        "Cost = mean E2E seconds x GPU USD/s x 1,000. "
        "L4: USD 0.000222/s (GDDR6); H100: USD 0.001097/s (HBM3).\n"
        "Warm Modal probes exclude external internet RTT; cohorts differ from the OpenAI evaluation."
    )
    assert "$" not in footnote


def test_latency_plots_mean_compute_costs_and_one_decimal_savings(chart_figures):
    left, right = chart_figures["latency_l4_vs_h100.png"].axes
    assert "500" in [text.get_text() for text in left.texts]
    assert [bar.get_width() for bar in right.patches] == pytest.approx(
        [0.8250017816, 0.4983225975, 0.7443557294, 0.6000314230,
         0.5548405404, 0.4537858600], abs=1e-9)
    assert [text.get_text() for text in right.texts] == [
        "$0.825", "$0.498", "-39.6%\non H100", "$0.744", "$0.600", "-19.4%\non H100",
        "$0.555", "$0.454", "-18.2%\non H100",
    ]


def test_routing_subtitle_identifies_both_panel_scopes(chart_figures):
    texts = [text.get_text() for text in chart_figures["routing_and_tco.png"].texts]
    assert (
        "Left: Mixed 75/25 workload (n=2,034, Arm 3a -> gpt-6.1-sol med). "
        "Right: standard BI monthly TCO (6-month label amortization)."
    ) in texts


def test_cli_renders_three_deterministic_publication_pngs(tmp_path):
    pytest.importorskip("matplotlib")
    command = [sys.executable, str(SCRIPT), "--root", str(ROOT), "--out-dir", str(tmp_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    expected = {
        "pareto_accuracy_cost.png": (2024, 1144),
        "latency_l4_vs_h100.png": (2464, 1056),
        "routing_and_tco.png": (2596, 1078),
    }
    originals = {}
    assert {p.name for p in tmp_path.iterdir()} == set(expected)
    for name, dimensions in expected.items():
        content = (tmp_path / name).read_bytes()
        assert content[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(content) > 30000
        width, height = struct.unpack(">II", content[16:24])
        assert abs(width - dimensions[0]) <= 1 and abs(height - dimensions[1]) <= 1
        originals[name] = content
    repeated = subprocess.run(command, capture_output=True, text=True, check=False)
    assert repeated.returncode == 0, repeated.stderr
    assert {name: (tmp_path / name).read_bytes() for name in expected} == originals
