import json
import runpy
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/render_charts.py"


def chart_api():
    return runpy.run_path(str(SCRIPT))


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
    assert data["tco"]["SFT Arm 5 ($15/ex SME)"][-1] == 23100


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
def test_chart_loader_accepts_zero_cost_and_boundary_timeout_rates(tmp_path, rate):
    results = tmp_path / "results"
    results.mkdir()
    manifest = json.loads((ROOT / "results/ledger_manifest.json").read_text())
    entry = next(e for e in manifest["ledgers"]
                 if e["split"] == "sealed_test" and e["arms"] == ["arm4_frontier"])
    entry["summary"].update(total_cost_usd=0, timeout_rate=rate, sql_timeout_rate=rate)
    (results / "ledger_manifest.json").write_text(json.dumps(manifest))
    row = chart_api()["load_chart_data"](tmp_path)["sealed_test"]["Arm 4 v3"]
    assert row["unit_cost_usd"] == 0
    assert row["sql_timeouts"] == (0 if rate == 0 else 1534)


def test_chart_loader_needs_only_the_compact_ledger_manifest(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "ledger_manifest.json").write_bytes(
        (ROOT / "results/ledger_manifest.json").read_bytes())
    assert chart_api()["load_chart_data"](tmp_path) == chart_api()["load_chart_data"](ROOT)


@pytest.fixture
def chart_figures(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    figures = {}

    def capture_figure(figure, path, **kwargs):
        figures[Path(path).name] = figure

    monkeypatch.setattr(Figure, "savefig", capture_figure)
    chart_api()["render_charts"](ROOT, tmp_path)
    return figures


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
    assert "L4: USD 0.000222/s; H100: USD 0.001097/s." in footnote
    assert "$" not in footnote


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
