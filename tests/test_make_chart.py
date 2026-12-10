"""Checks for scripts/make_chart.py. CPU only.

The numbers are checked without matplotlib. The drawing test runs only where matplotlib is
installed, and checks that the plotted points are the numbers from summarize().
"""
import glob
import json
import os
import statistics

import pytest

import make_chart as mc

RESULTS = os.path.join(mc.REPO, "evidence", "session-b", "results", "controlled", "heldout")


def made_up_runs(skip=None):
    runs = []
    for arm, *_ in mc.ARMS:
        for level in mc.LEVELS:
            for seed in range(mc.SEEDS):
                if (arm, level, seed) == skip:
                    continue
                runs.append({"arm": arm, "level": level, "seed": seed,
                             "median_tpot_ms": 10.0 + seed, "median_ttft_ms": 100.0 + 10 * seed})
    return runs


def test_summary_is_low_middle_high_of_the_three_seeds():
    summary = mc.summarize(made_up_runs())
    assert summary["tpot"]["k3"]["heavy"] == (10.0, 11.0, 12.0)
    assert summary["ttft"]["off"]["light"] == (100.0, 110.0, 120.0)


def test_a_missing_seed_stops_it():
    with pytest.raises(mc.ChartError, match="dynamic at moderate"):
        mc.summarize(made_up_runs(skip=("dynamic", "moderate", 1)))


def test_a_file_that_is_not_held_out_is_refused(tmp_path):
    path = tmp_path / "v.json"
    path.write_text(json.dumps({"workload": "profile", "complete": True, "runs": []}))
    with pytest.raises(mc.ChartError):
        mc.load(str(path))


def test_the_committed_numbers_match_the_raw_result_files():
    # Recompute every point from the benchmark's own result files, not from the verdict file.
    summary = mc.summarize(mc.load(mc.VERDICTS)["runs"])
    for arm, *_ in mc.ARMS:
        for level in mc.LEVELS:
            files = sorted(glob.glob(os.path.join(RESULTS, f"heldout_measured_{arm}_s*_{level}.json")))
            assert len(files) == mc.SEEDS
            raw = [json.load(open(f)) for f in files]
            for name, key in mc.METRICS.items():
                values = [r[key] for r in raw]
                assert summary[name][arm][level] == pytest.approx(
                    (min(values), statistics.median(values), max(values)))


def test_the_chart_plots_the_summary(tmp_path):
    pytest.importorskip("matplotlib")
    record = mc.load(mc.VERDICTS)
    summary = mc.summarize(record["runs"])
    out = tmp_path / "chart.png"
    fig = mc.draw(summary, record["rates"], str(out))
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    for ax, name in zip(fig.axes[:2], ["tpot", "ttft"]):
        # errorbar() keeps the series name on its container; lines[0] is the line through the points.
        lines = {c.get_label(): c.lines[0] for c in ax.containers}
        for arm, label, *_ in mc.ARMS:
            plotted = list(lines[label].get_ydata())
            assert plotted == [summary[name][arm][level][1] for level in mc.LEVELS]
