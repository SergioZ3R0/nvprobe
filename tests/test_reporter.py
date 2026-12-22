"""Tests for the HTML report UI features (theme, sorting, print, filter)."""

from nvprobe.reporter import (
    _chart_burn,
    _chart_hpcg,
    _chart_hpl,
    _chart_memtest,
    _chart_stream,
    _chart_utilization,
    _render_benchmark_tables,
    _render_comparison_html,
    _render_html,
)


def _sample_results() -> list[dict]:
    return [
        {
            "benchmark": "bandwidth",
            "gpu_index": 0,
            "gpu_model": "RTX 4070",
            "precision": "fp32",
            "batch_size": 1,
            "success": True,
            "elapsed_seconds": 1.2,
            "metrics": {"h2d": {"16": {"mean": 500.0}}},
        }
    ]


def _render_main() -> str:
    run = {"name": "test-run", "created_at": "2026-01-01T00:00:00"}
    env_info = {
        "driver_version": "600.00",
        "cuda_version": "13.0",
        "gpus": [
            {
                "index": 0,
                "model": "RTX 4070",
                "memory_total_mb": 12282,
                "clock_sm_mhz": 2500,
                "clock_mem_mhz": 10501,
                "power_limit_w": 200,
                "ecc_mode": "N/A",
                "pcie_gen": 4,
                "pcie_width": 16,
                "nvlink_active_links": None,
            }
        ],
    }
    return _render_html("Test Report", run, _sample_results(), env_info, {})


def test_theme_init_runs_in_head() -> None:
    """Theme init script must be in <head> to avoid a flash on load."""
    html = _render_main()
    head = html.split("</head>")[0]
    assert "nvprobe-theme" in head
    assert "data-theme" in head


def test_report_embeds_logo_and_favicon() -> None:
    """Report must self-contain the sidebar logo and the browser tab icon."""
    html = _render_main()
    assert (
        '<link rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,' in html
    )
    assert '<img src="data:image/svg+xml;base64,' in html
    assert 'src="nvprobe.svg"' not in html


def test_sidebar_toggle_present() -> None:
    """Report must include the collapsible sidebar toggle."""
    html = _render_main()
    assert 'id="sidebar-toggle"' in html
    assert "sidebar-collapsed" in html


def test_sortable_tables_present() -> None:
    """Tables must be marked sortable and the sort script included."""
    html = _render_main()
    assert 'table class="sortable"' in html
    assert "table.sortable" in html
    assert "sortable-th" in html


def test_results_filter_present() -> None:
    """Results section includes a filter input and wrapper."""
    html = _render_main()
    assert 'id="results-filter"' in html
    assert 'id="results-tables"' in html


def test_print_support_present() -> None:
    """Report includes print button, print styles and beforeprint handler."""
    html = _render_main()
    assert 'id="print-btn"' in html
    assert "window.print()" in html
    assert "@media print" in html
    assert "beforeprint" in html


def test_benchmark_tables_are_sortable() -> None:
    html = _render_benchmark_tables(_sample_results())
    assert '<table class="sortable">' in html


def test_comparison_report_has_print_and_sortable() -> None:
    run_a = {"name": "run-a", "created_at": "2026-01-01T00:00:00"}
    run_b = {"name": "run-b", "created_at": "2026-01-02T00:00:00"}
    html = _render_comparison_html(
        run_a, _sample_results(), {}, run_b, _sample_results(), {}
    )
    assert "@media print" in html
    assert 'id="print-btn"' in html
    assert "table.sortable" in html
    assert 'table class="sortable"' in html
    assert (
        '<link rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,' in html
    )


def test_light_theme_uses_darker_green_accent() -> None:
    """Light theme must replace neon green with a readable dark green."""
    html = _render_main()
    assert "--accent: #0B7A3E" in html
    assert "'#39FF88', '#0B7A3E'" in html  # chart palette swap
    assert "'#C7D2DC', '#111827'" in html  # chart labels: light grey -> near black


def test_series_palette_has_12_distinct_colors() -> None:
    """Series palette must have 12 distinct colours, all mapped for light mode."""
    from nvprobe.reporter import SERIES_COLORS

    assert len(SERIES_COLORS) == 12
    assert len(set(SERIES_COLORS)) == 12
    html = _render_main()
    for colour in SERIES_COLORS:
        assert colour in html


def test_line_chart_colour_per_gpu_and_precision_dashes() -> None:
    """Line charts map colour to GPU and line style (solid/dashed) to precision."""
    from nvprobe.reporter import _chart_line_with_filters

    results = []
    for gpu in range(2):
        for prec, scale in [("fp16", 2.0), ("fp32", 1.0)]:
            results.append(
                {
                    "gpu_index": gpu,
                    "precision": prec,
                    "metrics": {
                        "matmul": {
                            "512": {"gflops": 100.0 * scale},
                            "1024": {"gflops": 200.0 * scale},
                        }
                    },
                }
            )
    html = _chart_line_with_filters(
        results, "matmul", "Matrix", "Size", "GFLOPS", "gflops", "GFLOPS"
    )
    # GPU 0 -> SERIES_COLORS[0] (#39FF88), GPU 1 -> SERIES_COLORS[1] (#5CB8FF)
    assert '"#39FF88"' in html
    assert '"#5CB8FF"' in html
    assert '"borderDash": [8, 4]' in html  # fp16 dashed
    assert '"borderDash": []' in html  # fp32 solid


def test_memtest_chart_has_gpu_selector() -> None:
    """Memtest chart must offer a GPU selector instead of 56 mixed bars."""
    results = [
        {
            "benchmark": "memtest",
            "gpu_index": 0,
            "gpu_model": "RTX 4070",
            "success": True,
            "metrics": {"solid_0x00": {"errors": 0, "bandwidth_gbs": 500.0}},
        },
        {
            "benchmark": "memtest",
            "gpu_index": 1,
            "gpu_model": "RTX 4090",
            "success": True,
            "metrics": {"solid_0x00": {"errors": 1, "bandwidth_gbs": 900.0}},
        },
    ]
    html = _chart_memtest(results)
    assert 'id="memtest-gpu"' in html
    assert "memtestRender" in html
    assert "GPU 0 (RTX 4070)" in html
    assert "GPU 1 (RTX 4090)" in html


def test_print_css_constrains_chart_height() -> None:
    """Printed charts must be capped in height and not stay neon on white."""
    html = _render_main()
    assert "max-height: 85mm" in html
    assert "invert(1) hue-rotate(180deg)" in html


def test_stream_chart_handles_size_keyed_metrics() -> None:
    """STREAM chart must read the real metrics shape: {size: {op: stats}}."""
    results = [
        {
            "benchmark": "stream",
            "gpu_index": 0,
            "gpu_model": "RTX 4070",
            "success": True,
            "metrics": {
                "10000000": {
                    "copy": {"mean": 500.0},
                    "scale": {"mean": 480.0},
                    "add": {"mean": 460.0},
                    "triad": {"mean": 450.0},
                }
            },
        }
    ]
    html = _chart_stream(results)
    assert "ch-stream" in html
    assert "500.0" in html


def test_utilization_chart_uses_report_label_colour() -> None:
    """GPU utilization chart must use the high-contrast chart label colour."""
    results = [
        {
            "benchmark": "burn",
            "gpu_index": 0,
            "gpu_model": "RTX 4070",
            "success": True,
            "metrics": {
                "time_series": [
                    {"t": 0, "gpu_util": 10, "mem_util": 5},
                    {"t": 1, "gpu_util": 95, "mem_util": 20},
                ]
            },
        },
        {
            "benchmark": "burn",
            "gpu_index": 1,
            "gpu_model": "RTX 4090",
            "success": True,
            "metrics": {
                "time_series": [
                    {"t": 0, "gpu_util": 15, "mem_util": 6},
                    {"t": 1, "gpu_util": 99, "mem_util": 25},
                ]
            },
        },
    ]
    html = _chart_utilization(results)
    assert "ch-util" in html
    assert 'id="utilization-gpu"' in html
    assert "utilizationRender" in html
    assert "GPU 0 (RTX 4070)" in html
    assert "GPU 1 (RTX 4090)" in html
    assert "#C7D2DC" in html  # CHART_LABEL
    assert "#7C8791" not in html  # old MUTED low-contrast labels


def test_burn_chart_has_gpu_selector() -> None:
    """Burn clock chart must let the user switch GPU and restore its series."""
    results = [
        {
            "benchmark": "burn",
            "gpu_index": 0,
            "gpu_model": "RTX 4070",
            "success": True,
            "metrics": {
                "time_series": [
                    {"t": 0, "sm": 2500, "mem": 10500, "temp": 50},
                    {"t": 1, "sm": 2450, "mem": 10500, "temp": 55},
                ]
            },
        },
        {
            "benchmark": "burn",
            "gpu_index": 7,
            "gpu_model": "B200",
            "success": True,
            "metrics": {
                "time_series": [
                    {"t": 0, "sm": 1800, "mem": 4000, "temp": 45},
                    {"t": 1, "sm": 1780, "mem": 4000, "temp": 47},
                ]
            },
        },
    ]
    html = _chart_burn(results)
    assert "ch-burn" in html
    assert 'id="burn-gpu"' in html
    assert "burnRender" in html
    assert "GPU 0 (RTX 4070)" in html
    assert "GPU 7 (B200)" in html
    assert "GPU ' + gpu + ' SM Clock" in html


def test_hpl_and_hpcg_charts_have_gpu_selector() -> None:
    """HPL/HPCG charts must have an All GPUs/each GPU dropdown."""
    hpl_results = [
        {
            "benchmark": "hpl",
            "gpu_index": gi,
            "gpu_model": model,
            "success": True,
            "metrics": {"gflops": 1000.0 * (gi + 1), "problem_size": 4096},
        }
        for gi, model in [(4, "A100"), (7, "B200")]
    ]
    hpl = _chart_hpl(hpl_results)
    assert "ch-hpl" in hpl
    assert 'id="hpl-gpu"' in hpl
    assert "hplRender" in hpl
    assert "All GPUs" in hpl
    assert "GPU 4 (A100)" in hpl
    assert "GPU 7 (B200)" in hpl

    hpcg_results = [
        {
            "benchmark": "hpcg",
            "gpu_index": gi,
            "gpu_model": model,
            "success": True,
            "metrics": {"gflops": 200.0 * (gi + 1), "grid_size": 256},
        }
        for gi, model in [(4, "A100"), (7, "B200")]
    ]
    hpcg = _chart_hpcg(hpcg_results)
    assert "ch-hpcg" in hpcg
    assert 'id="hpcg-gpu"' in hpcg
    assert "hpcgRender" in hpcg
    assert "All GPUs" in hpcg
    assert "GPU 4 (A100)" in hpcg
    assert "GPU 7 (B200)" in hpcg


def test_legend_filter_keeps_user_hidden_entries_clickable() -> None:
    """Legend filter must only hide auto-hidden datasets, not user-hidden ones."""
    html = _render_main()
    assert "nvAutoHidden" in html
    assert "return !(ds && ds.nvAutoHidden);" in html
    assert "return !item.hidden;" not in html
