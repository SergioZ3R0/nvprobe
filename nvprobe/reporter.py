"""HTML report generator, self-contained reports with Chart.js interactive charts."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

from nvprobe.db import Database

# ── Design tokens (same as landing page) ──
ACCENT = "#39FF88"
ACCENT_WARN = "#FFB020"
ACCENT_FAIL = "#FF5C5C"
BG = "#0B0E10"
SURFACE = "#14181B"
TEXT = "#E8ECEF"
MUTED = "#7C8791"
CHART_LABEL = "#C7D2DC"
BORDER = "rgba(255,255,255,0.08)"
SIDEBAR_BG = "#0B0E10"
RADIUS = "8px"

SERIES_COLORS = [
    ACCENT,
    "#5CB8FF",
    ACCENT_WARN,
    "#FF7CB8",
    "#B87CFF",
    "#7CFFF0",
    "#FF9F43",
    "#A3E635",
    "#FF6B6B",
    "#7C9CFF",
    "#FFE066",
    "#E879F9",
]


def _logo_data_uri() -> str:
    """Return the nvProbe logo SVG as a data URI so reports stay self-contained."""
    try:
        raw = (Path(__file__).parent / "nvprobe.svg").read_bytes()
    except OSError:
        return ""
    return "data:image/svg+xml;base64," + base64.b64encode(raw).decode("ascii")


# ── Report UI assets (theme, print, sortable tables, sidebar) ──

# Runs in <head> before the page is drawn so a saved light theme never flashes dark.
_THEME_INIT_SCRIPT = """<script>
(function () {
  try {
    if (localStorage.getItem('nvprobe-theme') === 'light') {
      document.documentElement.setAttribute('data-theme', 'light');
    }
  } catch (e) {}
})();
</script>"""

_SORT_CSS = """
th.sortable-th { cursor: pointer; user-select: none; }
th.sortable-th .sort-mark { display: inline-block; margin-left: 0.4em; font-size: 0.85em; opacity: 0.35; }
th.sortable-th:hover .sort-mark { opacity: 0.8; }
th.sortable-th[data-sort] .sort-mark { opacity: 1; }
@media print { th.sortable-th .sort-mark { display: none; } }
"""

_PRINT_CSS = """
@page { size: A4 portrait; margin: 12mm; }
@media print {
  html, body { background: #fff !important; color: #111827 !important;
    -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  :root, html[data-theme] {
    --bg: #FFFFFF; --surface: #FFFFFF; --text: #111827; --muted: #4B5563;
    --border: rgba(0,0,0,0.15); --accent: #0B7A3E; --accent-warn: #B45309; --accent-fail: #B91C1C;
  }
  .sidebar, #sidebar-toggle, .sidebar-actions, #print-btn, #theme-toggle,
  .search-input, .chart-toolbar, .theme-btn-compare { display: none !important; }
  .main-content, body.sidebar-collapsed .main-content {
    margin-left: 0 !important; padding: 0 !important; max-width: none !important;
  }
  .chart { break-inside: avoid; margin: 0.4rem 0; }
  .chart summary { padding: 0.3rem 0.5rem; }
  .chart-inner { padding: 0.3rem 0.5rem; max-width: none; margin: 0; }
  .chart-inner canvas { display: block; margin: 0 auto; max-width: 100% !important;
    max-height: 85mm !important; width: auto !important; height: auto !important; }
  /* Dark-theme canvases keep neon colours; map them to a light-friendly palette. */
  html:not([data-theme="light"]) canvas { filter: invert(1) hue-rotate(180deg) brightness(0.92) saturate(0.85); }
  .env-card, tr { break-inside: avoid; }
  h2, h3 { break-after: avoid; }
  table { font-size: 0.8em; }
  footer { border-top-color: #ccc; }
}
"""

# Wrap the Chart.js constructor so every chart is recolored for the active
# theme at creation time, and recreated when the theme is toggled (Canvas does
# not support CSS variables, and chart.update() does not refresh cached
# element colours).
_CHART_WRAPPER_SCRIPT = r"""<script>
(function () {
  var RealChart = window.Chart;
  if (!RealChart) return;
  var PALETTE = [
    ['#39FF88', '#0B7A3E'],
    ['#FFB020', '#B45309'],
    ['#FF5C5C', '#B91C1C'],
    ['#7C8791', '#4B5563'],
    ['#C7D2DC', '#111827'],
    ['#E8ECEF', '#111827'],
    ['#14181B', '#FFFFFF'],
    ['#1A1D21', '#FFFFFF'],
    ['#5CB8FF', '#1D6FB8'],
    ['#FF7CB8', '#B83280'],
    ['#B87CFF', '#6D28D9'],
    ['#7CFFF0', '#0E7490'],
    ['#FF9F43', '#C2410C'],
    ['#A3E635', '#4D7C0F'],
    ['#FF6B6B', '#B91C1C'],
    ['#7C9CFF', '#3730A3'],
    ['#FFE066', '#854D0E'],
    ['#E879F9', '#A21CAF'],
    ['rgba(255,255,255,0.04)', 'rgba(0,0,0,0.07)'],
    ['rgba(255,255,255,0.08)', 'rgba(0,0,0,0.15)']
  ];
  function mapColours(text, toLight) {
    var out = text;
    for (var i = 0; i < PALETTE.length; i++) {
      var pair = PALETTE[i];
      var from = toLight ? pair[0] : pair[1];
      var to = toLight ? pair[1] : pair[0];
      if (out.indexOf(from) !== -1) out = out.split(from).join(to);
    }
    return out;
  }
  function recolour(node, toLight) {
    if (!node || typeof node !== 'object') return;
    for (var key in node) {
      if (!Object.prototype.hasOwnProperty.call(node, key)) continue;
      var val = node[key];
      if (typeof val === 'string') node[key] = mapColours(val, toLight);
      else if (val && typeof val === 'object') recolour(val, toLight);
    }
  }
  function isLight() {
    return document.documentElement.getAttribute('data-theme') === 'light';
  }
  window.__nvCharts = [];
  var byCanvas = new WeakMap();
  function NvChart(ctx, cfg) {
    var canvas = ctx && ctx.canvas ? ctx.canvas : (ctx && ctx.getContext ? ctx : null);
    if (canvas) {
      // A filter/dropdown re-render creates a new chart on the same canvas; the
      // old one may have been replaced by a theme-change recreation meanwhile.
      var prev = byCanvas.get(canvas);
      if (prev && prev.chart && prev.chart.canvas) prev.chart.destroy();
    }
    var light = isLight();
    if (light) recolour(cfg, true);
    var chart = new RealChart(ctx, cfg);
    if (canvas) {
      var entry = byCanvas.get(canvas);
      if (entry) {
        entry.chart = chart;
        entry.cfg = cfg;
        entry.light = light;
      } else {
        entry = { chart: chart, cfg: cfg, light: light };
        byCanvas.set(canvas, entry);
        window.__nvCharts.push(entry);
      }
    } else {
      window.__nvCharts.push({ chart: chart, cfg: cfg, light: light });
    }
    return chart;
  }
  NvChart.prototype = RealChart.prototype;
  window.Chart = NvChart;

  // Make destroy() idempotent: filter scripts still hold references to the
  // chart instances recreated by a theme change and call destroy() on them.
  var realDestroy = RealChart.prototype.destroy;
  RealChart.prototype.destroy = function () {
    if (!this.canvas) return;
    return realDestroy.call(this);
  };

  // Hide entries for hidden datasets from the legend (less clutter with many
  // GPUs/series; visibility is controlled from the chart toolbar dropdowns).
  try {
    RealChart.defaults.plugins.legend.labels.filter = function (item, chartData) {
      if (!item.hidden) return true;
      var ds = chartData && chartData.datasets ? chartData.datasets[item.datasetIndex] : null;
      // Keep entries hidden by the user clickable (so they can be restored);
      // only hide datasets switched off programmatically by a toolbar filter.
      return !(ds && ds.nvAutoHidden);
    };
  } catch (e) {}

  window.__npApplyChartTheme = function (toLight) {
    (window.__nvCharts || []).forEach(function (entry) {
      if (!entry.chart || !entry.chart.canvas) return;
      if (entry.light === toLight) return;
      recolour(entry.cfg, toLight);
      var canvas = entry.chart.canvas;
      entry.chart.destroy();
      entry.chart = new RealChart(canvas, entry.cfg);
      entry.light = toLight;
    });
  };
})();
</script>"""

_SORT_SCRIPT = r"""<script>
(function () {
  function cellText(td) {
    var summary = td.querySelector('details > summary');
    return (summary || td).textContent.replace(/[\u2195\u25b2\u25bc]/g, '').trim();
  }
  function cellValue(td) {
    if (!td) return null;
    var text = cellText(td);
    if (text === '' || text === '\u2014' || text === '-') return null;
    var plain = text.replace(/[,\s%]/g, '');
    if (/^[-+]?\d+(\.\d+)?$/.test(plain)) return parseFloat(plain);
    return text.toLowerCase();
  }
  document.querySelectorAll('table.sortable').forEach(function (table) {
    var headRow = table.querySelector('tr');
    if (!headRow) return;
    var heads = headRow.querySelectorAll('th');
    if (!heads.length) return;
    heads.forEach(function (th, index) {
      th.classList.add('sortable-th');
      var mark = document.createElement('span');
      mark.className = 'sort-mark';
      mark.textContent = '\u2195';
      th.appendChild(mark);
      th.addEventListener('click', function () {
        var rows = Array.prototype.slice.call(table.querySelectorAll('tr')).slice(1);
        if (!rows.length) return;
        var values = rows.map(function (r) { return cellValue(r.cells[index]); });
        var numeric = values.some(function (v) { return typeof v === 'number'; });
        var asc = th.dataset.sort ? th.dataset.sort !== 'asc' : !numeric;
        var order = rows.map(function (_, i) { return i; });
        order.sort(function (a, b) {
          var x = values[a], y = values[b];
          if (x === null || y === null) return x === y ? a - b : (x === null ? 1 : -1);
          var c = (typeof x === 'number' && typeof y === 'number')
            ? x - y : String(x).localeCompare(String(y));
          return (asc ? c : -c) || a - b;
        });
        order.forEach(function (i) { table.appendChild(rows[i]); });
        heads.forEach(function (h) {
          delete h.dataset.sort;
          var m = h.querySelector('.sort-mark');
          if (m) m.textContent = '\u2195';
        });
        th.dataset.sort = asc ? 'asc' : 'desc';
        mark.textContent = asc ? '\u25b2' : '\u25bc';
      });
    });
  });
})();
</script>"""

_REPORT_SCRIPT = r"""<script>
(function () {
  var html = document.documentElement;

  function applyChartTheme(toLight) {
    if (window.__npApplyChartTheme) window.__npApplyChartTheme(toLight);
  }
  function setLightTheme(light) {
    if (light) html.setAttribute('data-theme', 'light');
    else html.removeAttribute('data-theme');
    applyChartTheme(light);
  }
  applyChartTheme(html.getAttribute('data-theme') === 'light');

  // Theme toggle (dark is the default; light is opt-in via data-theme)
  var themeBtn = document.getElementById('theme-toggle');
  if (themeBtn) {
    themeBtn.addEventListener('click', function () {
      var light = html.getAttribute('data-theme') !== 'light';
      setLightTheme(light);
      try { localStorage.setItem('nvprobe-theme', light ? 'light' : 'dark'); } catch (e) {}
    });
  }

  // Collapsible sidebar (state remembered in localStorage)
  var sideBtn = document.getElementById('sidebar-toggle');
  if (sideBtn) {
    function setCollapsed(c) {
      document.body.classList.toggle('sidebar-collapsed', c);
      sideBtn.setAttribute('aria-expanded', c ? 'false' : 'true');
    }
    try {
      if (localStorage.getItem('nvprobe-sidebar-collapsed') === '1') setCollapsed(true);
    } catch (e) {}
    sideBtn.addEventListener('click', function () {
      var c = !document.body.classList.contains('sidebar-collapsed');
      setCollapsed(c);
      try { localStorage.setItem('nvprobe-sidebar-collapsed', c ? '1' : '0'); } catch (e) {}
    });
  }

  // Sidebar scroll spy
  var links = document.querySelectorAll('.sidebar-link[href^="#"]');
  var sections = document.querySelectorAll('.main-content h2[id]');
  if (links.length && sections.length && 'IntersectionObserver' in window) {
    var byId = {};
    links.forEach(function (a) { byId[a.getAttribute('href').slice(1)] = a; });
    function activate(id) {
      links.forEach(function (a) {
        a.classList.toggle('active', a.getAttribute('href') === '#' + id);
      });
    }
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting && byId[entry.target.id]) activate(entry.target.id);
      });
    }, { rootMargin: '-15% 0px -70% 0px' });
    sections.forEach(function (s) { observer.observe(s); });
    links.forEach(function (a) {
      a.addEventListener('click', function () { activate(a.getAttribute('href').slice(1)); });
    });
  }

  // Print / Save as PDF: open collapsed charts first, restore afterwards
  var opened = [];
  var printing = false;
  function preparePrint() {
    if (printing) return;
    printing = true;
    opened = [];
    document.querySelectorAll('details.chart:not([open])').forEach(function (d) {
      d.setAttribute('open', '');
      opened.push(d);
    });
  }
  function finishPrint() {
    if (!printing) return;
    printing = false;
    opened.forEach(function (d) { d.removeAttribute('open'); });
    opened = [];
  }
  var printBtn = document.getElementById('print-btn');
  if (printBtn) {
    printBtn.addEventListener('click', function () {
      preparePrint();
      window.print();
    });
  }
  window.addEventListener('beforeprint', preparePrint);
  window.addEventListener('afterprint', finishPrint);

  // Results filter
  var filter = document.getElementById('results-filter');
  if (filter) {
    filter.addEventListener('input', function () {
      var q = filter.value.toLowerCase().trim();
      document.querySelectorAll('#results-tables table.sortable').forEach(function (table) {
        var rows = table.querySelectorAll('tr');
        var visible = 0;
        for (var i = 1; i < rows.length; i++) {
          var hit = !q || rows[i].textContent.toLowerCase().indexOf(q) !== -1;
          rows[i].style.display = hit ? '' : 'none';
          if (hit) visible++;
        }
        var show = visible > 0 || !q;
        table.style.display = show ? '' : 'none';
        var h3 = table.previousElementSibling;
        if (h3 && h3.tagName === 'H3') h3.style.display = show ? '' : 'none';
      });
    });
  }
})();
</script>"""


def _parse_metrics(metrics_raw: str | dict) -> dict[str, Any]:
    """Parse metrics from JSON string or dict."""
    if isinstance(metrics_raw, dict):
        return metrics_raw
    try:
        return json.loads(metrics_raw)
    except (json.JSONDecodeError, TypeError):
        return {}


def _extract_val(v: Any, key: str = "mean") -> float:
    """Extract a scalar from value that may be a dict with stats or a bare number."""
    if isinstance(v, dict):
        return float(v.get(key, v.get("mean", 0)))
    return float(v)


def _moving_average(vals: list[float], window: int) -> list[float]:
    """Compute simple moving average (centered)."""
    if len(vals) < window or window < 2:
        return list(vals)
    half = window // 2
    result = []
    for i in range(len(vals)):
        start = max(0, i - half)
        end = min(len(vals), i + half + 1)
        result.append(sum(vals[start:end]) / (end - start))
    return result


# ── Helper: render a Chart.js chart ──

_CHART_COUNTER = 0


def _chart_canvas(
    chart_type: str,
    data: dict,
    options: dict,
    title: str,
    *,
    open: bool = True,
    aspect_ratio: float = 1.6,
) -> str:
    """Return a <details>/<canvas>/<script> block rendering the given Chart.js config."""
    global _CHART_COUNTER
    _CHART_COUNTER += 1
    chart_id = f"c{_CHART_COUNTER}"

    data_json = json.dumps(data)
    options.setdefault("responsive", True)
    options.setdefault("maintainAspectRatio", True)
    options["aspectRatio"] = aspect_ratio
    opts_json = json.dumps(options)

    return f"""<details class="chart" {"open" if open else ""}>
<summary>{title}</summary>
<div class="chart-inner">
  <canvas id="{chart_id}"></canvas>
</div>
</details>
<script>
(function(){{
  var el = document.getElementById('{chart_id}');
  if (!el || !window.Chart) return;
  new Chart(el.getContext('2d'), {{
    type: '{chart_type}',
    data: {data_json},
    options: {opts_json}
  }});
}})();
</script>"""


def _chart_default_opts(title_label: str = "") -> dict:
    """Return default Chart.js options for the dark theme."""
    return {
        "responsive": True,
        "maintainAspectRatio": True,
        "aspectRatio": 1.6,
        "plugins": {
            "legend": {
                "labels": {
                    "color": CHART_LABEL,
                    "font": {
                        "family": "IBM Plex Mono, JetBrains Mono, Fira Code, monospace",
                        "size": 12,
                    },
                    "boxWidth": 14,
                    "padding": 14,
                }
            },
            "tooltip": {
                "enabled": True,
                "backgroundColor": SURFACE,
                "titleFont": {
                    "family": "IBM Plex Mono, JetBrains Mono, Fira Code, monospace",
                    "size": 13,
                },
                "bodyFont": {
                    "family": "IBM Plex Mono, JetBrains Mono, Fira Code, monospace",
                    "size": 12,
                },
                "borderColor": BORDER,
                "borderWidth": 1,
                "padding": 10,
                "cornerRadius": 6,
                "titleColor": TEXT,
                "bodyColor": TEXT,
            },
        },
        "scales": {
            "x": {
                "grid": {"color": "rgba(255,255,255,0.04)"},
                "ticks": {
                    "color": CHART_LABEL,
                    "font": {
                        "family": "IBM Plex Mono, JetBrains Mono, Fira Code, monospace",
                        "size": 11,
                    },
                },
            },
            "y": {
                "grid": {"color": "rgba(255,255,255,0.04)"},
                "ticks": {
                    "color": CHART_LABEL,
                    "font": {
                        "family": "IBM Plex Mono, JetBrains Mono, Fira Code, monospace",
                        "size": 11,
                    },
                },
            },
        },
    }


# ── Chart generators ──


def _chart_bandwidth(results: list[dict[str, Any]]) -> str:
    """Bandwidth bar chart with GPU + transfer type dropdowns."""
    grouped: dict[str, dict] = {}
    for r in results:
        metrics = _parse_metrics(r.get("metrics", "{}"))
        key = f"GPU {r['gpu_index']} ({r['gpu_model']})"
        if "h2d" in metrics:
            grouped[key] = metrics

    if not grouped:
        return ""

    gpu_names = list(grouped.keys())
    sizes = list(list(grouped.values())[0].get("h2d", {}).keys())
    n_sizes = len(sizes)
    if n_sizes == 0:
        return ""

    datasets = []
    trace_info: list[list[int | str]] = []
    for i, (gpu, data) in enumerate(grouped.items()):
        for ti, (ttype, cname) in enumerate(
            [("h2d", "H2D"), ("d2h", "D2H"), ("d2d", "D2D")]
        ):
            vals = [_extract_val(v, "mean") for v in data.get(ttype, {}).values()]
            if not vals:
                continue
            color = SERIES_COLORS[i % len(SERIES_COLORS)]
            datasets.append(
                {
                    "label": f"{gpu} {cname}",
                    "data": vals,
                    "backgroundColor": color + "99",
                    "borderColor": color,
                    "borderWidth": 1,
                    "borderRadius": 2,
                    "hidden": ttype != "h2d",
                    "gpu_idx": i,
                    "ttype": ttype,
                }
            )
            trace_info.append([i, ttype])

    n_traces = len(trace_info)

    def _vis_gpu(gpu_idx: int):
        return [gi == gpu_idx for gi, _ in trace_info]

    def _vis_transfer(ttype: str):
        return [tt == ttype for _, tt in trace_info]

    # Build HTML + JS with filter logic
    chart_id = "ch-bw"
    datasets_json = json.dumps(datasets)

    filter_script = f"""
<script>
(function() {{
  var chartInstance = null;
  var bwData = {datasets_json};

  function renderBandwidth(filterGpu, filterTransfer) {{
    var ds = bwData.map(function(d, i) {{
      var show = true;
      if (filterGpu !== -1 && d.gpu_idx !== filterGpu) show = false;
      if (filterTransfer && d.ttype !== filterTransfer) show = false;
      return Object.assign({{}}, d, {{hidden: !show, nvAutoHidden: !show}});
    }});
    var ctx = document.getElementById('{chart_id}');
    if (!ctx || !window.Chart) return;
    if (chartInstance) chartInstance.destroy();
    chartInstance = new Chart(ctx.getContext('2d'), {{
      type: 'bar',
      data: {{
        labels: {json.dumps(sizes)},
        datasets: ds,
      }},
      options: Object.assign({{}}, {json.dumps(_chart_default_opts())}, {{
        plugins: {{
          legend: {{ labels: {{ color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}}, boxWidth: 14, padding: 14 }} }},
          tooltip: {{
            enabled: true,
            backgroundColor: '{SURFACE}',
            titleFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 13}},
            bodyFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}},
            borderColor: '{BORDER}',
            borderWidth: 1,
            padding: 10,
            cornerRadius: 6,
            titleColor: '{TEXT}',
            bodyColor: '{TEXT}',
            callbacks: {{
              label: function(ctx) {{ return ctx.parsed.y.toFixed(1) + ' GB/s'; }}
            }}
          }}
        }},
        scales: {{
          x: {{ stacked: false, grid: {{color: 'rgba(255,255,255,0.04)'}}, ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}} }},
          y: {{ beginAtZero: true, grid: {{color: 'rgba(255,255,255,0.04)'}}, ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}} }},
        }},
      }})
    }});
  }}

  renderBandwidth(-1, 'h2d');
  window.bwFilterGpu = function(idx) {{ renderBandwidth(idx, document.getElementById('bw-transfer').value); }};
  window.bwFilterTransfer = function(ttype) {{ renderBandwidth(parseInt(document.getElementById('bw-gpu').value), ttype); }};
}})();
</script>"""

    gpu_opts = "".join(
        f'<option value="{i}">GPU {i}</option>' for i in range(len(gpu_names))
    )
    transfer_opts = "".join(
        f'<option value="{t}" {"selected" if t == "h2d" else ""}>{l}</option>'
        for t, l in [("h2d", "H2D"), ("d2h", "D2H"), ("d2d", "D2D")]
    )

    return f"""<details class="chart" open>
<summary>Memory Bandwidth</summary>
<div class="chart-toolbar">
  <label>GPU: <select id="bw-gpu" onchange="bwFilterGpu(parseInt(this.value))">
    <option value="-1">All GPUs</option>
    {gpu_opts}
  </select></label>
  <label>Transfer: <select id="bw-transfer" onchange="bwFilterTransfer(this.value)">
    {transfer_opts}
  </select></label>
</div>
<div class="chart-inner">
  <canvas id="{chart_id}"></canvas>
</div>
</details>
{filter_script}"""


def _chart_stream(results: list[dict[str, Any]]) -> str:
    """STREAM benchmark bar chart with GPU + Operation type dropdowns."""
    grouped: dict[str, dict] = {}
    for r in results:
        metrics = _parse_metrics(r.get("metrics", "{}"))
        key = f"GPU {r['gpu_index']} ({r['gpu_model']})"
        if any(isinstance(d, dict) and "copy" in d for d in metrics.values()):
            grouped[key] = metrics

    if not grouped:
        return ""

    gpu_names = list(grouped.keys())
    first = next(iter(grouped.values()))
    sizes = sorted(
        [s for s, d in first.items() if isinstance(d, dict) and "copy" in d],
        key=lambda s: int(s),
    )
    n_sizes = len(sizes)
    if n_sizes == 0:
        return ""

    op_types = [
        ("copy", "COPY"),
        ("scale", "SCALE"),
        ("add", "ADD"),
        ("triad", "TRIAD"),
    ]

    datasets = []
    trace_info: list[list[int | str]] = []
    for i, (gpu, data) in enumerate(grouped.items()):
        for op, label in op_types:
            vals = [_extract_val(data.get(s, {}).get(op, {}), "mean") for s in sizes]
            if not any(vals):
                continue
            color = SERIES_COLORS[i % len(SERIES_COLORS)]
            datasets.append(
                {
                    "label": f"{gpu} {label}",
                    "data": vals,
                    "backgroundColor": color + "99",
                    "borderColor": color,
                    "borderWidth": 1,
                    "borderRadius": 2,
                    "hidden": op != "copy",
                    "gpu_idx": i,
                    "op": op,
                }
            )
            trace_info.append([i, op])

    chart_id = "ch-stream"
    datasets_json = json.dumps(datasets)

    filter_script = f"""
<script>
(function() {{
  var chartInstance = null;
  var streamData = {datasets_json};

  function renderStream(filterGpu, filterOp) {{
    var ds = streamData.map(function(d) {{
      var show = true;
      if (filterGpu !== -1 && d.gpu_idx !== filterGpu) show = false;
      if (filterOp && d.op !== filterOp) show = false;
      return Object.assign({{}}, d, {{hidden: !show, nvAutoHidden: !show}});
    }});
    var ctx = document.getElementById('{chart_id}');
    if (!ctx || !window.Chart) return;
    if (chartInstance) chartInstance.destroy();
    chartInstance = new Chart(ctx.getContext('2d'), {{
      type: 'bar',
      data: {{
        labels: {json.dumps(sizes)},
        datasets: ds,
      }},
      options: Object.assign({{}}, {json.dumps(_chart_default_opts())}, {{
        plugins: {{
          legend: {{ labels: {{ color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}}, boxWidth: 14, padding: 14 }} }},
          tooltip: {{
            enabled: true,
            backgroundColor: '{SURFACE}',
            titleFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 13}},
            bodyFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}},
            borderColor: '{BORDER}',
            borderWidth: 1,
            padding: 10,
            cornerRadius: 6,
            titleColor: '{TEXT}',
            bodyColor: '{TEXT}',
            callbacks: {{
              label: function(ctx) {{ return ctx.parsed.y.toFixed(1) + ' GB/s'; }}
            }}
          }}
        }},
        scales: {{
          x: {{ stacked: false, grid: {{color: 'rgba(255,255,255,0.04)'}}, ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}} }},
          y: {{ beginAtZero: true, grid: {{color: 'rgba(255,255,255,0.04)'}}, ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}} }},
        }},
      }})
    }});
  }}

  renderStream(-1, 'copy');
  window.streamFilterGpu = function(idx) {{ renderStream(idx, document.getElementById('stream-op').value); }};
  window.streamFilterOp = function(op) {{ renderStream(parseInt(document.getElementById('stream-gpu').value), op); }};
}})();
</script>"""

    gpu_opts = "".join(
        f'<option value="{i}">GPU {i}</option>' for i in range(len(gpu_names))
    )
    op_opts = "".join(
        f'<option value="{op}" {"selected" if op == "copy" else ""}>{label}</option>'
        for op, label in op_types
    )

    return f"""<details class="chart" open>
<summary>STREAM — Sustainable Memory Bandwidth</summary>
<div class="chart-toolbar">
  <label>GPU: <select id="stream-gpu" onchange="streamFilterGpu(parseInt(this.value))">
    <option value="-1">All GPUs</option>
    {gpu_opts}
  </select></label>
  <label>Operation: <select id="stream-op" onchange="streamFilterOp(this.value)">
    {op_opts}
  </select></label>
</div>
<div class="chart-inner">
  <canvas id="{chart_id}"></canvas>
</div>
</details>
{filter_script}"""


def _chart_line_with_filters(
    results: list[dict[str, Any]],
    benchmark_key: str,
    title: str,
    xlabel: str,
    ylabel: str,
    value_key: str = "gflops",
    unit: str = "GFLOPS",
) -> str:
    """Line chart with GPU + Precision dropdowns, smoothing, and glow."""
    raw: list[tuple[int, str, dict]] = []
    for r in results:
        metrics = _parse_metrics(r.get("metrics", "{}"))
        data = metrics.get(benchmark_key, {})
        if data:
            raw.append((r["gpu_index"], r["precision"], data))

    if not raw:
        return ""

    all_sizes = sorted(set(int(k) for _, _, d in raw for k in d.keys()))
    gpu_indices = sorted(set(gi for gi, _, _ in raw))
    precisions = sorted(set(p for _, p, _ in raw))

    precision_dashes: dict[str, list[int]] = {
        "fp32": [],
        "fp16": [8, 4],
        "bf16": [8, 4],
        "int8": [2, 4],
        "fp8": [2, 4],
    }

    datasets = []
    trace_meta: list[list[int | str]] = []
    for i, (gpu_idx, prec, data) in enumerate(raw):
        sizes = sorted(int(k) for k in data.keys())
        vals = [data[str(s)].get(value_key, 0) for s in sizes]
        smooth = _moving_average(vals, max(3, len(vals) // 8))
        # Colour identifies the GPU; line style (solid/dashed) the precision.
        gpu_pos = gpu_indices.index(gpu_idx)
        color = SERIES_COLORS[gpu_pos % len(SERIES_COLORS)]
        dash = precision_dashes.get(prec.lower())
        if dash is None:
            dash = [6, 4] if precisions.index(prec) % 2 else []
        datasets.append(
            {
                "label": f"GPU {gpu_idx} ({prec})",
                "data": smooth,
                "borderColor": color,
                "backgroundColor": color + "0f",
                "fill": True,
                "tension": 0.3,
                "pointRadius": 3,
                "pointBackgroundColor": color,
                "pointBorderColor": color,
                "pointHoverRadius": 5,
                "borderWidth": 2,
                "borderDash": dash,
                "borderDashOffset": 0,
                "gpu_idx": gpu_idx,
                "precision": prec,
            }
        )
        trace_meta.append([gpu_idx, prec])

    chart_id = f"ch-{benchmark_key}"
    fn_id = benchmark_key
    datasets_json = json.dumps(datasets)
    sizes_json = json.dumps(all_sizes)
    xlabel_js = json.dumps(xlabel)
    ylabel_js = json.dumps(ylabel)
    unit_js = json.dumps(unit)

    filter_script = f"""
<script>
(function() {{
  var chartInstance = null;
  var lineData = {datasets_json};

  function renderLine(filterGpu, filterPrec) {{
    var ds = lineData.map(function(d) {{
      var show = true;
      if (filterGpu !== -1 && d.gpu_idx !== filterGpu) show = false;
      if (filterPrec !== 'all' && d.precision !== filterPrec) show = false;
      return Object.assign({{}}, d, {{hidden: !show, nvAutoHidden: !show}});
    }});
    var ctx = document.getElementById('{chart_id}');
    if (!ctx || !window.Chart) return;
    if (chartInstance) chartInstance.destroy();
    chartInstance = new Chart(ctx.getContext('2d'), {{
      type: 'line',
      data: {{ labels: {sizes_json}, datasets: ds }},
      options: Object.assign({{}}, {json.dumps(_chart_default_opts())}, {{
        plugins: {{
          legend: {{ labels: {{ color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}}, boxWidth: 14, padding: 14 }} }},
          tooltip: {{
            enabled: true,
            backgroundColor: '{SURFACE}',
            titleFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 13}},
            bodyFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}},
            borderColor: '{BORDER}',
            borderWidth: 1,
            padding: 10,
            cornerRadius: 6,
            titleColor: '{TEXT}',
            bodyColor: '{TEXT}',
            callbacks: {{
              label: function(ctx) {{ return ctx.parsed.y.toFixed(1) + ' {unit_js}'; }}
            }}
          }}
        }},
        scales: {{
          x: {{ title: {{ display: true, text: {xlabel_js}, color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}} }}, grid: {{color: 'rgba(255,255,255,0.04)'}}, ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}} }},
          y: {{ title: {{ display: true, text: {ylabel_js}, color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}} }}, beginAtZero: true, grid: {{color: 'rgba(255,255,255,0.04)'}}, ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}} }},
        }},
      }})
    }});
  }}

  renderLine(-1, 'all');
  window['filterGpu_{fn_id}'] = function(idx) {{ renderLine(parseInt(idx), document.getElementById('{chart_id}-prec').value); }};
  window['filterPrec_{fn_id}'] = function(p) {{ renderLine(parseInt(document.getElementById('{chart_id}-gpu').value), p); }};
}})();
</script>"""

    gpu_opts = "".join(f'<option value="{gi}">GPU {gi}</option>' for gi in gpu_indices)
    prec_opts = "".join(
        f'<option value="{p}" {"selected" if p == precisions[0] else ""}>{p}</option>'
        for p in precisions
    )

    return f"""<details class="chart" open>
<summary>{title}</summary>
<div class="chart-toolbar">
  <label>GPU: <select id="{chart_id}-gpu" onchange="filterGpu_{fn_id}(this.value)">
    <option value="-1">All GPUs</option>
    {gpu_opts}
  </select></label>
  <label>Precision: <select id="{chart_id}-prec" onchange="filterPrec_{fn_id}(this.value)">
    <option value="all">All</option>
    {prec_opts}
  </select></label>
</div>
<div class="chart-inner">
  <canvas id="{chart_id}"></canvas>
</div>
</details>
{filter_script}"""


def _chart_matmul(results: list[dict[str, Any]]) -> str:
    return _chart_line_with_filters(
        results,
        "matmul",
        "Matrix Multiplication Performance",
        "Matrix Size (N×N)",
        "GFLOPS",
        "gflops",
        "GFLOPS",
    )


def _chart_tiled_matmul(results: list[dict[str, Any]]) -> str:
    return _chart_line_with_filters(
        results,
        "tiled_matmul",
        "Tiled MatMul (Shared Memory)",
        "Matrix Size (N×N)",
        "GFLOPS",
        "gflops",
        "GFLOPS",
    )


def _chart_attention(results: list[dict[str, Any]]) -> str:
    return _chart_line_with_filters(
        results,
        "attention",
        "Scaled Dot-Product Attention",
        "Sequence Length",
        "TFLOPS",
        "tflops",
        "TFLOPS",
    )


def _chart_sized_bar(
    data: list[tuple[int, str, int, float]],
    *,
    chart_id: str,
    selector_id: str,
    render_fn: str,
    title: str,
) -> str:
    """Grouped GFLOPS bar chart per size with an All GPUs/each GPU selector."""
    if not data:
        return ""

    gpu_models: dict[int, str] = {}
    per_gpu: dict[int, dict[int, float]] = {}
    for gpu_idx, model, size, value in data:
        gpu_models.setdefault(gpu_idx, model)
        per_gpu.setdefault(gpu_idx, {})[size] = value

    gpu_ids = sorted(per_gpu)
    all_sizes = sorted({d[2] for d in data})
    datasets = []
    for pos, gpu_idx in enumerate(gpu_ids):
        color = SERIES_COLORS[pos % len(SERIES_COLORS)]
        size_map = per_gpu[gpu_idx]
        datasets.append(
            {
                "label": f"GPU {gpu_idx} ({gpu_models[gpu_idx]})",
                "data": [size_map.get(s, 0) for s in all_sizes],
                "backgroundColor": color + "99",
                "borderColor": color,
                "borderWidth": 1,
                "borderRadius": 2,
                "gpu_idx": gpu_idx,
            }
        )

    options = {
        **_chart_default_opts(),
        "aspectRatio": 1.8,
        "scales": {
            "x": {
                "grid": {"color": "rgba(255,255,255,0.04)"},
                "ticks": {
                    "color": CHART_LABEL,
                    "font": {"family": "'IBM Plex Mono', monospace", "size": 11},
                },
            },
            "y": {
                "beginAtZero": True,
                "title": {
                    "display": True,
                    "text": "GFLOPS",
                    "color": CHART_LABEL,
                    "font": {"family": "'IBM Plex Mono', monospace", "size": 12},
                },
                "grid": {"color": "rgba(255,255,255,0.04)"},
                "ticks": {
                    "color": CHART_LABEL,
                    "font": {"family": "'IBM Plex Mono', monospace", "size": 11},
                },
            },
        },
    }
    gpu_opts = "".join(
        f'<option value="{gi}">GPU {gi} ({html.escape(gpu_models[gi])})</option>'
        for gi in gpu_ids
    )
    datasets_json = json.dumps(datasets)
    sizes_json = json.dumps([str(s) for s in all_sizes])
    options_json = json.dumps(options)

    return f"""<details class="chart" open>
<summary>{title}</summary>
<div class="chart-toolbar">
  <label>GPU: <select id="{selector_id}" onchange="{render_fn}(parseInt(this.value))">
    <option value="-1" selected>All GPUs</option>
    {gpu_opts}
  </select></label>
</div>
<div class="chart-inner">
  <canvas id="{chart_id}"></canvas>
</div>
</details>
<script>
(function() {{
  var chartInstance = null;
  var allDatasets = {datasets_json};
  var labels = {sizes_json};
  function render(filterGpu) {{
    var ds = allDatasets.map(function (d) {{
      var show = filterGpu === -1 || d.gpu_idx === filterGpu;
      return Object.assign({{}}, d, {{hidden: !show, nvAutoHidden: !show}});
    }});
    var el = document.getElementById('{chart_id}');
    if (!el || !window.Chart) return;
    if (chartInstance) chartInstance.destroy();
    chartInstance = new Chart(el.getContext('2d'), {{
      type: 'bar',
      data: {{ labels: labels, datasets: ds }},
      options: {options_json}
    }});
  }}
  window.{render_fn} = render;
  render(-1);
}})();
</script>"""


def _chart_hpl(results: list[dict[str, Any]]) -> str:
    """HPL grouped bar chart per problem size with GPU selector."""
    data: list[tuple[int, str, int, float]] = []
    for r in results:
        if not r.get("success"):
            continue
        if r["benchmark"] != "hpl":
            continue
        metrics = _parse_metrics(r.get("metrics", "{}"))
        gflops = metrics.get("gflops")
        size = metrics.get("problem_size")
        if gflops and size:
            data.append(
                (
                    r["gpu_index"],
                    r["gpu_model"],
                    int(size),
                    float(gflops),
                )
            )

    return _chart_sized_bar(
        data,
        chart_id="ch-hpl",
        selector_id="hpl-gpu",
        render_fn="hplRender",
        title="HPL, High Performance Linpack",
    )


def _chart_hpcg(results: list[dict[str, Any]]) -> str:
    """HPCG grouped bar chart per grid size with GPU selector."""
    data: list[tuple[int, str, int, float]] = []
    for r in results:
        if not r.get("success"):
            continue
        if r["benchmark"] != "hpcg":
            continue
        metrics = _parse_metrics(r.get("metrics", "{}"))
        gflops = metrics.get("gflops")
        size = metrics.get("grid_size")
        if gflops and size:
            data.append(
                (
                    r["gpu_index"],
                    r["gpu_model"],
                    int(size),
                    float(gflops),
                )
            )

    return _chart_sized_bar(
        data,
        chart_id="ch-hpcg",
        selector_id="hpcg-gpu",
        render_fn="hpcgRender",
        title="HPCG — Conjugate Gradients",
    )


def _chart_mlperf(results: list[dict[str, Any]]) -> str:
    """MLPerf horizontal bar chart with accuracy annotation."""
    data: list[tuple[str, float, float | None]] = []
    for r in results:
        if not r.get("success"):
            continue
        if r["benchmark"] != "mlperf":
            continue
        metrics = _parse_metrics(r.get("metrics", "{}"))
        qps = metrics.get("queries_per_second")
        if qps:
            label = f"GPU {r['gpu_index']} ({r['gpu_model']})"
            scenario = metrics.get("scenario", "?")
            model = metrics.get("model", "?")
            acc = metrics.get("accuracy")
            data.append(
                (f"{label} {model} {scenario}", float(qps), float(acc) if acc else None)
            )

    if not data:
        return ""

    labels = [d[0] for d in data]
    vals = [d[1] for d in data]
    annotations = []
    for _, _, acc in data:
        annotations.append(f"{acc:.1f}%" if acc is not None else "")

    datasets = [
        {
            "label": "Throughput (qps)",
            "data": vals,
            "backgroundColor": [ACCENT + "99" for _ in vals],
            "borderColor": ACCENT,
            "borderWidth": 1,
            "borderRadius": 2,
        }
    ]

    chart_id = "ch-mlperf"
    labels_json = json.dumps(labels)
    vals_json = json.dumps(vals)
    annot_json = json.dumps(annotations)

    script = f"""
<script>
(function() {{
  var ctx = document.getElementById('{chart_id}');
  if (!ctx || !window.Chart) return;
  new Chart(ctx.getContext('2d'), {{
    type: 'bar',
    data: {{
      labels: {labels_json},
      datasets: [{{
        label: 'Throughput (qps)',
        data: {vals_json},
        backgroundColor: '{ACCENT}99',
        borderColor: '{ACCENT}',
        borderWidth: 1,
        borderRadius: 2,
      }}]
    }},
    options: Object.assign({{}}, {json.dumps(_chart_default_opts())}, {{
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: true,
      aspectRatio: 1.8,
      plugins: {{
        legend: {{ display: false }},
        tooltip: {{
          enabled: true,
          backgroundColor: '{SURFACE}',
          titleFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 13}},
          bodyFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}},
          borderColor: '{BORDER}',
          borderWidth: 1,
          padding: 10,
          cornerRadius: 6,
          callbacks: {{
            afterBody: function(items) {{
              var idx = items[0].dataIndex;
              var annots = {annot_json};
              return annots[idx] ? 'Accuracy: ' + annots[idx] : '';
            }}
          }}
        }},
      }},
      scales: {{
        x: {{ beginAtZero: true, title: {{display: true, text: 'Throughput (queries / second)', color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}}, grid: {{color: 'rgba(255,255,255,0.04)'}}, ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}} }},
        y: {{ grid: {{color: 'rgba(255,255,255,0.04)'}}, ticks: {{color: '{TEXT}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}} }},
      }},
    }})
  }});
}})();
</script>"""

    return f"""<details class="chart" open>
<summary>MLPerf Inference — Throughput & Accuracy</summary>
<div class="chart-inner">
  <canvas id="{chart_id}"></canvas>
</div>
</details>
{script}"""


def _chart_memtest(results: list[dict[str, Any]]) -> str:
    """Memtest bar chart: errors per pattern, with a GPU selector."""
    gpus: dict[int, str] = {}
    per_gpu: dict[str, dict[str, Any]] = {}
    for r in results:
        if not r.get("success"):
            continue
        if r["benchmark"] != "memtest":
            continue
        gi = r["gpu_index"]
        if gi in gpus:
            continue
        metrics = _parse_metrics(r.get("metrics", "{}"))
        patterns = {
            k: v for k, v in metrics.items() if isinstance(v, dict) and "errors" in v
        }
        if not patterns:
            continue
        names = sorted(patterns)
        gpus[gi] = r["gpu_model"]
        per_gpu[str(gi)] = {
            "labels": names,
            "errors": [patterns[p].get("errors", 0) for p in names],
        }

    if not per_gpu:
        return ""

    gpu_ids = sorted(gpus)
    default_gpu = gpu_ids[0]
    gpu_opts = "".join(
        f'<option value="{gi}" {"selected" if gi == default_gpu else ""}>'
        f"GPU {gi} ({gpus[gi]})</option>"
        for gi in gpu_ids
    )
    per_gpu_json = json.dumps(per_gpu)

    return f"""<details class="chart" open>
<summary>Memtest — VRAM Integrity</summary>
<div class="chart-toolbar">
  <label>GPU: <select id="memtest-gpu" onchange="memtestRender(parseInt(this.value))">
    {gpu_opts}
  </select></label>
</div>
<div class="chart-inner">
  <canvas id="ch-memtest"></canvas>
</div>
</details>
<script>
(function() {{
  var chartInstance = null;
  var memtestData = {per_gpu_json};

  function memtestRender(gpu) {{
    var data = memtestData[String(gpu)];
    if (!data) return;
    var ctx = document.getElementById('ch-memtest');
    if (!ctx || !window.Chart) return;
    if (chartInstance) chartInstance.destroy();
    chartInstance = new Chart(ctx.getContext('2d'), {{
      type: 'bar',
      data: {{
        labels: data.labels,
        datasets: [
          {{
            label: 'Errors',
            data: data.errors,
            backgroundColor: '{ACCENT_FAIL}99',
            borderColor: '{ACCENT_FAIL}',
            borderWidth: 1,
            borderRadius: 2,
          }},
        ]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: true,
        aspectRatio: 1.8,
        plugins: {{
          legend: {{ display: false }},
          tooltip: {{
            backgroundColor: '#1A1D21',
            titleFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 13}},
            bodyFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}},
            borderColor: '{BORDER}',
            borderWidth: 1,
            padding: 10,
            cornerRadius: 6,
            titleColor: '{TEXT}',
            bodyColor: '{TEXT}',
          }},
        }},
        scales: {{
          x: {{ grid: {{color: 'rgba(255,255,255,0.04)'}}, ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}, maxRotation: 45}} }},
          y: {{ beginAtZero: true, title: {{display: true, text: 'Errors', color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}}}}, grid: {{color: 'rgba(255,255,255,0.04)'}}, ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}} }},
        }},
      }}
    }});
  }}

  window.memtestRender = memtestRender;
  memtestRender({default_gpu});
}})();
</script>"""


def _chart_burn(results: list[dict[str, Any]]) -> str:
    """Burn test time-series chart per GPU: SM/MEM clocks and temperature."""
    burn_data: dict[str, dict[str, Any]] = {}
    gpu_models: dict[int, str] = {}
    for r in results:
        if not r.get("success"):
            continue
        if r["benchmark"] != "burn":
            continue
        gpu_idx = r["gpu_index"]
        if str(gpu_idx) in burn_data:
            continue
        metrics = _parse_metrics(r.get("metrics", "{}"))
        ts = metrics.get("time_series", [])
        if not ts:
            continue
        gpu_models[gpu_idx] = r.get("gpu_model", "unknown")
        burn_data[str(gpu_idx)] = {
            "t": [p["t"] for p in ts],
            "sm": [p.get("sm") for p in ts],
            "mem": [p.get("mem") for p in ts],
            "temp": [p.get("temp") for p in ts],
        }

    if not burn_data:
        return ""

    gpu_ids = sorted(gpu_models)
    default_gpu = gpu_ids[0]
    gpu_opts = "".join(
        f'<option value="{gi}" {"selected" if gi == default_gpu else ""}>'
        f"GPU {gi} ({html.escape(gpu_models[gi])})</option>"
        for gi in gpu_ids
    )
    burn_json = json.dumps(burn_data)

    return f"""<details class="chart" open>
<summary>Burn — Sustained Clock Stability</summary>
<div class="chart-toolbar">
  <label>GPU: <select id="burn-gpu" onchange="burnRender(parseInt(this.value))">
    {gpu_opts}
  </select></label>
</div>
<div class="chart-inner">
  <canvas id="ch-burn"></canvas>
</div>
</details>
<script>
(function() {{
  var chartInstance = null;
  var burnData = {burn_json};

  function burnRender(gpu) {{
    var data = burnData[String(gpu)];
    if (!data) return;
    var ctx = document.getElementById('ch-burn');
    if (!ctx || !window.Chart) return;
    if (chartInstance) chartInstance.destroy();
    chartInstance = new Chart(ctx.getContext('2d'), {{
      type: 'line',
      data: {{
        labels: data.t,
        datasets: [
          {{
            label: 'GPU ' + gpu + ' SM Clock',
            data: data.sm,
            borderColor: '{ACCENT}',
            backgroundColor: 'transparent',
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.1,
            yAxisID: 'y',
          }},
          {{
            label: 'GPU ' + gpu + ' Mem Clock',
            data: data.mem,
            borderColor: '{ACCENT_WARN}',
            backgroundColor: 'transparent',
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.1,
            yAxisID: 'y',
          }},
          {{
            label: 'Temperature (°C)',
            data: data.temp,
            borderColor: '{ACCENT_FAIL}',
            backgroundColor: 'transparent',
            borderWidth: 1.5,
            borderDash: [4, 4],
            pointRadius: 0,
            tension: 0.2,
            yAxisID: 'y1',
          }},
        ]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: true,
        aspectRatio: 1.8,
        interaction: {{
          mode: 'index',
          intersect: false,
        }},
        plugins: {{
          legend: {{ labels: {{ color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}}, boxWidth: 14, padding: 12 }} }},
          tooltip: {{
            backgroundColor: '#1A1D21',
            titleFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 13}},
            bodyFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}},
            borderColor: '{BORDER}',
            borderWidth: 1,
            padding: 10,
            cornerRadius: 6,
            titleColor: '{TEXT}',
            bodyColor: '{TEXT}',
          }},
        }},
        scales: {{
          x: {{
            title: {{display: true, text: 'Time (s)', color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}}}},
            grid: {{color: 'rgba(255,255,255,0.04)'}},
            ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}},
          }},
          y: {{
            title: {{display: true, text: 'Clock (MHz)', color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}}}},
            grid: {{color: 'rgba(255,255,255,0.04)'}},
            ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}},
          }},
          y1: {{
            position: 'right',
            title: {{display: true, text: 'Temp (°C)', color: '{ACCENT_FAIL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}}}},
            grid: {{display: false}},
            ticks: {{color: '{ACCENT_FAIL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}},
          }},
        }},
      }}
    }});
  }}

  window.burnRender = burnRender;
  burnRender({default_gpu});
}})();
</script>"""


def _chart_utilization(results: list[dict[str, Any]]) -> str:
    """Burn test GPU/memory utilization time-series chart per GPU (percent)."""
    util_data: dict[str, dict[str, Any]] = {}
    gpu_models: dict[int, str] = {}
    for r in results:
        if not r.get("success"):
            continue
        if r["benchmark"] != "burn":
            continue
        gpu_idx = r["gpu_index"]
        if str(gpu_idx) in util_data:
            continue
        metrics = _parse_metrics(r.get("metrics", "{}"))
        ts = metrics.get("time_series", [])
        if not ts:
            continue
        if not any(
            p.get("gpu_util") is not None or p.get("mem_util") is not None for p in ts
        ):
            continue
        gpu_models[gpu_idx] = r.get("gpu_model", "unknown")
        util_data[str(gpu_idx)] = {
            "t": [p["t"] for p in ts],
            "gpu": [p.get("gpu_util") for p in ts],
            "mem": [p.get("mem_util") for p in ts],
        }

    if not util_data:
        return ""

    gpu_ids = sorted(gpu_models)
    default_gpu = gpu_ids[0]
    gpu_opts = "".join(
        f'<option value="{gi}" {"selected" if gi == default_gpu else ""}>'
        f"GPU {gi} ({html.escape(gpu_models[gi])})</option>"
        for gi in gpu_ids
    )
    util_json = json.dumps(util_data)

    return f"""<details class="chart" open>
<summary>Burn — GPU Utilization</summary>
<div class="chart-toolbar">
  <label>GPU: <select id="utilization-gpu" onchange="utilizationRender(parseInt(this.value))">
    {gpu_opts}
  </select></label>
</div>
<div class="chart-inner">
  <canvas id="ch-util"></canvas>
</div>
</details>
<script>
(function() {{
  var chartInstance = null;
  var utilData = {util_json};

  function utilizationRender(gpu) {{
    var data = utilData[String(gpu)];
    if (!data) return;
    var ctx = document.getElementById('ch-util');
    if (!ctx || !window.Chart) return;
    if (chartInstance) chartInstance.destroy();
    chartInstance = new Chart(ctx.getContext('2d'), {{
      type: 'line',
      data: {{
        labels: data.t,
        datasets: [
          {{
            label: 'GPU ' + gpu + ' Utilization (%)',
            data: data.gpu,
            borderColor: '{ACCENT}',
            backgroundColor: 'transparent',
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.1,
            yAxisID: 'y',
          }},
          {{
            label: 'GPU ' + gpu + ' Memory Utilization (%)',
            data: data.mem,
            borderColor: '{ACCENT_WARN}',
            backgroundColor: 'transparent',
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.1,
            yAxisID: 'y',
          }},
        ]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: true,
        aspectRatio: 1.8,
        interaction: {{
          mode: 'index',
          intersect: false,
        }},
        plugins: {{
          legend: {{ labels: {{ color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}}, boxWidth: 14, padding: 12 }} }},
          tooltip: {{
            enabled: true,
            backgroundColor: '{SURFACE}',
            titleFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 13}},
            bodyFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}},
            borderColor: '{BORDER}',
            borderWidth: 1,
            padding: 10,
            cornerRadius: 6,
            titleColor: '{TEXT}',
            bodyColor: '{TEXT}',
          }},
        }},
        scales: {{
          x: {{
            title: {{display: true, text: 'Time (s)', color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}}}},
            grid: {{color: 'rgba(255,255,255,0.04)'}},
            ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}},
          }},
          y: {{
            min: 0,
            max: 100,
            title: {{display: true, text: 'Utilization (%)', color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}}}},
            grid: {{color: 'rgba(255,255,255,0.04)'}},
            ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}},
          }},
        }},
      }}
    }});
  }}

  window.utilizationRender = utilizationRender;
  utilizationRender({default_gpu});
}})();
</script>"""


def _chart_summary(results: list[dict[str, Any]]) -> str:
    """Summary dashboard: pass/fail per benchmark + avg performance."""
    bench_stats: dict[str, dict[str, Any]] = {}
    for r in results:
        name = r["benchmark"]
        if name not in bench_stats:
            bench_stats[name] = {"total": 0, "passed": 0, "gflops": []}
        bench_stats[name]["total"] += 1
        if r.get("success"):
            bench_stats[name]["passed"] += 1
            metrics = _parse_metrics(r.get("metrics", "{}"))
            gflops = metrics.get("gflops")
            if gflops is not None:
                bench_stats[name]["gflops"].append(float(gflops))
            elif metrics.get("tflops") is not None:
                bench_stats[name]["gflops"].append(float(metrics["tflops"]) * 1000)

    if not bench_stats:
        return ""

    names = list(bench_stats.keys())
    passed = [bench_stats[n]["passed"] for n in names]
    failed = [bench_stats[n]["total"] - bench_stats[n]["passed"] for n in names]

    perf_names = []
    perf_vals = []
    for n in names:
        vals = bench_stats[n]["gflops"]
        if vals:
            perf_names.append(n)
            perf_vals.append(sum(vals) / len(vals))

    # Pass/fail bar chart
    pass_fail_data = {
        "labels": names,
        "datasets": [
            {
                "label": "Passed",
                "data": passed,
                "backgroundColor": ACCENT + "99",
                "borderColor": ACCENT,
                "borderWidth": 1,
                "borderRadius": 2,
            },
            {
                "label": "Failed",
                "data": failed,
                "backgroundColor": ACCENT_FAIL + "99",
                "borderColor": ACCENT_FAIL,
                "borderWidth": 1,
                "borderRadius": 2,
            },
        ],
    }

    pass_fail_html = _chart_canvas(
        "bar",
        pass_fail_data,
        {
            **_chart_default_opts(),
            "plugins": {
                **_chart_default_opts()["plugins"],
                "legend": {
                    "labels": {
                        "color": CHART_LABEL,
                        "font": {"family": "'IBM Plex Mono', monospace", "size": 12},
                    }
                },
            },
            "scales": {
                "x": {
                    "grid": {"color": "rgba(255,255,255,0.04)"},
                    "ticks": {
                        "color": CHART_LABEL,
                        "font": {"family": "'IBM Plex Mono', monospace", "size": 11},
                    },
                },
                "y": {
                    "beginAtZero": True,
                    "title": {
                        "display": True,
                        "text": "Run Count",
                        "color": CHART_LABEL,
                        "font": {"family": "'IBM Plex Mono', monospace", "size": 12},
                    },
                    "grid": {"color": "rgba(255,255,255,0.04)"},
                    "ticks": {
                        "color": CHART_LABEL,
                        "font": {"family": "'IBM Plex Mono', monospace", "size": 11},
                    },
                },
            },
        },
        title="Pass / Fail by Benchmark",
        aspect_ratio=1.8,
    )

    if not perf_names:
        return pass_fail_html + '<p class="no-data">No performance data available.</p>'

    # Avg performance horizontal bar
    perf_data = {
        "labels": perf_names,
        "datasets": [
            {
                "label": "Avg GFLOPS",
                "data": perf_vals,
                "backgroundColor": [
                    SERIES_COLORS[i % len(SERIES_COLORS)] + "99"
                    for i in range(len(perf_names))
                ],
                "borderColor": [
                    SERIES_COLORS[i % len(SERIES_COLORS)]
                    for i in range(len(perf_names))
                ],
                "borderWidth": 1,
                "borderRadius": 2,
            }
        ],
    }

    perf_html = _chart_canvas(
        "bar",
        perf_data,
        {
            **_chart_default_opts(),
            "indexAxis": "y",
            "plugins": {
                **_chart_default_opts()["plugins"],
                "legend": {"display": False},
            },
            "scales": {
                "x": {
                    "beginAtZero": True,
                    "title": {
                        "display": True,
                        "text": "Avg GFLOPS",
                        "color": CHART_LABEL,
                        "font": {"family": "'IBM Plex Mono', monospace", "size": 12},
                    },
                    "grid": {"color": "rgba(255,255,255,0.04)"},
                    "ticks": {
                        "color": CHART_LABEL,
                        "font": {"family": "'IBM Plex Mono', monospace", "size": 11},
                    },
                },
                "y": {
                    "grid": {"color": "rgba(255,255,255,0.04)"},
                    "ticks": {
                        "color": TEXT,
                        "font": {"family": "'IBM Plex Mono', monospace", "size": 11},
                    },
                },
            },
        },
        title="Average Performance by Benchmark",
        aspect_ratio=1.8,
    )

    return pass_fail_html + "\n" + perf_html


# ── Main report HTML template ──


def generate_report(
    results_dir: Path,
    output_dir: Path,
    title: str | None = None,
    run_id: int | None = None,
) -> Path:
    """Generate a full HTML report from benchmark results."""
    db_path = results_dir / "benchmarks.db"
    if not db_path.exists():
        raise FileNotFoundError(f"No benchmark database found at {db_path}")

    with Database(db_path) as db:
        runs = db.get_runs()
        if not runs:
            raise ValueError("No runs found in database")

        if run_id is not None:
            target_run = next((r for r in runs if r["id"] == run_id), None)
            if target_run is None:
                raise ValueError(
                    f"Run ID {run_id} not found. Use 'nvprobe list' to see available runs."
                )
            latest_run = target_run
        else:
            latest_run = runs[0]
        results = db.get_results(latest_run["id"])
        env_info = json.loads(latest_run.get("environment") or "{}")

    report_title = title or f"nvProbe Report — {latest_run['name']}"

    run_id_actual = latest_run["id"]
    run_dir = output_dir / f"run-{run_id_actual}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Generate charts
    charts: dict[str, str] = {}
    for name, func in [
        ("summary", _chart_summary),
        ("bandwidth", _chart_bandwidth),
        ("stream", _chart_stream),
        ("burn", _chart_burn),
        ("utilization", _chart_utilization),
        ("memtest", _chart_memtest),
        ("matmul", _chart_matmul),
        ("tiled_matmul", _chart_tiled_matmul),
        ("attention", _chart_attention),
        ("hpl", _chart_hpl),
        ("hpcg", _chart_hpcg),
        ("mlperf", _chart_mlperf),
    ]:
        try:
            charts[name] = func(results)
        except Exception:
            charts[name] = ""

    # Copy logo to reports directory
    logo_src = Path(__file__).parent / "nvprobe.svg"
    logo_dst = run_dir / "nvprobe.svg"
    if logo_src.exists():
        import shutil

        shutil.copy2(logo_src, logo_dst)

    html = _render_html(
        report_title, latest_run, results, env_info, charts, logo_src.exists()
    )

    report_path = run_dir / "report.html"
    report_path.write_text(html, encoding="utf-8")

    # Also export CSV/JSON
    try:
        with Database(db_path) as db2:
            csv_path = db2.export_csv(latest_run["id"], run_dir / "results.csv")
            json_path = db2.export_json(latest_run["id"], run_dir / "results.json")
    except ValueError:
        pass

    return report_path


def generate_comparison(
    results_a: Path | None,
    results_b: Path | None,
    output_dir: Path,
    db_path: Path | None = None,
    run_id_a: int | None = None,
    run_id_b: int | None = None,
) -> Path:
    """Generate a comparison HTML report between two result sets.

    If db_path is provided with run_id_a/run_id_b, compare two runs within same DB.
    Otherwise, compare two directories each containing a benchmarks.db.
    """
    if db_path is not None and run_id_a is not None and run_id_b is not None:
        db_file = db_path / "benchmarks.db"
        with Database(db_file) as db:
            runs = db.get_runs()
            run_a = next((r for r in runs if r["id"] == run_id_a), None)
            run_b = next((r for r in runs if r["id"] == run_id_b), None)
            if run_a is None:
                raise ValueError(f"Run ID {run_id_a} not found")
            if run_b is None:
                raise ValueError(f"Run ID {run_id_b} not found")
            results_a_data = db.get_results(run_id_a)
            results_b_data = db.get_results(run_id_b)
            env_a = json.loads(run_a.get("environment") or "{}")
            env_b = json.loads(run_b.get("environment") or "{}")
    elif results_a is not None and results_b is not None:
        with (
            Database(results_a / "benchmarks.db") as db_a,
            Database(results_b / "benchmarks.db") as db_b,
        ):
            runs_a = db_a.get_runs()
            runs_b = db_b.get_runs()

            if not runs_a or not runs_b:
                raise ValueError("Both result sets must have at least one run")

            run_a = runs_a[0]
            run_b = runs_b[0]
            results_a_data = db_a.get_results(run_a["id"])
            results_b_data = db_b.get_results(run_b["id"])
            env_a = json.loads(run_a.get("environment") or "{}")
            env_b = json.loads(run_b.get("environment") or "{}")
    else:
        raise ValueError("Either --a/--b or --a-run/--b-run must be provided")

    html = _render_comparison_html(
        run_a, results_a_data, env_a, run_b, results_b_data, env_b
    )

    run_dir = output_dir / f"compare-run{run_a['id']}-vs-run{run_b['id']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path = run_dir / "comparison.html"
    report_path.write_text(html, encoding="utf-8")

    # Copy logo
    logo_src = Path(__file__).parent / "nvprobe.svg"
    if logo_src.exists():
        import shutil

        shutil.copy2(logo_src, run_dir / "nvprobe.svg")

    return report_path


def _render_html(
    title: str,
    run: dict[str, Any],
    results: list[dict[str, Any]],
    env_info: dict[str, Any],
    charts: dict[str, str],
    has_logo: bool = True,
) -> str:
    """Render the main report HTML with sidebar, charts, and tables."""
    gpus = env_info.get("gpus", [])
    gpu_rows = ""
    for g in gpus:
        sm = g.get("clock_sm_mhz")
        mem = g.get("clock_mem_mhz")
        pwr = g.get("power_limit_w")
        ecc = g.get("ecc_mode", "")
        gen = g.get("pcie_gen")
        width = g.get("pcie_width")
        nvlink = g.get("nvlink_active_links")
        gpu_rows += (
            f"<tr><td>{g['index']}</td><td>{g['model']}</td><td>{g['memory_total_mb']} MB</td>"
            f"<td>{sm if sm is not None else '—'} MHz</td>"
            f"<td>{mem if mem is not None else '—'} MHz</td>"
            f"<td>{pwr if pwr is not None else '—'} W</td>"
            f"<td>{ecc if ecc else '—'}</td>"
            f"<td>{f'Gen{gen} x{width}' if (gen and width) else '—'}</td>"
            f"<td>{nvlink if nvlink is not None else '—'}</td></tr>\n"
        )

    chart_html = ""
    _CHART_NAMES = [
        ("summary", "Summary Dashboard"),
        ("bandwidth", "Memory Bandwidth"),
        ("stream", "STREAM — Sustainable Memory Bandwidth"),
        ("burn", "Burn — Clock Stability"),
        ("utilization", "Burn — GPU Utilization"),
        ("memtest", "Memtest — VRAM Integrity"),
        ("matmul", "Matrix Multiplication"),
        ("tiled_matmul", "Tiled MatMul (Shared Memory)"),
        ("attention", "Scaled Dot-Product Attention"),
        ("hpl", "HPL — High Performance Linpack"),
        ("hpcg", "HPCG — Conjugate Gradients"),
        ("mlperf", "MLPerf Inference — Throughput"),
    ]
    for key, _label in _CHART_NAMES:
        content = charts.get(key)
        if content:
            chart_html += content + "\n"

    bench_tables = _render_benchmark_tables(results)

    logo_uri = _logo_data_uri()
    favicon_tag = (
        f'<link rel="icon" type="image/svg+xml" href="{logo_uri}">' if logo_uri else ""
    )
    logo_img = ""
    if has_logo:
        logo_src = logo_uri or "nvprobe.svg"
        logo_img = (
            f'<img src="{logo_src}" alt="nvProbe" '
            'style="width:72px;margin-bottom:0.5rem;">'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
{favicon_tag}
{_THEME_INIT_SCRIPT}
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
{_CHART_WRAPPER_SCRIPT}
<style>
:root {{
    --accent: {ACCENT};
    --accent-warn: {ACCENT_WARN};
    --accent-fail: {ACCENT_FAIL};
    --bg: {BG};
    --surface: {SURFACE};
    --text: {TEXT};
    --muted: {MUTED};
    --border: {BORDER};
    --sidebar-width: 220px;
    --radius: {RADIUS};
    --font-mono: 'IBM Plex Mono', 'JetBrains Mono', 'Fira Code', monospace;
    --font-sans: 'Inter', system-ui, -apple-system, sans-serif;
    --sidebar-bg: {SIDEBAR_BG};
    --sidebar-text: rgba(255,255,255,0.85);
    --sidebar-muted: rgba(255,255,255,0.4);
    --sidebar-border: rgba(255,255,255,0.08);
    --sidebar-hover: rgba(255,255,255,0.05);
    --sidebar-active: rgba(57,255,136,0.1);
    --sidebar-accent: {ACCENT};
}}
[data-theme="light"] {{
    --bg: #F8F9FA;
    --surface: #FFFFFF;
    --text: #1A1D21;
    --muted: #6B7280;
    --border: rgba(0,0,0,0.08);
    --accent: #0B7A3E;
    --accent-warn: #B45309;
    --accent-fail: #B91C1C;
}}
[data-theme="light"] tr:hover td {{ background: rgba(11,122,62,0.05); }}
[data-theme="light"] .chart summary:hover {{ background: rgba(11,122,62,0.05); }}
[data-theme="light"] .chart-toolbar {{ background: rgba(0,0,0,0.03); }}
[data-theme="light"] .badge-ok {{ background: rgba(11,122,62,0.10); }}
[data-theme="light"] .badge-fail {{ background: rgba(185,28,28,0.10); }}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
[id] {{ scroll-margin-top: 1.5rem; }}
body {{
    font-family: var(--font-sans);
    color: var(--text);
    line-height: 1.5;
    background: var(--bg);
}}
.sidebar {{
    position: fixed; top: 0; left: 0; bottom: 0;
    width: var(--sidebar-width); background: var(--sidebar-bg);
    display: flex; flex-direction: column; overflow: hidden; z-index: 200;
    border-right: 1px solid var(--sidebar-border);
}}
.sidebar-header {{
    padding: 1.2rem 1rem; border-bottom: 1px solid var(--sidebar-border); text-align: center;
}}
.sidebar-header svg,
.sidebar-header img {{ width: 72px; height: 72px; margin-bottom: 0.5rem; display: block; margin-left: auto; margin-right: auto; }}
.sidebar-title {{ font-size: 0.95rem; font-weight: 700; color: var(--sidebar-accent); font-family: var(--font-mono); letter-spacing: 0.02em; }}
.sidebar-subtitle {{ font-size: 0.65rem; color: var(--sidebar-muted); margin-top: 0.15rem; font-family: var(--font-mono); }}
.sidebar-section {{ padding: 0.8rem 1rem 0.3rem; font-size: 0.65rem; font-weight: 700;
    color: var(--sidebar-muted); text-transform: uppercase; letter-spacing: 0.08em; font-family: var(--font-mono); }}
.sidebar-link {{
    display: block; padding: 0.45rem 1rem; color: var(--sidebar-text);
    text-decoration: none; font-size: 0.82rem; font-family: var(--font-mono);
    border-left: 3px solid transparent;
    transition: background 0.12s, color 0.12s;
}}
.sidebar-link:hover {{ background: var(--sidebar-hover); color: var(--sidebar-text); }}
.sidebar-link.active {{ background: var(--sidebar-active); color: var(--sidebar-accent); border-left-color: var(--sidebar-accent); }}
.sidebar {{ transition: transform 0.2s ease; }}
.sidebar-toggle {{
    position: fixed; top: 0.45rem; left: calc(var(--sidebar-width) + 0.7rem); z-index: 300;
    width: 26px; height: 26px; display: inline-flex; align-items: center; justify-content: center;
    background: var(--surface); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; cursor: pointer; font-size: 0.85rem; line-height: 1;
    transition: left 0.2s ease, border-color 0.2s;
}}
.sidebar-toggle:hover {{ border-color: var(--accent); }}
.sidebar-actions {{ display: flex; border-top: 1px solid var(--sidebar-border); }}
.side-btn {{
    flex: 1; display: inline-flex; align-items: center; justify-content: center; gap: 0.4rem;
    background: none; border: none; color: var(--sidebar-muted); cursor: pointer;
    font-size: 0.75rem; padding: 0.6rem 0.5rem; font-family: var(--font-mono);
    transition: color .15s, background .15s;
}}
.side-btn:hover {{ color: var(--sidebar-text); background: var(--sidebar-hover); }}
.side-btn + .side-btn {{ border-left: 1px solid var(--sidebar-border); }}
.side-btn svg {{ width: 14px; height: 14px; }}
.side-btn .icon-moon {{ display: none; }}
[data-theme="light"] .side-btn .icon-sun {{ display: none; }}
[data-theme="light"] .side-btn .icon-moon {{ display: inline-flex; }}
body.sidebar-collapsed .sidebar {{ transform: translateX(-100%); }}
body.sidebar-collapsed .sidebar-toggle {{ left: 0.7rem; }}
body.sidebar-collapsed .main-content {{ margin-left: 0; padding-left: 2.75rem; }}
.main-content {{ margin-left: var(--sidebar-width); min-height: 100vh; padding: 2rem 2.5rem 4rem;
    transition: margin-left 0.2s ease; }}
h1 {{ font-size: 1.6rem; margin-bottom: 0.2rem; font-family: var(--font-mono); font-weight: 700; }}
h2 {{ font-size: 1.2rem; margin: 2rem 0 0.8rem; color: var(--accent); font-family: var(--font-mono);
    border-bottom: 1px solid var(--border); padding-bottom: 0.3rem; }}
h3 {{ font-size: 1rem; margin: 1.2rem 0 0.5rem; font-family: var(--font-mono); color: var(--accent); }}
.subtitle {{ color: var(--muted); margin-bottom: 1.5rem; font-size: 0.85rem; font-family: var(--font-mono); }}
table {{ width: 100%; border-collapse: collapse; margin: 0.8rem 0 1.5rem; background: var(--surface);
    border-radius: var(--radius); overflow: hidden; }}
th {{ background: var(--surface); color: var(--accent); padding: 0.6rem 0.8rem; text-align: left; font-size: 0.8rem;
    font-family: var(--font-mono); font-weight: 600; border-bottom: 1px solid var(--border); }}
td {{ padding: 0.5rem 0.8rem; border-bottom: 1px solid var(--border); font-size: 0.82rem; font-family: var(--font-mono); }}
tr:hover td {{ background: rgba(57,255,136,0.04); }}
.env-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 0.8rem; margin: 1rem 0; }}
.env-card {{ background: var(--surface); border-radius: var(--radius); padding: 0.8rem 1rem;
    border: 1px solid var(--border); }}
.env-card .label {{ font-size: 0.65rem; color: var(--muted); text-transform: uppercase; font-family: var(--font-mono); letter-spacing: 0.04em; }}
.env-card .value {{ font-size: 1.1rem; font-weight: 700; color: var(--accent); font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
.badge {{ display: inline-block; padding: 0.15rem 0.5rem; border-radius: 12px; font-size: 0.72rem; font-weight: 600; font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
.badge-ok {{ background: rgba(57,255,136,0.12); color: var(--accent); }}
.badge-fail {{ background: rgba(255,92,92,0.12); color: var(--accent-fail); }}
.chart {{ margin: 0.5rem 0; border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden; background: var(--surface); }}
.chart summary {{ padding: 0.6rem 1rem; cursor: pointer; font-weight: 600; font-size: 0.85rem;
    font-family: var(--font-mono); color: var(--text); user-select: none; }}
.chart summary:hover {{ background: rgba(57,255,136,0.04); }}
.chart[open] summary {{ border-bottom: 1px solid var(--border); }}
.chart-toolbar {{
    display: flex; gap: 1rem; padding: 0.6rem 1rem;
    border-bottom: 1px solid var(--border); background: rgba(0,0,0,0.15);
    flex-wrap: wrap;
}}
.chart-toolbar label {{
    font-size: 0.78rem; color: var(--muted); font-family: var(--font-mono); display: flex; align-items: center; gap: 0.3rem;
}}
.chart-toolbar select {{
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 4px; padding: 0.2rem 0.4rem; font-size: 0.78rem; font-family: var(--font-mono);
    cursor: pointer;
}}
.chart-toolbar select:hover {{ border-color: var(--accent); }}
.chart-inner {{ padding: 1rem; position: relative; max-width: 760px; margin: 0 auto; }}
.chart-inner canvas {{ max-width: 100%; }}
.chart img {{ max-width: 100%; display: block; padding: 1rem; box-sizing: border-box; }}
.metrics-details summary {{ font-size:0.78rem;cursor:pointer;color:var(--accent);font-family:var(--font-mono); }}
.metrics-details[open] summary {{ margin-bottom:0.3rem; }}
.metrics-content {{ font-size:0.72rem;word-break:break-all;max-height:200px;overflow-y:auto;font-family:var(--font-mono);color:var(--muted); }}
.search-input {{
    width: 100%; max-width: 24rem; padding: 0.45rem 0.7rem; margin: 0 0 0.8rem;
    background: var(--surface); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; font: inherit; font-family: var(--font-mono); font-size: 0.8rem;
}}
.search-input:focus {{ outline: none; border-color: var(--accent); }}
.no-data {{ color: var(--muted); font-size: 0.85rem; font-family: var(--font-mono); padding: 1rem; }}
footer {{ margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--border);
    color: var(--muted); font-size: 0.72rem; font-family: var(--font-mono); text-align: center; }}
{_SORT_CSS}
{_PRINT_CSS}
@media (max-width: 768px) {{
    .sidebar {{ width: 180px; }}
    .sidebar-toggle {{ left: calc(180px + 0.7rem); }}
    .main-content {{ margin-left: 180px; padding: 1.5rem; }}
    .env-grid {{ grid-template-columns: 1fr 1fr; }}
}}
@media (max-width: 520px) {{
    .sidebar {{ width: 100%; position: static; border-right: none; border-bottom: 1px solid var(--border); }}
    .sidebar-toggle {{ display: none; }}
    .main-content {{ margin-left: 0; padding: 1rem; }}
    .env-grid {{ grid-template-columns: 1fr; }}
    .chart-toolbar {{ flex-direction: column; gap: 0.4rem; }}
}}
</style>
</head>
<body>
<button id="sidebar-toggle" class="sidebar-toggle" type="button" aria-controls="sidebar" aria-expanded="true" aria-label="Toggle sidebar" title="Toggle sidebar">&#9776;</button>
<nav class="sidebar" id="sidebar">
    <div class="sidebar-header">
        {logo_img}
        <div class="sidebar-title">nvProbe</div>
        <div class="sidebar-subtitle">GPU Benchmark Suite</div>
    </div>
    <div class="sidebar-section">Navigation</div>
    <a class="sidebar-link active" href="#overview">Overview</a>
    <a class="sidebar-link" href="#environment">Environment</a>
    <a class="sidebar-link" href="#charts">Charts</a>
    <a class="sidebar-link" href="#results">Results</a>
    <div style="flex:1"></div>
    <div class="sidebar-actions">
      <button id="print-btn" class="side-btn" type="button" title="Print / Save as PDF" aria-label="Print / Save as PDF">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 9V3h12v6"/><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/></svg>
        <span>PDF</span>
      </button>
      <button id="theme-toggle" class="side-btn" type="button" title="Toggle light/dark theme" aria-label="Toggle light/dark theme">
        <span class="icon-sun" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg></span>
        <span class="icon-moon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z"/></svg></span>
      </button>
    </div>
</nav>
<div class="main-content">
    <h1>{title}</h1>
    <p class="subtitle">Run: {run["name"]} | {(run.get("created_at") or "")[:19]}</p>

    <h2 id="overview">Overview</h2>
    <div class="env-grid">
        <div class="env-card"><div class="label">GPUs</div><div class="value">{len(gpus)}</div></div>
        <div class="env-card"><div class="label">Driver</div><div class="value">{env_info.get("driver_version", "N/A")}</div></div>
        <div class="env-card"><div class="label">CUDA</div><div class="value">{env_info.get("cuda_version", "N/A")}</div></div>
        <div class="env-card"><div class="label">Results</div><div class="value">{len(results)}</div></div>
    </div>

    <h2 id="environment">Environment</h2>
    <table class="sortable">
        <tr><th>GPU#</th><th>Model</th><th>Memory</th><th>SM Clock</th><th>Mem Clock</th><th>Power Limit</th><th>ECC</th><th>PCIe</th><th>NVLink</th></tr>
        {gpu_rows}
    </table>

    <h2 id="charts">Performance Charts</h2>
    {chart_html if chart_html else '<p class="no-data">No chart data available. Run benchmarks with CUDA-enabled GPUs to generate charts.</p>'}

    <h2 id="results">Detailed Results</h2>
    <input id="results-filter" class="search-input" type="search" placeholder="Filter results..." aria-label="Filter results">
    <div id="results-tables">
    {bench_tables}
    </div>

    <footer>Generated by nvprobe</footer>
</div>
{_REPORT_SCRIPT}
{_SORT_SCRIPT}
</body>
</html>"""


def _render_benchmark_tables(results: list[dict[str, Any]]) -> str:
    """Group results by benchmark and render HTML tables."""
    grouped: dict[str, list[dict]] = {}
    for r in results:
        grouped.setdefault(r["benchmark"], []).append(r)

    html = ""
    for bench_name, bench_results in grouped.items():
        html += f'<h3>{bench_name}</h3>\n<table class="sortable">\n'
        html += "<tr><th>GPU</th><th>Model</th><th>Precision</th><th>Batch</th><th>Status</th><th>Time (s)</th><th>Metrics</th></tr>\n"
        for r in bench_results:
            status_badge = (
                '<span class="badge badge-ok">OK</span>'
                if r["success"]
                else '<span class="badge badge-fail">FAIL</span>'
            )
            metrics = _parse_metrics(r.get("metrics", "{}"))
            metrics_str = _format_metrics(metrics)
            if len(metrics_str) > 100:
                metrics_cell = (
                    f'<details class="metrics-details">'
                    f"<summary>View Raw Metrics</summary>"
                    f'<div class="metrics-content">{metrics_str}</div>'
                    f"</details>"
                )
            else:
                metrics_cell = metrics_str
            html += f"<tr><td>{r['gpu_index']}</td><td>{r['gpu_model']}</td><td>{r['precision']}</td>"
            html += f"<td>{r['batch_size']}</td><td>{status_badge}</td><td>{r.get('elapsed_seconds', '')}</td>"
            html += f"<td style='font-size:0.78rem'>{metrics_cell}</td></tr>\n"
        html += "</table>\n"
    return html


def _format_metrics(metrics: dict[str, Any], max_depth: int = 2) -> str:
    """Format nested metrics dict as readable string."""
    if not metrics:
        return ""
    parts = []
    for k, v in metrics.items():
        if isinstance(v, dict) and max_depth > 0:
            inner = ", ".join(f"{ik}={_format_value(iv)}" for ik, iv in v.items())
            parts.append(f"{k}: {inner}")
        else:
            parts.append(f"{k}={_format_value(v)}")
    return "; ".join(parts)


def _format_value(v: Any) -> str:
    """Format a single metric value."""
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _render_comparison_html(
    run_a: dict[str, Any],
    results_a: list[dict[str, Any]],
    env_a: dict[str, Any],
    run_b: dict[str, Any],
    results_b: list[dict[str, Any]],
    env_b: dict[str, Any],
) -> str:
    """Render comparison HTML between two runs with side-by-side charts."""
    # Build comparison chart data
    # Collect gflops values keyed by (benchmark, gpu, precision) for proper alignment
    pairs_a: dict[str, list[float]] = {}
    pairs_b: dict[str, list[float]] = {}

    for r in results_a:
        if not r.get("success"):
            continue
        metrics = _parse_metrics(r.get("metrics", "{}"))
        label = f"{r['benchmark']} GPU{r['gpu_index']} {r['precision']}"
        for kernel_data in metrics.values():
            if isinstance(kernel_data, dict):
                for v in kernel_data.values():
                    if isinstance(v, dict) and "gflops" in v:
                        pairs_a.setdefault(label, []).append(v["gflops"])

    for r in results_b:
        if not r.get("success"):
            continue
        metrics = _parse_metrics(r.get("metrics", "{}"))
        label = f"{r['benchmark']} GPU{r['gpu_index']} {r['precision']}"
        for kernel_data in metrics.values():
            if isinstance(kernel_data, dict):
                for v in kernel_data.values():
                    if isinstance(v, dict) and "gflops" in v:
                        pairs_b.setdefault(label, []).append(v["gflops"])

    all_labels = []
    all_vals_a = []
    all_vals_b = []
    common = sorted(set(pairs_a) & set(pairs_b))
    for label in common:
        for i, va in enumerate(pairs_a[label]):
            if i < len(pairs_b[label]):
                all_labels.append(label)
                all_vals_a.append(va)
                all_vals_b.append(pairs_b[label][i])

    chart_html = ""
    if all_labels and all_vals_a and all_vals_b:
        labels_json = json.dumps(all_labels)
        vals_a_json = json.dumps(all_vals_a[: len(all_labels)])
        vals_b_json = json.dumps(all_vals_b[: len(all_labels)])
        name_a = run_a["name"]
        name_b = run_b["name"]

        chart_html = f"""<details class="chart" open>
<summary>Performance Comparison</summary>
<div class="chart-inner">
  <canvas id="ch-compare"></canvas>
</div>
</details>
<script>
(function() {{
  var ctx = document.getElementById('ch-compare');
  if (!ctx || !window.Chart) return;
  new Chart(ctx.getContext('2d'), {{
    type: 'bar',
    data: {{
      labels: {labels_json},
      datasets: [
        {{
          label: '{name_a}',
          data: {vals_a_json},
          backgroundColor: '{ACCENT}99',
          borderColor: '{ACCENT}',
          borderWidth: 1,
          borderRadius: 2,
        }},
        {{
          label: '{name_b}',
          data: {vals_b_json},
          backgroundColor: '{ACCENT_WARN}99',
          borderColor: '{ACCENT_WARN}',
          borderWidth: 1,
          borderRadius: 2,
        }},
      ]
    }},
    options: {{
      responsive: true,
      maintainAspectRatio: true,
      aspectRatio: 1.8,
      plugins: {{
        legend: {{ labels: {{ color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}}, boxWidth: 14, padding: 14 }} }},
        tooltip: {{
          enabled: true,
          backgroundColor: '{SURFACE}',
          titleFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 13}},
          bodyFont: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}},
          borderColor: '{BORDER}',
          borderWidth: 1,
          padding: 10,
          cornerRadius: 6,
          titleColor: '{TEXT}',
          bodyColor: '{TEXT}',
        }},
      }},
      scales: {{
        x: {{ grid: {{color: 'rgba(255,255,255,0.04)'}}, ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}, maxRotation: 45}} }},
        y: {{ beginAtZero: true, title: {{display: true, text: 'GFLOPS', color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 12}}}}, grid: {{color: 'rgba(255,255,255,0.04)'}}, ticks: {{color: '{CHART_LABEL}', font: {{family: 'IBM Plex Mono, JetBrains Mono, Fira Code, monospace', size: 11}}}} }},
      }},
    }}
  }});
}})();
</script>"""

    logo_uri = _logo_data_uri()
    favicon_tag = (
        f'<link rel="icon" type="image/svg+xml" href="{logo_uri}">' if logo_uri else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>nvProbe Comparison</title>
{favicon_tag}
{_THEME_INIT_SCRIPT}
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
{_CHART_WRAPPER_SCRIPT}
<style>
:root {{
    --accent: {ACCENT};
    --accent-warn: {ACCENT_WARN};
    --accent-fail: {ACCENT_FAIL};
    --bg: {BG};
    --surface: {SURFACE};
    --text: {TEXT};
    --muted: {MUTED};
    --border: {BORDER};
    --radius: {RADIUS};
    --font-mono: 'IBM Plex Mono', 'JetBrains Mono', 'Fira Code', monospace;
    --font-sans: 'Inter', system-ui, -apple-system, sans-serif;
}}
[data-theme="light"] {{
    --bg: #F8F9FA;
    --surface: #FFFFFF;
    --text: #1A1D21;
    --muted: #6B7280;
    --border: rgba(0,0,0,0.08);
    --accent: #0B7A3E;
    --accent-warn: #B45309;
    --accent-fail: #B91C1C;
}}
[data-theme="light"] tr:hover td {{ background: rgba(11,122,62,0.05); }}
[data-theme="light"] .badge-ok {{ background: rgba(11,122,62,0.10); }}
[data-theme="light"] .badge-fail {{ background: rgba(185,28,28,0.10); }}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
    font-family: var(--font-sans);
    background: var(--bg); color: var(--text); padding: 2rem; line-height: 1.5;
}}
h1 {{ font-size: 1.6rem; margin-bottom: 0.3rem; font-family: var(--font-mono); color: var(--accent); }}
h2 {{ font-size: 1.2rem; margin: 2rem 0 0.8rem; color: var(--accent); font-family: var(--font-mono);
    border-bottom: 1px solid var(--border); padding-bottom: 0.3rem; }}
.run-info {{ display: flex; gap: 1.5rem; margin: 1rem 0; flex-wrap: wrap; }}
.run-card {{ background: var(--surface); padding: 1rem; border-radius: var(--radius); flex: 1; min-width: 200px;
    border: 1px solid var(--border); }}
.run-card h3 {{ margin-bottom: 0.3rem; font-family: var(--font-mono); font-size: 1rem; }}
.run-card p {{ color: var(--muted); font-size: 0.82rem; font-family: var(--font-mono); }}
table {{ width: 100%; border-collapse: collapse; margin: 0.8rem 0 1.5rem; background: var(--surface);
    border-radius: var(--radius); overflow: hidden; }}
th {{ background: var(--surface); color: var(--accent); padding: 0.6rem 0.8rem; text-align: left; font-size: 0.8rem;
    font-family: var(--font-mono); font-weight: 600; border-bottom: 1px solid var(--border); }}
td {{ padding: 0.5rem 0.6rem; border-bottom: 1px solid var(--border); font-size: 0.82rem; font-family: var(--font-mono); }}
tr:hover td {{ background: rgba(57,255,136,0.04); }}
.chart {{ margin: 0.5rem 0; border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden; background: var(--surface); }}
.chart summary {{ padding: 0.6rem 1rem; cursor: pointer; font-weight: 600; font-size: 0.85rem;
    font-family: var(--font-mono); color: var(--text); user-select: none; }}
.chart summary:hover {{ background: rgba(57,255,136,0.04); }}
.chart[open] summary {{ border-bottom: 1px solid var(--border); }}
.chart-inner {{ padding: 1rem; max-width: 760px; margin: 0 auto; }}
.badge {{ display: inline-block; padding: 0.15rem 0.5rem; border-radius: 12px; font-size: 0.72rem; font-weight: 600; font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
.badge-ok {{ background: rgba(57,255,136,0.12); color: var(--accent); }}
.badge-fail {{ background: rgba(255,92,92,0.12); color: var(--accent-fail); }}
.theme-btn-compare {{
    background: var(--surface); color: var(--text); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 0.5rem 1.2rem; cursor: pointer;
    font-family: var(--font-mono); font-size: 0.82rem; transition: border-color .2s;
}}
.theme-btn-compare:hover {{ border-color: var(--accent); }}
.compare-actions {{ display: flex; justify-content: center; gap: 0.8rem; margin-top: 2rem; flex-wrap: wrap; }}
{_SORT_CSS}
{_PRINT_CSS}
@media (max-width: 640px) {{
    body {{ padding: 1rem; }}
    .run-info {{ flex-direction: column; }}
}}
</style>
</head>
<body>
<h1>nvProbe Comparison Report</h1>
<div class="run-info">
    <div class="run-card">
        <h3>Baseline: {run_a["name"]}</h3>
        <p>{(run_a.get("created_at") or "")[:19]}</p>
        <p>{len(results_a)} results</p>
    </div>
    <div class="run-card">
        <h3>Comparison: {run_b["name"]}</h3>
        <p>{(run_b.get("created_at") or "")[:19]}</p>
        <p>{len(results_b)} results</p>
    </div>
</div>

<h2>Performance Comparison</h2>
{chart_html if chart_html else '<p style="color:var(--muted);font-family:var(--font-mono)">No comparable data found between runs.</p>'}

<h2>Results A — {run_a["name"]}</h2>
{_render_benchmark_tables(results_a)}

<h2>Results B — {run_b["name"]}</h2>
{_render_benchmark_tables(results_b)}

<div class="compare-actions">
  <button id="print-btn" class="theme-btn-compare" type="button">Print / Save as PDF</button>
  <button id="theme-toggle" class="theme-btn-compare" type="button">Toggle dark/light mode</button>
</div>
{_REPORT_SCRIPT}
{_SORT_SCRIPT}
</body>
</html>"""
