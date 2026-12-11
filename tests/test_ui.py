"""The drawing-set interface helpers are plain string builders."""

import re
from pathlib import Path

import plotly.graph_objects as go

from src import ui

ROOT = Path(__file__).resolve().parents[1]


def _luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_text_tokens_meet_wcag_aa_on_every_surface():
    for text in ("ink", "ink2", "muted"):
        for surface in ("canvas", "surface", "tint"):
            assert contrast(ui.T[text], ui.T[surface]) >= 4.5, (text, surface)
    assert contrast(ui.T["sky"], ui.T["cobalt"]) >= 4.5
    assert contrast("#FFFFFF", ui.T["cobalt"]) >= 4.5


def test_step_colors_are_distinct_and_visible_as_marks():
    colors = [s.color for s in ui.STEPS]
    assert len(set(colors)) == 4
    for color in colors + [ui.T["line"], ui.T["ref"]]:
        assert contrast(color, ui.T["surface"]) >= 3.0, color


def test_steps_are_in_pipeline_order_with_their_flag_columns():
    assert [s.n for s in ui.STEPS] == [1, 2, 3, 4]
    assert [s.key for s in ui.STEPS] == ["constant", "seasonal", "zscore", "iforest"]
    assert [s.flag for s in ui.STEPS] == [
        "flatline_flag", "seasonal_flag", "baseline_flag", "if_flag"]


def test_tokens_match_the_streamlit_theme_file():
    config = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert f'primaryColor = "{ui.T["cobalt"]}"' in config
    assert f'backgroundColor = "{ui.T["canvas"]}"' in config
    assert f'textColor = "{ui.T["ink"]}"' in config


def test_bundled_fonts_named_in_the_theme_exist():
    config = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    files = re.findall(r'url = "app/static/(fonts/[^"]+)"', config)
    assert len(files) >= 6
    for rel in files:
        assert (ROOT / "static" / rel).is_file(), rel


def test_masthead_shows_sheet_number_and_synthetic_stamp():
    html = ui.masthead("Project", "Sample dataset", "Oct 01 – Oct 28, 2026",
                       "8 of 8", "**Flag = review recommended.**", sheet=3,
                       synthetic=True)
    assert f"03<small>/{ui.SHEET_COUNT:02d}</small>" in html
    assert "Synthetic" in html
    assert "<b>Flag = review recommended.</b>" in html
    for step in ui.STEPS:      # the standing key names every step
        assert step.name in html and step.color in html


def test_masthead_without_a_known_sheet_or_synthetic_data():
    html = ui.masthead("Project", "my.csv", "—", "—", "note")
    assert "sheets" in html and "sb-tbstamp" not in html


def test_user_text_is_escaped():
    evil = '<script>alert(1)</script>'
    for html in (ui.masthead(evil, evil, evil, evil, evil),
                 ui.view_title(1, 1, evil, evil, stamps=[evil]),
                 ui.note(evil), ui.notes([evil]), ui.tiles([dict(label=evil, value=evil, sub=evil)]),
                 ui.checks([("warning", evil)]), ui.keynotes([(evil, evil, evil)]),
                 ui.review_row(evil, evil, [(ui.STEPS[0], 3)], 3, 3),
                 ui.sensor_facts(evil, [(ui.STEPS[0], 3)])):
        assert "<script>" not in html
        assert "&lt;script&gt;" in html


def test_fmt_allows_only_bold_and_code():
    assert ui.fmt("a **b** `c` <i>") == "a <b>b</b> <code>c</code> &lt;i&gt;"


def test_view_title_carries_view_and_sheet_numbers():
    html = ui.view_title(4, 2, "Trend of one sensor", "sub")
    assert 'aria-label="View 4-2: Trend of one sensor"' in html
    assert "<span>2</span><span>04</span>" in html


def test_tiles_keep_label_value_unit_and_sub():
    html = ui.tiles([dict(label="Flagged", value="1,399", unit="4.3%", sub="any step")])
    assert html.count('class="sb-tile"') == 1
    for part in ("Flagged", "1,399", "<small>4.3%</small>", "any step"):
        assert part in html


def test_checks_use_shape_and_word_not_color():
    html = ui.checks([("warning", "gaps"), ("info", "fyi"), ("ok", "fine")])
    assert "Check" in html and "Info" in html and "Pass" in html
    assert "#" not in re.sub(r"&#\d+;", "", html)   # no color anywhere


def test_seg_bar_scales_across_rows_and_skips_empty_steps():
    parts = [(ui.STEPS[0], 0), (ui.STEPS[1], 30), (ui.STEPS[2], 10)]
    html = ui.seg_bar(parts, scale_max=80)
    assert "width:50.0%" in html            # 40 of 80
    assert ui.STEPS[0].color not in html    # zero-count step is not drawn
    assert "flex:30 1 0" in html and "flex:10 1 0" in html
    assert ui.seg_bar([(ui.STEPS[0], 0)], 10) == '<div class="sb-seg"></div>'


def test_review_row_lists_counts_in_words():
    html = ui.review_row("ZAT-A1-02", "BLDG-A › Floor 1", [(ui.STEPS[1], 215), (ui.STEPS[3], 41)],
                         220, 300)
    assert "Seasonal baseline 215 · Isolation Forest 41" in html
    assert "220" in html


def test_design_basis_and_revisions_render():
    basis = ui.design_basis()
    assert basis.count('class="h"') == len(ui.DESIGN_BASIS)
    assert "ISA-101" in basis and "Shneiderman" in basis
    rev = ui.revisions()
    assert rev.index(f">{ui.REVISIONS[-1][0]}<") < rev.index(f">{ui.REVISIONS[0][0]}<")
    assert ui.REV == ui.REVISIONS[-1][0]


def test_css_defines_every_class_the_builders_use():
    css = ui.css()
    html = "".join([
        ui.masthead("p", "d", "x", "s", "n", 1, True), ui.sheet_header(1, "t", "p"),
        ui.view_title(1, 1, "t", "s", ["x"]), ui.section("s"),
        ui.tiles([dict(label="l", value="v", unit="u", sub="s", mono=True)]),
        ui.note("n"), ui.notes(["n"]), ui.keynotes([("A", "w", "t")]),
        ui.checks([("ok", "m")]), ui.review_row("s", "l", [(ui.STEPS[0], 1)], 1, 1),
        ui.step_line(ui.STEPS[0], "t", "s"), ui.sensor_facts("l", [(ui.STEPS[0], 1)]),
        ui.revisions(), ui.design_basis(), ui.side_brand(), ui.side_label("x", "y"),
    ])
    classes = set()
    for group in re.findall(r'class="([^"]+)"', html):
        classes.update(c for c in group.split() if c.startswith("sb-"))
    missing = sorted(c for c in classes if f".{c}" not in css)
    assert not missing, missing


def test_style_fig_removes_the_title_and_uses_the_tokens():
    fig = go.Figure(go.Scatter(x=[1, 2], y=[1, 2]))
    fig.update_layout(title="x")
    ui.style_fig(fig, height=300, legend=False)
    assert fig.layout.title.text is None
    assert fig.layout.height == 300 and fig.layout.showlegend is False
    assert fig.layout.paper_bgcolor == ui.T["surface"]
    assert fig.layout.xaxis.gridcolor == ui.T["grid"]
