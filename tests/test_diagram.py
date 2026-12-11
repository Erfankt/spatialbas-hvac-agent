from src import diagram, ui


def test_diagram_shows_all_steps_in_pipeline_order():
    html = diagram.pipeline_html()
    names = [s.name for s in ui.STEPS]
    positions = [html.index(n) for n in names]
    assert positions == sorted(positions)
    assert html.count('class="sb-pstep"') == 4


def test_diagram_names_what_each_step_passes_on():
    html = diagram.pipeline_html()
    for text in diagram.PASSES:
        assert text in html
    # three hand-offs, three arrows: the last step passes nothing on
    assert html.count("Passes on") == 3
    assert html.count("sb-parrow") == 3


def test_diagram_uses_each_step_color_once_and_needs_no_image():
    html = diagram.pipeline_html()
    for step in ui.STEPS:
        assert html.count(step.color) == 1
    assert "<svg" not in html and "<img" not in html
