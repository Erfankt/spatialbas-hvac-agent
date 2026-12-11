"""The pipeline diagram at the top of the "How it works" sheet.

Plain HTML (styled by the ``sb-pipe`` rules in ``src/ui.py``), so it uses
the app's own fonts, wraps to a vertical stack on narrow screens, and needs
no image or SVG support from the page. It shows the four steps in order,
the question each one asks, and what each hands to the next.
"""

from __future__ import annotations

from html import escape

from . import ui

PASSES = ("stuck readings set aside",
          "leftover = reading − usual value",
          "leftover + 8 other facts")


def pipeline_html() -> str:
    """The four detection steps, left to right, as an HTML fragment."""
    out = ['<div class="sb-pipe" role="img" aria-label="The four detection '
           'steps in order: ' + ", ".join(escape(s.name) for s in ui.STEPS)
           + '">']
    for i, step in enumerate(ui.STEPS):
        last = i == len(ui.STEPS) - 1
        arrow = "" if last else '<span class="sb-parrow"></span>'
        hand = ('<div class="sb-ppass"></div>' if last else
                f'<div class="sb-ppass"><b>Passes on</b>{escape(PASSES[i])}</div>')
        out.append(
            f'<div class="sb-pstep" style="--c:{step.color}">'
            '<div class="sb-pbox"><div class="sb-phead">'
            f'<span class="sb-pnum">{step.n}</span>'
            f'<span class="sb-pname">{escape(step.name)}</span></div>'
            f'<div class="sb-pask">{escape(step.asks)}</div></div>'
            f'{arrow}{hand}</div>')
    out.append("</div>")
    return "".join(out)
