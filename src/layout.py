"""A simplified building model for choosing sensors by location.

The dashboard draws the campus as an exploded isometric view: each floor is
a plate lifted above the one below, rooms are tiles on it, air handlers sit
on the roof and outdoor sensors stand on the site. Clicking a sensor picks
it for the detail chart.

Two sources of geometry:

* ``load_layout`` reads a layout file. The bundled
  ``data/sample/building_layout.json`` is a FICTIONAL campus made for the
  synthetic sample; it is not a real BIM or IFC model.
* ``auto_layout`` builds a schematic from the building / floor / zone
  columns when no layout file covers the data (for example an uploaded
  CSV). Rooms are laid out in a row per floor: positions are invented,
  only the grouping comes from the data.

Layout schema (metres; only used for drawing)::

    {"name": str, "floor_height": float,
     "buildings": [{"id", "origin": [x, y], "size": [w, d],
                    "floors": [{"id", "rooms": [{"zone", "name",
                                "rect": [x, y, w, d], "sensors": [...]}]}],
                    "roof": [{"zone", "name", "rect", "height", "sensors"}]}],
     "site": [{"zone", "name", "point": [x, y], "height", "sensors"}]}
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

SAMPLE_LAYOUT_PATH = (Path(__file__).resolve().parent.parent
                      / "data" / "sample" / "building_layout.json")
SYSTEM_LAYOUT_PATH = (Path(__file__).resolve().parent.parent
                      / "data" / "sample" / "hvac_system_layout.json")

EXPLODE_GAP = 5.0          # extra lift between floors, so lower floors show
PLATE = 0.5                # slab thickness
MAX_AUTO_SENSORS = 80      # beyond this the drawing is too crowded to click
_COS30, _SIN30 = math.cos(math.radians(30)), 0.5


# --------------------------------------------------------------------------
# Loading and building layouts
# --------------------------------------------------------------------------

def load_layout(path: str | Path = SAMPLE_LAYOUT_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        layout = json.load(fh)
    layout.setdefault("floor_height", 4.0)
    layout.setdefault("buildings", [])
    layout.setdefault("site", [])
    return layout


def layout_sensors(layout: dict) -> set[str]:
    """Every sensor id placed somewhere in the layout."""
    found: set[str] = set()
    for b in layout["buildings"]:
        for f in b.get("floors", []):
            for r in f.get("rooms", []):
                found.update(r.get("sensors", []))
        for r in b.get("roof", []):
            found.update(r.get("sensors", []))
    for s in layout.get("site", []):
        found.update(s.get("sensors", []))
    return found


def covers(layout: dict, sensor_ids) -> bool:
    """True when the layout places every given sensor."""
    return set(map(str, sensor_ids)) <= layout_sensors(layout)


def _floor_key(v: str):
    try:
        return (0, float(v))
    except (TypeError, ValueError):
        return (1, str(v))


def auto_layout(df: pd.DataFrame, room: float = 8.0) -> dict:
    """Schematic layout from building / floor / zone identifiers.

    Each distinct (building, floor, zone) becomes one square room, in a row
    per floor; buildings stand side by side. Sensors without a building go
    to an "Unassigned" building. Positions are invented, so the drawing is
    a schematic, not to scale.
    """
    cols = {c: (df[c].astype(object).where(df[c].notna(), "").astype(str)
                if c in df.columns else pd.Series("", index=df.index))
            for c in ("building", "floor", "zone")}
    info = pd.DataFrame({
        "sensor_id": df["sensor_id"].astype(str),
        "building": cols["building"].replace({"nan": "", "None": ""}),
        "floor": cols["floor"].replace({"nan": "", "None": ""}),
        "zone": cols["zone"].replace({"nan": "", "None": ""}),
    }).drop_duplicates("sensor_id")
    info.loc[info["building"].eq(""), "building"] = "Unassigned"
    info.loc[info["floor"].eq(""), "floor"] = "1"
    info.loc[info["zone"].eq(""), "zone"] = info["sensor_id"]

    buildings, x0 = [], 0.0
    for bid, bgrp in info.groupby("building", sort=True):
        floors, width = [], room
        for fid in sorted(bgrp["floor"].unique(), key=_floor_key):
            fgrp = bgrp[bgrp["floor"] == fid]
            rooms = []
            for i, (zone, zgrp) in enumerate(fgrp.groupby("zone", sort=True)):
                rooms.append({"zone": zone, "name": zone,
                              "rect": [i * room, 0, room, room],
                              "sensors": sorted(zgrp["sensor_id"])})
            floors.append({"id": fid, "rooms": rooms})
            width = max(width, len(rooms) * room)
        buildings.append({"id": bid, "origin": [x0, 0], "size": [width, room],
                          "floors": floors, "roof": []})
        x0 += width + room
    return {"name": "Schematic from building, floor and zone names",
            "floor_height": 4.0, "buildings": buildings, "site": [],
            "schematic": True}


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def project(x: float, y: float, z: float) -> tuple[float, float]:
    """Isometric projection to screen units (screen y points up)."""
    return (x - y) * _COS30, z - (x + y) * _SIN30


def _level_base(layout: dict, level: int) -> float:
    return level * (layout["floor_height"] + EXPLODE_GAP)


def sensor_positions(layout: dict) -> pd.DataFrame:
    """One row per placed sensor: where it is and where it is drawn."""
    rows = []

    def add(sensors, building, floor, zone, name, x, y, z):
        n = len(sensors)
        for i, sid in enumerate(sensors):
            dx = (i - (n - 1) / 2) * 1.6
            sx, sy = project(x + dx, y, z)
            rows.append({"sensor_id": sid, "building": building, "floor": floor,
                         "zone": zone, "place": name, "sx": sx, "sy": sy})

    for b in layout["buildings"]:
        ox, oy = b["origin"]
        floors = b.get("floors", [])
        for lvl, f in enumerate(floors):
            z = _level_base(layout, lvl) + 0.9
            for r in f.get("rooms", []):
                x, y, w, d = r["rect"]
                add(r.get("sensors", []), b["id"], f["id"], r["zone"], r.get("name", r["zone"]),
                    ox + x + w / 2, oy + y + d / 2, z)
        roof_z = _level_base(layout, len(floors))
        for r in b.get("roof", []):
            x, y, w, d = r["rect"]
            add(r.get("sensors", []), b["id"], "roof", r["zone"], r.get("name", r["zone"]),
                ox + x + w / 2, oy + y + d / 2, roof_z + r.get("height", 2.0) + 0.6)
    for s in layout.get("site", []):
        x, y = s["point"]
        add(s.get("sensors", []), "site", "", s["zone"], s.get("name", s["zone"]),
            x, y, s.get("height", 5.0) + 0.6)
    return pd.DataFrame(rows, columns=["sensor_id", "building", "floor", "zone",
                                       "place", "sx", "sy"])


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

def _poly(points3d, fill, line, width=1.2, opacity=1.0, hover=None):
    pts = [project(*p) for p in points3d] + [project(*points3d[0])]
    return go.Scatter(
        x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines",
        fill="toself", fillcolor=fill, opacity=opacity,
        line=dict(color=line, width=width),
        hoverinfo="text" if hover else "skip", hoveron="fills",
        text=hover, showlegend=False)


def _box(x, y, z, w, d, h, top, side, front, line, hover=None):
    """Visible faces of a box seen from the front-right: front, right, top."""
    return [
        _poly([(x, y + d, z), (x + w, y + d, z), (x + w, y + d, z + h), (x, y + d, z + h)],
              front, line, hover=hover),
        _poly([(x + w, y, z), (x + w, y + d, z), (x + w, y + d, z + h), (x + w, y, z + h)],
              side, line, hover=hover),
        _poly([(x, y, z + h), (x + w, y, z + h), (x + w, y + d, z + h), (x, y + d, z + h)],
              top, line, hover=hover),
    ]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def building_figure(
    layout: dict,
    flag_counts: dict[str, int] | None = None,
    available: set[str] | None = None,
    selected: str | None = None,
    colors: dict[str, str] | None = None,
    height: int = 520,
    ramp: tuple[str, ...] | None = None,
    font: str | None = None,
    mono: str | None = None,
    plain: bool = False,
    alarms: dict[str, tuple[str, int]] | None = None,
    zone_text: dict[str, str] | None = None,
    hot: set[str] | None = None,
) -> go.Figure:
    """The exploded isometric campus with one clickable marker per sensor.

    ``flag_counts`` colors each marker by its number of flags, light to
    dark along ``ramp`` (one hue, so it reads as "more"). ``available``
    sensors are clickable; others are drawn hollow and grey (filtered out
    or missing from the data). ``selected`` gets a ring and its room is
    tinted. Clickable markers carry the sensor id in ``customdata``.

    The building itself is drawn in neutral greys so the only color on the
    model is the flag count.

    ``plain=True`` draws a read-only picture for general orientation: every
    sensor is one neutral marker, there is no flag-count color bar, and the
    hover text gives only the sensor and its place (no "click" hint).

    For the live building: ``alarms`` maps a zone to (alarm id, priority) and
    tints that room or unit, with the id written on it so color is never the
    only sign; ``zone_text`` replaces a group's label (a room with its current
    temperature); ``hot`` sensors, flagged in the last hour, get a filled dot.
    """
    flag_counts = flag_counts or {}
    alarms, hot = alarms or {}, hot or set()

    def tint(zone, normal):
        """Alarm fill and outline for a zone, or its normal look."""
        if zone not in alarms:
            return normal, c["line"], None
        strong = alarms[zone][1] <= 2
        return _rgba(c["alarm"], 0.34 if strong else 0.12), c["alarm"], 2.6 if strong else 1.6

    c = {"ink": "#0F1B2D", "ink2": "#46556A", "muted": "#5F6C7D",
         "ref": "#8794A5", "line": "#8FA0B5", "plate": "#E6EBF1",
         "side": "#CDD6E0", "front": "#DAE1EA", "room": "#FFFFFF",
         "glass": "#46556A", "pick": "#123A8C", "site": "#F4F6F9",
         "alarm": "#B3261E", "hot": "#2A78D6",
         **(colors or {})}
    ramp = tuple(ramp or ("#86B6EF", "#5598E7", "#2A78D6", "#1C5CAB", "#0D366B"))
    scale = [[i / (len(ramp) - 1), col] for i, col in enumerate(ramp)]
    font = font or "system-ui, -apple-system, 'Segoe UI', sans-serif"
    mono = mono or "ui-monospace, Consolas, monospace"
    pos = sensor_positions(layout)
    sel_row = pos[pos["sensor_id"] == selected]
    sel_place = (tuple(sel_row.iloc[0][["building", "floor", "zone"]])
                 if len(sel_row) else None)

    traces: list[go.Scatter] = []
    labels: list[dict] = []
    fh = layout["floor_height"]

    # Site pad under everything.
    xs = [b["origin"][0] for b in layout["buildings"]] + [s["point"][0] for s in layout["site"]]
    ys = [b["origin"][1] for b in layout["buildings"]] + [s["point"][1] for s in layout["site"]]
    xe = [b["origin"][0] + b["size"][0] for b in layout["buildings"]] + [s["point"][0] for s in layout["site"]]
    ye = [b["origin"][1] + b["size"][1] for b in layout["buildings"]] + [s["point"][1] for s in layout["site"]]
    if xs:
        m = 5.0
        x0, y0, x1, y1 = min(xs) - m, min(ys) - m, max(xe) + m, max(ye) + m
        traces.append(_poly([(x0, y0, -PLATE), (x1, y0, -PLATE), (x1, y1, -PLATE), (x0, y1, -PLATE)],
                            c["site"], c["site"]))

    for b in sorted(layout["buildings"], key=lambda b: b["origin"][0] + b["origin"][1]):
        ox, oy = b["origin"]
        bw, bd = b["size"]
        floors = b.get("floors", [])
        for lvl, f in enumerate(floors):
            z = _level_base(layout, lvl)
            traces += _box(ox, oy, z - PLATE, bw, bd, PLATE, c["plate"], c["side"], c["front"], c["line"])
            for r in f.get("rooms", []):
                x, y, w, d = r["rect"]
                hit = sel_place == (b["id"], f["id"], r["zone"])
                fill, edge, width = tint(r["zone"], _rgba(c["pick"], 0.14) if hit else c["room"])
                hover = f"{b['id']} · floor {f['id']} · {r.get('name', r['zone'])} ({r['zone']})"
                traces.append(_poly([(ox + x, oy + y, z), (ox + x + w, oy + y, z),
                                     (ox + x + w, oy + y + d, z), (ox + x, oy + y + d, z)],
                                    fill, edge, width=width or (1.6 if hit else 1.0), hover=hover))
                if r["zone"] in alarms and not zone_text:
                    lx, ly = project(ox + x + w / 2, oy + y + d - 2.4, z)
                    labels.append(dict(x=lx, y=ly, text=f"<b>{alarms[r['zone']][0]}</b>",
                                       font=dict(color=c["alarm"], size=13, family=font)))
            # Faint back walls give each floor its height.
            wall = _rgba(c["glass"], 0.04)
            traces.append(_poly([(ox, oy, z), (ox + bw, oy, z), (ox + bw, oy, z + fh), (ox, oy, z + fh)],
                                wall, _rgba(c["line"], 0.6), width=1))
            traces.append(_poly([(ox, oy, z), (ox, oy + bd, z), (ox, oy + bd, z + fh), (ox, oy, z + fh)],
                                wall, _rgba(c["line"], 0.6), width=1))
            lx, ly = project(ox, oy + bd, z)
            labels.append(dict(x=lx, y=ly, text=f"Floor {f['id']}", xanchor="right",
                               yanchor="middle", xshift=-8))
        roof_z = _level_base(layout, len(floors))
        if b.get("roof"):
            traces += _box(ox, oy, roof_z - PLATE, bw, bd, PLATE, c["plate"], c["side"], c["front"], c["line"])
            lx, ly = project(ox, oy + bd, roof_z)
            labels.append(dict(x=lx, y=ly, text="Roof", xanchor="right", yanchor="middle", xshift=-8))
        for r in b.get("roof", []):
            x, y, w, d = r["rect"]
            hit = sel_place == (b["id"], "roof", r["zone"])
            top, edge, _ = tint(r["zone"], _rgba(c["pick"], 0.18) if hit else c["room"])
            if r["zone"] in alarms and not zone_text:
                lx, ly = project(ox + x + w / 2, oy + y + d, roof_z + r.get("height", 2.0) / 2)
                labels.append(dict(x=lx, y=ly, text=f"<b>{alarms[r['zone']][0]}</b>",
                                   font=dict(color=c["alarm"], size=13, family=font)))
            traces += _box(ox + x, oy + y, roof_z, w, d, r.get("height", 2.0), top, c["side"],
                           c["front"], edge, hover=f"{b['id']} · roof · {r.get('name', r['zone'])}")
        tx, ty = project(ox + bw, oy + bd, -PLATE)
        labels.append(dict(x=tx, y=ty, text=f"<b>{b['id']}</b>", xanchor="left",
                           yanchor="top", xshift=6, yshift=-4))

    for s in layout.get("site", []):
        x, y = s["point"]
        p0, p1 = project(x, y, 0), project(x, y, s.get("height", 5.0))
        traces.append(go.Scatter(x=[p0[0], p1[0]], y=[p0[1], p1[1]], mode="lines",
                                 line=dict(color=c["muted"], width=3), hoverinfo="skip",
                                 showlegend=False))
        labels.append(dict(x=p0[0], y=p0[1], text=s.get("name", s["zone"]),
                           xanchor="right", yanchor="middle", xshift=-8))

    # Sensors: grey when not clickable, colored by flag count when they are.
    # When a room or unit holds many points (a system model), label the group
    # once instead of every dot, and draw smaller dots.
    crowded = len(pos) > 30
    if crowded:
        pos = pos.copy()
        key = pos["building"].astype(str) + "|" + pos["floor"].astype(str) + "|" + pos["zone"].astype(str)
        mid = pos.groupby(key)["sx"].transform(lambda x: (x - x.median()).abs())
        first = mid.groupby(key).transform("min") == mid
        first &= ~first.groupby(key).cumsum().gt(1)
        pos["label"] = [z if f else "" for z, f in zip(pos["zone"].astype(str), first)]
        if zone_text:
            # Live values: one readable tag above each group instead of a label among the dots.
            pos["label"] = ""
            for _, grp in pos.groupby(key):
                zone = str(grp["zone"].iloc[0])
                if zone in zone_text:
                    tag, ink = zone_text[zone], c["ink"]
                    if zone in alarms:
                        tag, ink = f"<b>{alarms[zone][0]}</b> · {tag}", c["alarm"]
                    labels.append(dict(x=grp["sx"].mean(), y=grp["sy"].max(), text=tag, yshift=13, name=zone,
                                       bgcolor="rgba(255,255,255,0.86)", borderpad=1,
                                       font=dict(color=ink, size=12, family=mono)))
    else:
        pos = pos.assign(label=pos["sensor_id"])
    dot = (9 if zone_text else 11) if crowded else 17
    avail = set(pos["sensor_id"]) if available is None else set(available)
    off = pos[~pos["sensor_id"].isin(avail)]
    on = pos[pos["sensor_id"].isin(avail)].copy()
    if len(off):
        traces.append(go.Scatter(
            x=off["sx"], y=off["sy"], mode="markers+text", text=off["label"],
            textposition="top center",
            textfont=dict(color=c["muted"], size=10.5, family=mono),
            customdata=off[["sensor_id"]].values,
            marker=dict(size=dot - 4 if crowded else 11, color="#FFFFFF", line=dict(width=1.5, color=c["ref"])),
            hovertemplate="%{customdata[0]}<br>not in the current filters<extra></extra>",
            showlegend=False))
    if len(on):
        on["flags"] = [int(flag_counts.get(s, 0)) for s in on["sensor_id"]]
        cmax = max(1, int(on["flags"].max()))
        if plain:
            lit = [s in hot for s in on["sensor_id"]]
            marker = dict(size=dot - 2, line=dict(width=1.5, color="#FFFFFF"),
                          color=[c["hot"] if x else c["ink2"] for x in lit] if hot else c["ink2"])
            hover = ("<b>%{customdata[0]}</b><br>%{customdata[1]} · floor "
                     "%{customdata[2]} · %{customdata[4]}<extra></extra>")
        else:
            marker = dict(size=dot, color=on["flags"], cmin=0, cmax=cmax,
                          colorscale=scale,
                          line=dict(width=1.5, color=c["ink"]),
                          colorbar=dict(title=dict(text="Flagged<br>readings", side="top",
                                                   font=dict(color=c["ink2"], size=12)),
                                        thickness=10, len=0.46, x=1.0, xanchor="left",
                                        outlinewidth=0,
                                        tickfont=dict(color=c["muted"], size=11.5)))
            hover = ("<b>%{customdata[0]}</b><br>%{customdata[1]} · floor "
                     "%{customdata[2]} · %{customdata[4]}<br>%{customdata[5]} "
                     "flagged readings<br><i>Click to inspect</i><extra></extra>")
        traces.append(go.Scatter(
            x=on["sx"], y=on["sy"], mode="markers+text", text=on["label"],
            textposition="top center",
            textfont=dict(color=c["ink"], size=11.5, family=mono),
            customdata=on[["sensor_id", "building", "floor", "zone", "place", "flags"]].values,
            marker=marker,
            unselected=dict(marker=dict(opacity=1), textfont=dict(color=c["ink"])),
            selected=dict(marker=dict(opacity=1)),
            hovertemplate=hover,
            showlegend=False, name="sensors"))
    if len(sel_row):
        r = sel_row.iloc[0]
        traces.append(go.Scatter(
            x=[r["sx"]], y=[r["sy"]], mode="markers", hoverinfo="skip", showlegend=False,
            marker=dict(size=31, color="rgba(0,0,0,0)", line=dict(width=2.5, color=c["pick"]))))

    fig = go.Figure(traces)
    for a in labels:
        fig.add_annotation(**{"showarrow": False, "font": dict(color=c["ink2"], size=12, family=font), **a})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                      dragmode=False, clickmode="event+select", hovermode="closest",
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=font, color=c["ink2"], size=12.5),
                      hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=c["line"],
                                      font=dict(family=font, color=c["ink"], size=12.5)))
    return fig


def clicked_sensor(event) -> str | None:
    """Sensor id from a Streamlit plotly selection event, if one was clicked."""
    try:
        points = event["selection"]["points"]
    except (KeyError, TypeError):
        return None
    for p in points:
        cd = p.get("customdata")
        if cd:
            return str(cd[0])
    return None
