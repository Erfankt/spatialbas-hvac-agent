"""Data for the animated, step-by-step explainers in the "How it works" tab.

Each explainer replays one clear moment from the bundled SYNTHETIC sample,
run through the same layered pipeline as the dashboard (``pipeline.run``)
with its default settings, in pipeline order:

1. constant window   supply air of air handler B, frozen from 09:00 on Oct 10
2. seasonal baseline room B1-01, the night of Oct 22-23 when the zone never
                     cooled down; and its blind spot, the Oct 12 holiday
3. rolling z-score   room A1-01 on the leftovers: the spike at 14:10 on Oct 5,
                     and the morning warm-up that no longer trips it
4. Isolation Forest  room B1-01 again, shown as a 2-feature picture
                     (time of day vs temperature) with real random cuts

The examples are fixed on purpose: they teach the idea and stay the same no
matter which data or settings are loaded. ``player_html`` fills the player
template (``explainer_player.html``) with one payload.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import baseline, data_loader, pipeline, seasonal

TEMPLATE_PATH = Path(__file__).resolve().parent / "explainer_player.html"
DEFAULTS = dict(window=48, min_periods=12, z=4.0, seasonal_z=4.0,
                harmonics_per_day=3, contamination=0.01, trees=200)
MODES = ("constant", "seasonal", "zscore", "iforest")


def _r(values, nd=2):
    return [None if (v is None or (isinstance(v, float) and not math.isfinite(v)))
            else round(float(v), nd) for v in values]


def run_sample() -> pd.DataFrame:
    """The bundled sample through the layered pipeline at default settings."""
    raw = data_loader.load_sample()
    res = pipeline.run(raw, window=DEFAULTS["window"], min_periods=DEFAULTS["min_periods"],
                       z_threshold=DEFAULTS["z"], seasonal_threshold=DEFAULTS["seasonal_z"],
                       harmonics_per_day=DEFAULTS["harmonics_per_day"],
                       contamination=DEFAULTS["contamination"], n_estimators=DEFAULTS["trees"])
    out = res.df
    out.attrs["seasonal_fits"] = res.seasonal_fits
    out.attrs["features"] = res.features
    return out


def _sensor(df, sid):
    return df[df["sensor_id"] == sid].set_index("timestamp").sort_index()


def _day_ticks(index, every_hours=24, fmt="%a %b %d"):
    return [{"i": i, "label": f"{t:{fmt}}"} for i, t in enumerate(index)
            if t.hour % every_hours == 0 and t.minute == 0]


def zscore_payload(df):
    g = _sensor(df, "ZAT-A1-01")
    v = g.loc["2026-10-04 22:00":"2026-10-05 16:00"]
    idx = list(v.index)
    # The same readings scored the old way (raw values, no routine removed),
    # to show the warm-up false alarm the leftovers avoid.
    raw_z = baseline.rolling_zscore(df[df["sensor_id"] == "ZAT-A1-01"], DEFAULTS["window"],
                                    DEFAULTS["z"], DEFAULTS["min_periods"]).df.set_index("timestamp")
    morning = raw_z.loc["2026-10-05 05:00":"2026-10-05 10:00"]
    hits = morning[morning["baseline_flag"]]
    wu = hits["z_score"].idxmax() if len(hits) else morning["z_score"].abs().idxmax()
    return {
        "v": _r(v["value"]), "exp": _r(v["seasonal_expected"]), "r": _r(v["z_input"], 3),
        "mu": _r(v["baseline_mean"], 3), "sd": _r(v["baseline_std"], 3),
        "lab": [f"{t:%H:%M}" for t in v.index],
        "ticks": [{"i": i, "label": f"{t:%H:%M}"} for i, t in enumerate(idx)
                  if t.minute == 0 and t.hour % 3 == 1],
        "PICK": idx.index(pd.Timestamp("2026-10-05 13:00")),
        "SPIKE": idx.index(pd.Timestamp("2026-10-05 14:10")),
        "WU": idx.index(wu),
        "wu_raw_z": round(float(raw_z.loc[wu, "z_score"]), 2),
        "wu_z": round(float(g.loc[wu, "z_score"]), 2),
        "window": DEFAULTS["window"], "k": DEFAULTS["z"],
        "title": "Room A1-01 · Oct 4–5",
    }


def seasonal_payload(df):
    sid = "ZAT-B1-01"
    g = _sensor(df, sid)
    fit = df.attrs["seasonal_fits"][sid]
    v = g.loc["2026-10-20 00:00":"2026-10-23 23:50"]
    hol = _sensor(df, "ZAT-A1-01").loc["2026-10-11 00:00":"2026-10-13 23:50"]
    hours = seasonal.hours_since_epoch(v.index)
    X = seasonal.design_matrix(hours, fit.period_hours, fit.harmonics)
    per_day = int(round(fit.period_hours / 24))  # weekly fit: daily cycle is harmonic 7

    def partial(ks):
        cols = [0] + [c for k in ks for c in (2 * k - 1, 2 * k)]
        return X[:, cols] @ fit.coef[cols]

    daily = [per_day * m for m in range(1, DEFAULTS["harmonics_per_day"] + 1)]
    night = v.loc["2026-10-22 20:00":"2026-10-23 06:50"]
    hidx = list(hol.index)
    h0 = hidx.index(pd.Timestamp("2026-10-12 00:00"))
    h1 = hidx.index(pd.Timestamp("2026-10-12 23:50"))
    target = night["seasonal_z"].abs().idxmax()
    idx = list(v.index)
    n0, n1 = idx.index(night.index[0]), idx.index(night.index[-1])
    return {
        "v": _r(v["value"]), "exp": _r(v["seasonal_expected"]),
        "sp": _r(v["setpoint"], 1),
        "one": _r(partial(daily[:1])), "few": _r(partial(daily)),
        "scale": round(float(fit.scale), 3), "k": DEFAULTS["seasonal_z"],
        "sflag": [bool(x) for x in v["seasonal_flag"]],
        "zflag": [bool(x) for x in v["baseline_flag"]],
        "ticks": _day_ticks(v.index),
        "lab": [f"{t:%H:%M} on %s" % f"{t:%a %b %d}" for t in v.index],
        "N0": n0, "N1": n1, "T": idx.index(target),
        "night_seasonal": int(night["seasonal_flag"].sum()),
        "night_z": int(night["baseline_flag"].sum()), "night_n": len(night),
        "harm": DEFAULTS["harmonics_per_day"],
        "hol": {"v": _r(hol["value"]), "exp": _r(hol["seasonal_expected"]),
                "flag": [bool(x) for x in hol["seasonal_flag"]],
                "ticks": _day_ticks(hol.index), "H0": h0, "H1": h1,
                "n": int(hol.loc["2026-10-12", "seasonal_flag"].sum()),
                "title": "Room A1-01 · Sun Oct 11 – Tue Oct 13"},
        "title": "Room B1-01 · Tue Oct 20 – Fri Oct 23",
    }


def _cuts(P, target, rng, depth_limit=40):
    """Random axis-aligned cuts until ``target`` is alone (2-D illustration of
    one isolation tree). Returns the cuts and the points left after each."""
    lo, hi = P.min(axis=0).copy(), P.max(axis=0).copy()
    inside = np.ones(len(P), dtype=bool)
    cuts, left = [], [int(inside.sum())]
    while inside.sum() > 1 and len(cuts) < depth_limit:
        f = int(rng.integers(2))
        a, b = P[inside, f].min(), P[inside, f].max()
        if a == b:
            f = 1 - f
            a, b = P[inside, f].min(), P[inside, f].max()
            if a == b:
                break
        c = float(rng.uniform(a, b))
        keep_low = P[target, f] < c
        cuts.append({"f": f, "c": c, "lo": lo.tolist(), "hi": hi.tolist()})
        if keep_low:
            inside &= P[:, f] < c
            hi[f] = c
        else:
            inside &= P[:, f] >= c
            lo[f] = c
        left.append(int(inside.sum()))
    return cuts, left


def iforest_payload(df):
    sid = "ZAT-B1-01"
    g = _sensor(df, sid).reset_index()
    g = g[g["if_scored"]].reset_index(drop=True)
    hour = (g["timestamp"].dt.hour + g["timestamp"].dt.minute / 60.0).to_numpy()
    temp = g["value"].to_numpy(dtype=float)
    P = np.column_stack([(hour - hour.mean()) / hour.std(), (temp - temp.mean()) / temp.std()])

    night = g[(g["timestamp"] >= "2026-10-22 20:00") & (g["timestamp"] < "2026-10-23 07:00")
              & g["if_flag"]]
    target = int(night["if_score"].idxmax()) if len(night) else int(g["if_score"].idxmax())
    med = g["if_score"].median()
    pairs = pd.Series(list(zip(np.round(hour, 4), np.round(temp, 4))))
    unique = ~pairs.duplicated(keep=False).to_numpy()   # a twin can never be cut off
    day = g[(g["timestamp"].dt.hour == 14) & (g["timestamp"].dt.dayofweek < 5) & unique]
    typical = int((day["if_score"] - med).abs().idxmin())

    runs_t = [_cuts(P, target, np.random.default_rng(s)) for s in range(200)]
    runs_n = [_cuts(P, typical, np.random.default_rng(s)) for s in range(200)]
    avg_t = np.mean([len(c) for c, _ in runs_t])
    avg_n = np.mean([len(c) for c, _ in runs_n])
    # Show one tree whose cut count is closest to the average, so the
    # animation is typical rather than lucky.
    alone = lambda runs: [r for r in runs if r[1][-1] == 1] or runs
    cuts_t, left_t = min(alone(runs_t), key=lambda r: abs(len(r[0]) - avg_t))
    cuts_n, left_n = min(alone(runs_n), key=lambda r: abs(len(r[0]) - avg_n))

    keep = np.zeros(len(g), dtype=bool)
    keep[::4] = True
    keep |= g["if_flag"].to_numpy(dtype=bool)
    keep[[target, typical]] = True
    ids = np.flatnonzero(keep)
    tau = float(g.loc[g["if_flag"], "if_score"].min())
    return {
        "hx": _r(hour[ids], 3), "ty": _r(temp[ids]), "flag": [bool(x) for x in g["if_flag"].to_numpy()[ids]],
        "T": int(np.searchsorted(ids, target)), "Nn": int(np.searchsorted(ids, typical)),
        "mean": [float(hour.mean()), float(temp.mean())], "std": [float(hour.std()), float(temp.std())],
        "cutsT": cuts_t, "leftT": left_t, "cutsN": cuts_n, "leftN": left_n,
        "avgT": round(float(avg_t), 1), "avgN": round(float(avg_n), 1), "n": int(len(g)),
        "scoreT": round(float(g.loc[target, "if_score"]), 3), "scoreMed": round(float(med), 3),
        "tau": round(tau, 3), "nflag": int(g["if_flag"].sum()),
        "tT": f"{g.loc[target, 'timestamp']:%a %b %d %H:%M}", "vT": round(float(temp[target]), 1),
        "spT": None if pd.isna(g.loc[target, "setpoint"]) else round(float(g.loc[target, "setpoint"]), 1),
        "tN": f"{g.loc[typical, 'timestamp']:%a %b %d %H:%M}", "vN": round(float(temp[typical]), 1),
        "contamination": DEFAULTS["contamination"], "trees": DEFAULTS["trees"],
        "nfeat": len(df.attrs.get("features", [])),
        "title": "Room B1-01 · all four weeks · each dot is one reading",
    }


def constant_payload(df):
    g = _sensor(df, "SAT-AHU-B")
    w = DEFAULTS["window"]
    vals = g["value"]
    rng_prev = (vals.rolling(w).max() - vals.rolling(w).min()).shift(1)
    v = g.loc["2026-10-09 18:00":"2026-10-11 06:00"]
    r = rng_prev.loc[v.index]
    idx = list(v.index)
    start = idx.index(pd.Timestamp("2026-10-10 09:00"))
    flags = [bool(x) for x in v["flatline_flag"]]
    first = flags.index(True)
    return {
        "v": _r(v["value"]), "range": _r(r), "flag": flags,
        "lab": [f"{t:%a %H:%M}" for t in v.index],
        "ticks": [{"i": i, "label": f"{t:%a %H:%M}"} for i, t in enumerate(idx)
                  if t.minute == 0 and t.hour % 6 == 0],
        "START": start, "FIRST": first, "window": w,
        "BEFORE": start - 6,
        "title": "Air handler B · supply air · Oct 9–11",
    }


BUILDERS = {"zscore": zscore_payload, "seasonal": seasonal_payload,
            "iforest": iforest_payload, "constant": constant_payload}


def build_payloads() -> dict[str, dict]:
    df = run_sample()
    return {m: BUILDERS[m](df) for m in MODES}


def player_html(mode: str, payload: dict) -> str:
    if mode not in MODES:
        raise ValueError(f"unknown explainer: {mode}")
    html = TEMPLATE_PATH.read_text(encoding="utf-8")
    return html.replace("__MODE__", mode).replace("__DATA__", json.dumps(payload))
