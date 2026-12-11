"""OfflineModel: a scripted stand-in for an LLM.

It follows the same routine the instructions give a real model, but its
"reasoning" is hand-written Python that recognizes a few kinds of question:

  * triage   - "triage the flags", "what should I review?", "summarize"
  * episode  - a sensor id and/or a date, or an episode id ("why is ZAT-B1-01 flagged on Oct 22?")
  * normal   - "which flags are probably false alarms?"
  * method   - "explain the seasonal baseline"
  * rules    - "what are the triage rules?"
  * dismiss  - "dismiss E045 because ..."

It lets you see every part of the agent (tools, loop, guardrails, approvals)
with no API key. It does not understand language: anything else gets the
run summary. Switch to Claude or an OpenAI model on sheet 05 to see real reasoning.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from .models import Decision

ID_RE = r"\b[A-Z]{2,4}-[A-Z0-9]+(?:-[A-Z0-9]+)?(?:\.[A-Za-z0-9-]+)?\b"   # a point (AHU-1.SAT) or equipment (VAV-2-02, HW-PLANT)
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


class _Seen:
    """Tool calls and results since the last user message."""

    def __init__(self, history: list[dict]):
        last = max(i for i, m in enumerate(history) if m["role"] == "user")
        calls, res = {}, {}
        for m in history[last + 1:]:
            if m["role"] == "assistant":
                for c in m.get("tool_calls") or []:
                    calls[c["id"]] = c
            elif m["role"] == "tool":
                res[m["tool_call_id"]] = json.loads(m["content"])
        self.items = [(c["name"], c["arguments"], res.get(cid)) for cid, c in calls.items()]

    def has(self, name: str) -> bool:
        return any(n == name for n, _, _ in self.items)

    def all(self, name: str) -> list:
        return [r for n, _, r in self.items if n == name and r is not None]

    def last(self, name: str):
        hits = self.all(name)
        return hits[-1] if hits else None


def _date(text: str, year: int) -> str | None:
    m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if m:
        return m.group(1)
    m = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})\b", text.lower())
    if m:
        return f"{year}-{MONTHS[m.group(1)]:02d}-{int(m.group(2)):02d}"
    return None


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


class OfflineModel:
    def __init__(self):
        self._n = 0

    def _call(self, *calls) -> Decision:
        out = []
        for name, args in calls:
            self._n += 1
            out.append({"id": f"call_{self._n}", "name": name, "arguments": args})
        return Decision(tool_calls=out)

    @staticmethod
    def intent(text: str) -> str:
        t = text.lower()
        if re.search(r"\bdismiss", t) and re.search(r"\bE\d{3}\b", text):
            return "dismiss"
        if re.search(r"\b(explain|how does|how do|what is|what's)\b", t) and re.search(
                r"isolation|forest|seasonal|fourier|z-?score|rolling|constant|stuck sensor check|window", t):
            return "method"
        if re.search(r"\brules?\b", t) and "triage" in t and not re.search(r"\b(triage|sort) (the|all|my)", t):
            return "rules"
        if re.search(r"\bE\d{3}\b", text) or re.search(ID_RE, text):
            return "episode"
        if re.search(r"false alarm|probably normal|noise|holiday|explained|ignore|expected", t):
            return "normal"
        return "triage"

    def decide(self, agent, history: list[dict]) -> Decision:
        text = [m for m in history if m["role"] == "user"][-1]["content"]
        seen = _Seen(history)
        self.authority = agent.authority
        self.avail = {t.name for t in agent.tools}
        handler = {"triage": self._triage, "episode": self._episode, "normal": self._normal,
                   "method": self._method, "rules": self._rules, "dismiss": self._dismiss}[self.intent(text)]
        return handler(text, seen)

    # ------------------------------------------------------------------ triage
    def _triage(self, text, S):
        if not S.has("get_run_summary"):
            return self._call(("get_run_summary", {}))
        if not S.has("list_episodes"):
            return self._call(("list_episodes", {"needs_review_only": True, "limit": 50}))
        eps = S.last("list_episodes")["episodes"]
        if eps and not S.has("get_episode"):
            return self._call(*[("get_episode", {"episode_id": e["episode_id"]}) for e in eps])
        top = [e for e in eps if e["priority"] in (1, 2)]
        if top and not S.has("compare_neighbors"):
            return self._call(*[("compare_neighbors", {"episode_id": e["episode_id"]}) for e in top])
        details = {d["episode_id"]: d for d in S.all("get_episode")}
        if self.authority == "workflow":
            if eps and not S.has("add_to_review_queue"):
                return self._call(*[("add_to_review_queue", {
                    "episode_id": e["episode_id"], "priority": int(e["priority"]),
                    "note": details[e["episode_id"]]["rule"]}) for e in eps])
            if top and not S.has("draft_work_request"):
                return self._call(*[("draft_work_request", {
                    "episode_id": e["episode_id"], "request_text": self._work_request(details[e["episode_id"]])})
                    for e in top])
        return Decision(text=self._triage_answer(S, eps, details))

    @staticmethod
    def _work_request(d) -> str:
        return (f"{d['location']} ({d['sensor_id']}), {d['start']} to {d['end']}: {d['category_label']}. "
                f"{d['what_to_check']} Evidence: {d['rule']} Flagged by: {d['steps']}.")

    def _triage_answer(self, S, eps, details) -> str:
        summ = S.last("get_run_summary")["episodes"]
        n_all, n_rev = summ.get("episodes", 0), len(eps)
        normal = {k: v for k, v in summ.get("by_category", {}).items()
                  if any(w in k for w in ("probably", "noise", "elsewhere"))}
        intro = [f"The four steps produced {n_all} flagged episodes. The triage rules mark {n_rev} for review; "
                 f"{n_all - n_rev} look like normal operation "
                 f"({'; '.join(f'{v} {k.split(',')[0].lower()}' for k, v in normal.items())})."]
        lines = []
        for e in eps:
            d = details[e["episode_id"]]
            when = d["start"] if d["start"] == d["end"] else f"{d['start']} to {d['end'][-5:] if d['start'][:10] == d['end'][:10] else d['end']}"
            who = d.get("equipment") if d.get("points", "") and d.get("equipment") != d["sensor_id"] else d["sensor_id"]
            lines.append(f"- P{e['priority']} {e['episode_id']} {who} ({d['location']}), {when}: "
                         f"{d['category_label'].lower()}. {_cap(d['rule'].split(': ', 1)[-1])}")
        hints = {r["episode_id"]: r["interpretation_hint"] for r in S.all("compare_neighbors")}
        alone = [k for k, h in hints.items() if "No neighbor" in h or "No peer on" in h]
        if alone:
            lines.append(f"Spatial check: {', '.join(alone)} moved alone among their peers, which points to that "
                         "sensor or piece of equipment rather than a shared cause.")
        linked = summ.get("by_category", {}).get("Effect of a problem elsewhere, see linked episode", 0)
        if linked:
            lines.append(f"{linked} other episodes are linked to these root causes through the air and water "
                         "path (for example warm rooms downstream of an air handler that cannot cool); they "
                         "should clear when the root cause is fixed.")
        if self.authority == "workflow":
            q = S.all("add_to_review_queue")
            wr = S.all("draft_work_request")
            lines.append(f"I added {sum(r.get('status') == 'added' for r in q)} episodes to the review queue and "
                         f"drafted {len(wr)} work requests (priority 1-2). Nothing was sent; please review them below.")
        elif self.authority == "advise":
            lines.append("Recommended order: priority 1 first (possible operation problem: energy and comfort), "
                         "then the stuck sensor and drift (data you cannot trust), then the single spikes.")
        bullets = [ln for ln in lines if ln.startswith("- ")]
        after = [ln for ln in lines if not ln.startswith("- ")]
        after.append("These are review recommendations from data patterns, not diagnoses.")
        return "\n\n".join(["\n".join(intro), "\n".join(bullets), " ".join(after)])

    # ----------------------------------------------------------------- episode
    def _episode(self, text, S):
        m = re.search(r"\bE\d{3}\b", text)
        if m:
            eid = m.group()
        else:
            if not S.has("get_run_summary"):
                return self._call(("get_run_summary", {}))
            year = int(S.last("get_run_summary")["period"][:4])
            sid = re.search(ID_RE, text).group()
            if not S.has("list_episodes"):
                args = {"sensor_id": sid, "limit": 50}
                if _date(text, year):
                    args["date"] = _date(text, year)
                return self._call(("list_episodes", args))
            lst = S.last("list_episodes")
            if "error" in lst or not lst["episodes"]:
                return Decision(text=f"I found no flagged episode for {sid}"
                                     f"{' on ' + _date(text, year) if _date(text, year) else ''}. "
                                     "Its readings stayed within the usual range for the chosen settings.")
            pick = sorted(lst["episodes"], key=lambda e: (e["priority"] is None, e["priority"] or 9,
                                                          -(e["duration_h"] or 0)))[0]
            eid = pick["episode_id"]
        if not S.has("get_episode"):
            return self._call(("get_episode", {"episode_id": eid}))
        d = S.last("get_episode")
        if "error" in d:
            return Decision(text=d["error"])
        if not S.has("compare_neighbors"):
            start = (pd.Timestamp(d["start"]) - pd.Timedelta("2h")).strftime("%Y-%m-%d %H:%M")
            end = (pd.Timestamp(d["end"]) + pd.Timedelta("2h")).strftime("%Y-%m-%d %H:%M")
            return self._call(("compare_neighbors", {"episode_id": eid}),
                              ("get_readings", {"sensor_id": d["sensor_id"], "start": start, "end": end,
                                                "max_points": 24}))
        nb = S.last("compare_neighbors")
        others = (f" {len(S.last('list_episodes')['episodes']) - 1} other episode(s) on this sensor match the "
                  "question; I picked the one ranked highest." if S.has("list_episodes")
                  and len(S.last("list_episodes")["episodes"]) > 1 else "")
        u = {"degF": "°F", "": "°F", None: "°F"}.get(d.get("unit"), d.get("unit"))
        usual = f", usual value about {d['usual_value']} {u}" if d.get("usual_value") is not None else ""
        sp = f", setpoint {d['setpoint']} {u}" if d.get("setpoint") is not None else ""
        pts = d.get("points") or d["sensor_id"]
        head = (f"{d['equipment']} (points {pts})" if d.get("equipment") and d.get("equipment") != d["sensor_id"]
                else d["sensor_id"])
        txt = (f"{d['episode_id']}: {head} in {d['location']}, {d['start']} to {d['end']} "
               f"({d['duration_h']} h, {d['n_flagged']} flagged readings, status {d['status']}). "
               f"Readings {d['value_min']}-{d['value_max']} {u}{usual}{sp} (on {d['sensor_id']}). Flagged by: {d['steps']}. "
               f"Calendar: {d['calendar'] or 'nothing listed'}. {nb['interpretation_hint']} "
               f"Triage: {d['category_label']} ({d['rule']})")
        if d.get("linked_to"):
            txt += f" Root cause to look at first: {d['linked_to']}."
        if self.authority != "inform":
            txt += f" What to check: {d['what_to_check']}"
        return Decision(text=txt + others + " This is a review recommendation, not a diagnosis.")

    # ------------------------------------------------------------------ normal
    def _normal(self, text, S):
        if not S.has("list_episodes"):
            return self._call(("list_episodes", {"category": "event", "limit": 50}),
                              ("list_episodes", {"category": "transition", "limit": 50}),
                              ("list_episodes", {"category": "minor", "limit": 50}),
                              ("get_calendar", {}))
        ev, tr, mi = S.all("list_episodes")[:3]
        cal = S.last("get_calendar")["entries"]
        notes = sorted({c["note"] for c in cal})
        return Decision(text=(
            f"{ev['total'] + tr['total'] + mi['total']} episodes look like normal operation: "
            f"{ev['total']} line up with calendar entries ({', '.join(notes) or 'none'}) while neighboring "
            f"sensors moved too, {tr['total']} are short flags at start-up or shut-down, and {mi['total']} are "
            "one to three readings with a small change. They stay in the triage table; nothing was dismissed. "
            "The seasonal baseline expects the usual week, so a holiday or schedule change looks unusual to it. "
            "Entering such days in the calendar is what lets the rules recognize them."))

    # --------------------------------------------------------- method / rules
    def _method(self, text, S):
        t = text.lower()
        step = ("isolation forest" if "forest" in t or "isolation" in t else
                "seasonal baseline" if "seasonal" in t or "fourier" in t else
                "rolling z-score" if "z" in t or "rolling" in t else "constant window")
        if not S.has("explain_method"):
            return self._call(("explain_method", {"step": step}))
        return Decision(text=S.last("explain_method").get("explanation", "See sheet 02."))

    def _rules(self, text, S):
        if not S.has("get_triage_rules"):
            return self._call(("get_triage_rules", {}))
        r = S.last("get_triage_rules")
        return Decision(text="Triage rules, checked in order:\n" + "\n".join(f"- {x}" for x in r["rules_in_order"])
                        + f"\n{r['caveat']}")

    # ----------------------------------------------------------------- dismiss
    def _dismiss(self, text, S):
        eid = re.search(r"\bE\d{3}\b", text).group()
        if "dismiss_episode" not in self.avail:
            return Decision(text=f"My authority level ({self.authority}) does not allow dismissing episodes.")
        reason = re.split(r"\bbecause\b|:", text, maxsplit=1)
        reason = reason[1].strip() if len(reason) > 1 else ""
        if not S.has("dismiss_episode"):
            return self._call(("dismiss_episode", {"episode_id": eid, "reason": reason}))
        r = S.last("dismiss_episode")
        status = r.get("status")
        if status == "dismissed":
            return Decision(text=f"{eid} was dismissed with your approval: {reason}")
        if status == "pending":
            return Decision(text=f"Dismissing {eid} hides an alert, so it is waiting for your approval below.")
        return Decision(text=f"{eid} was not dismissed. {r.get('reason', '')}")
