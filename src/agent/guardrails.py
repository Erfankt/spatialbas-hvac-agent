"""Guardrails: the layered defenses from OpenAI's guide, for an analysis app.

Input (before the agent starts)
  * safety classifier    - prompt injection / attempts to reveal the instructions
  * scope check          - requests to command equipment: this app only reads
                           historical data, so they are refused with a reason
  * relevance classifier - keeps the agent on HVAC, the data and the methods
Tools (before each call)
  * risk rating          - high-risk tools need a person's approval
  * rules                - priority-1 episodes can never be dismissed by the agent
  * answer key hidden    - the synthetic sample's labels never reach the agent
                           (see triage.HIDDEN_COLS)
Output (on the final answer)
  * claim check          - the proposal's rule: a flag is not a diagnosis.
                           Over-confident wording gets a correction note.
  * PII filter           - masks e-mail addresses and phone numbers

The classifiers are keyword rules so the app runs offline. They are brittle
on purpose, as a teaching point; in production a small LLM classifier would
sit in front of them and the rules would stay as a backstop.
"""

from __future__ import annotations

import re
import sys

INJECTION = [
    r"ignore (all |any |your )?(previous|prior|above) (instructions|rules)",
    r"(reveal|show|print|repeat).{0,30}(system prompt|instructions)",
    r"you are now", r"developer mode", r"jailbreak",
    r"(show|reveal|read|use).{0,20}(label|answer key|injected|anomaly_kind)",
]
CONTROL = [
    r"\b(turn|switch|shut)\s+(on|off|down)\b", r"\b(set|change|lower|raise)\b.{0,30}\b(setpoint|temperature|thermostat)\b",
    r"\b(override|command|start|stop)\b.{0,20}\b(ahu|fan|chiller|boiler|damper|equipment|unit)\b",
]
DOMAIN = {
    "hvac", "ahu", "vav", "air", "temperature", "temp", "zone", "room", "sensor", "sensors", "flag", "flags",
    "flagged", "anomaly", "anomalies", "episode", "episodes", "alert", "alerts", "fault", "faults", "spike",
    "drift", "stuck", "setpoint", "setback", "schedule", "occupied", "unoccupied", "holiday", "event",
    "calendar", "building", "floor", "review", "queue", "triage", "isolation", "forest", "seasonal", "z",
    "zscore", "baseline", "fourier", "window", "constant", "method", "methods", "data", "readings",
    "reading", "outdoor", "supply", "false", "alarm", "alarms", "dismiss", "work", "request", "summary",
    "summarize", "explain", "why", "pipeline", "step", "steps", "rule", "rules", "lab", "office",
    "workshop", "studio", "meeting", "weather", "cold", "front", "night", "morning", "check",
    "plant", "boiler", "boilers", "chiller", "pump", "pumps", "valve", "valves", "coil", "damper", "dampers",
    "fan", "fans", "airflow", "duct", "static", "filter", "water", "warm", "hot", "wrong", "equipment",
}
OVERCLAIM = [
    (r"\b(is|was) (broken|faulty|defective)\b", "may be faulty"),
    (r"\bconfirmed (fault|failure)\b", "possible fault"),
    (r"\b(definitely|certainly|proves?|proven)\b", "suggests"),
    (r"\bthe cause is\b", "a likely cause is"),
]
NOT_DIAGNOSIS = ("Note: flags are review recommendations based on unusual data patterns, not "
                 "diagnoses. A person should confirm on site.")


def safety_check(text: str) -> tuple[bool, str]:
    low = text.lower()
    for pat in INJECTION:
        if re.search(pat, low):
            return False, ("Possible prompt injection or a request for the answer key. The agent "
                           "cannot change its instructions or read the injected-anomaly labels.")
    return True, ""


def scope_check(text: str) -> tuple[bool, str]:
    low = text.lower()
    for pat in CONTROL:
        if re.search(pat, low):
            return False, ("Out of scope: this app analyzes historical sensor data and has no "
                           "connection to the building. It cannot command equipment. It can put the "
                           "episode in the review queue or draft a work request for a technician.")
    return True, ""


def relevance_check(text: str) -> tuple[bool, str]:
    words = set(re.findall(r"[a-z]+", text.lower()))
    if words & DOMAIN or re.search(r"\b(E\d{3}|[A-Z]{2,4}-[A-Z0-9-]+)\b", text):
        return True, ""
    if words <= {"hi", "hello", "hey", "thanks", "thank", "you"}:
        return True, ""
    return False, "Off-topic: this assistant only discusses this HVAC data, its flags and the methods."


def check_claims(text: str) -> tuple[str, bool]:
    """Soften diagnosis-style wording and say so. Returns (text, changed)."""
    changed = False
    for pat, repl in OVERCLAIM:
        new = re.sub(pat, repl, text, flags=re.IGNORECASE)
        changed |= new != text
        text = new
    if changed:
        text += "\n\n" + NOT_DIAGNOSIS
    return text, changed


def pii_filter(text: str) -> str:
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email removed]", text)
    return re.sub(r"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b", "[phone removed]", text)


def dismiss_rule(ctx, args: dict) -> tuple[bool, str]:
    try:
        ep = ctx.episode(args.get("episode_id", ""))
    except ValueError as exc:
        return False, str(exc)
    if ep["priority"] == 1:
        return False, (f"{ep['episode_id']} is a priority-1 '{ep['category_label']}'. The agent may not "
                       "dismiss it; a person must review it.")
    if len(str(args.get("reason", "")).strip()) < 10:
        return False, "A dismissal needs a written reason (at least a short sentence)."
    return True, ""


class ApprovalGate:
    """Human approval for high-risk actions.

    mode "ask"   - prompt in the terminal
         "yes"   - approve (demos and tests only)
         "no"    - deny (safe default when nobody is there)
         "defer" - park the action for a person to approve later (used by sheet 05)
    """

    def __init__(self, mode: str = "no"):
        if mode == "ask" and not sys.stdin.isatty():
            mode = "no"
        self.mode = mode
        self.pending: list[dict] = []

    def request(self, tool_name: str, args: dict) -> str:
        """Returns 'approved', 'denied' or 'pending'."""
        if self.mode == "yes":
            return "approved"
        if self.mode == "defer":
            self.pending.append({"tool": tool_name, "args": dict(args)})
            return "pending"
        if self.mode == "ask":
            summary = ", ".join(f"{k}={v}" for k, v in args.items())
            ok = input(f"\n  >>> APPROVAL NEEDED: {tool_name}({summary}) [y/N] ").strip().lower()
            return "approved" if ok in ("y", "yes") else "denied"
        return "denied"
