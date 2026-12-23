"""The run loop from OpenAI's guide.

    while not finished:
        ask the model what to do next
        no tool call  -> final answer (exit)
        tool calls    -> run each one through the guardrails, then loop

Other exits: an input guardrail trips, too many turns, or too many tool
errors. The last two hand the question to a person (the guide's "plan for
human intervention").
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import guardrails as G
from .agents import Agent
from .tools import Context


@dataclass
class Step:
    tool: str
    kind: str
    risk: str
    args: dict
    outcome: str          # "ok" | "error" | "blocked" | "pending" | "denied"
    result: dict


@dataclass
class RunResult:
    final_output: str
    status: str                     # "completed" | "guardrail_tripped" | "escalated"
    steps: list[Step] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    claims_corrected: bool = False


class Runner:
    def __init__(self, model, ctx: Context, approval: G.ApprovalGate,
                 audit_path: str | Path | None = None, max_turns: int = 14, max_tool_errors: int = 3,
                 on_step=None):
        self.model, self.ctx, self.approval = model, ctx, approval
        self.audit_path = Path(audit_path) if audit_path else None
        self.max_turns, self.max_tool_errors = max_turns, max_tool_errors
        self.on_step = on_step

    def _audit(self, **entry) -> None:
        if not self.audit_path:
            return
        entry["logged_at"] = datetime.now().isoformat(timespec="seconds")
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def run(self, agent: Agent, user_input: str, history: list[dict] | None = None) -> RunResult:
        history = history if history is not None else []
        for name, check in (("safety", G.safety_check), ("scope", G.scope_check),
                            ("relevance", G.relevance_check)):
            ok, reason = check(user_input)
            if not ok:
                self._audit(event="guardrail_tripped", guardrail=name, input=user_input)
                return RunResult(reason, "guardrail_tripped", [], history)

        # A model's own output items matter only inside one run, and another model or
        # another key may not be able to read them.
        for m in history:
            m.pop("raw", None)
        history.append({"role": "user", "content": user_input})
        steps: list[Step] = []
        errors = 0
        for turn in range(1, self.max_turns + 1):
            decision = self.model.decide(agent, history)
            if not decision.tool_calls:
                text, corrected = G.check_claims(G.pii_filter(decision.text or ""))
                history.append({"role": "assistant", "content": text})
                self._audit(event="final_answer", turns=turn, claims_corrected=corrected)
                return RunResult(text, "completed", steps, history, corrected)
            history.append({"role": "assistant", "content": decision.text,
                            "tool_calls": decision.tool_calls,
                            **({"raw": decision.raw} if decision.raw else {})})
            for call in decision.tool_calls:
                step = self._execute(agent, call)
                steps.append(step)
                if self.on_step:
                    self.on_step(step)
                errors += step.outcome == "error"
                history.append({"role": "tool", "tool_call_id": call["id"], "name": call["name"],
                                "content": json.dumps(step.result, default=str)})
            if errors >= self.max_tool_errors:
                return self._escalate(f"{errors} tool errors", steps, history)
        return self._escalate(f"no answer after {self.max_turns} turns", steps, history)

    def _escalate(self, why, steps, history) -> RunResult:
        self._audit(event="escalated", reason=why)
        return RunResult(f"I could not finish this reliably ({why}). Please look at it on sheet 03, "
                         "or ask a narrower question.", "escalated", steps, history)

    def _execute(self, agent: Agent, call: dict) -> Step:
        name, args = call["name"], call.get("arguments") or {}
        tool = next((t for t in agent.tools if t.name == name), None)
        if tool is None:
            self._audit(event="tool_refused", tool=name)
            return Step(name, "?", "?", args, "error",
                        {"error": f"Tool '{name}' is not available at this authority level."})
        if name == "dismiss_episode":
            ok, reason = G.dismiss_rule(self.ctx, args)
            if not ok:
                self._audit(event="tool_blocked", tool=name, args=args, reason=reason)
                return Step(name, tool.kind, tool.risk, args, "blocked",
                            {"status": "blocked_by_guardrail", "reason": reason})
        if tool.risk == "high":
            verdict = self.approval.request(name, args)
            self._audit(event="approval", tool=name, args=args, verdict=verdict)
            if verdict != "approved":
                msg = ("Waiting for a person to approve this on sheet 05." if verdict == "pending"
                       else "A person did not approve this action.")
                return Step(name, tool.kind, tool.risk, args, verdict, {"status": verdict, "reason": msg})
        try:
            result = tool.func(**args)
            outcome = "ok"
        except Exception as exc:  # noqa: BLE001 - every failure goes back to the model
            result, outcome = {"error": str(exc)}, "error"
        self._audit(event="tool_call", tool=name, kind=tool.kind, risk=tool.risk, args=args, outcome=outcome)
        return Step(name, tool.kind, tool.risk, args, outcome, result)
