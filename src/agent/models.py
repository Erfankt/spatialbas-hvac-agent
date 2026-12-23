"""
The MODEL part of the agent: the "brain" that decides what to do next.

Three interchangeable back-ends with the same method,
    decide(agent, history) -> Decision(text, tool_calls):

  * OfflineModel   - scripted stand-in (offline.py), so the app runs with no
                     API key. Its "reasoning" is hand-written Python that follows
                     the routine; it does not understand language.
  * OpenAIModel    - an OpenAI model through the Responses API (pip install openai)
  * AnthropicModel - any Claude model with tool use (pip install anthropic)

History is kept in one neutral format and translated for each provider:
    {"role": "user", "content": "..."}
    {"role": "assistant", "content": "..." or None, "tool_calls": [{"id", "name", "arguments"}], "raw": optional}
    {"role": "tool", "tool_call_id": "...", "name": "...", "content": "<json>"}
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field


@dataclass
class Decision:
    text: str | None = None
    tool_calls: list[dict] = field(default_factory=list)
    raw: list[dict] | None = None      # the provider's own output items, to send back unchanged


def _tool_specs(agent) -> list[dict]:
    specs = [t.schema() for t in agent.tools]
    for h in agent.handoffs:
        specs.append({"name": h.handoff_tool_name(),
                      "description": f"Hand the conversation off to the {h.name}.",
                      "parameters": {"type": "object", "properties": {}, "required": []}})
    return specs


# =========================================================== real LLMs
# USD per million tokens, from OpenAI's pricing page on 23 December 2026
# (standard service, requests under 272,000 tokens). Check before relying on it.
OPENAI_PRICES = {
    "gpt-6.2-sol": dict(new=2.00, cached=0.10, write=2.50, out=10.00),
    "gpt-6.3-astra": dict(new=8.00, cached=0.40, write=10.00, out=40.00),
}
OPENAI_DEFAULT = "gpt-6.2-sol"
MAX_OUTPUT_TOKENS = 8000          # per model call, thinking included


class SpendingLimit(RuntimeError):
    """The session has used up its own spending limit."""


def new_ledger() -> dict:
    """What a session has used so far. Share one between models to add it up."""
    return {"calls": 0, "input": 0, "cached": 0, "output": 0, "usd": 0.0}


class OpenAIModel:
    """An OpenAI model through the Responses API.

    The instructions go first and never change during a run, so OpenAI can
    reuse them at a lower price. Nothing is stored at OpenAI between calls
    (``store=False``); instead the model's own output, with its encrypted
    reasoning, is sent back after every tool result so it does not lose its
    train of thought.
    """

    def __init__(self, model: str | None = None, api_key: str | None = None, client=None,
                 ledger: dict | None = None, limit_usd: float | None = None):
        if client is None:
            from openai import OpenAI  # imported here so offline use needs no install
            client = OpenAI(api_key=api_key) if api_key else OpenAI()  # else reads OPENAI_API_KEY
        self.client = client
        self.model = model or os.getenv("OPENAI_MODEL", OPENAI_DEFAULT)
        self.ledger = new_ledger() if ledger is None else ledger
        self.limit_usd = limit_usd

    @staticmethod
    def to_input(agent, history: list[dict]) -> list[dict]:
        items = [{"role": "developer", "content": agent.instructions}]
        for m in history:
            if m["role"] == "user":
                items.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant" and m.get("raw"):
                items.extend(m["raw"])
            elif m["role"] == "assistant":
                if m.get("content"):
                    items.append({"role": "assistant", "content": m["content"]})
                items.extend({"type": "function_call", "call_id": c["id"], "name": c["name"],
                              "arguments": json.dumps(c["arguments"])} for c in m.get("tool_calls") or [])
            elif m["role"] == "tool":
                items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
        return items

    def _create(self, **kwargs):
        """One paid call: checked against the limit before, added to the ledger after."""
        if self.limit_usd is not None and self.ledger["usd"] >= self.limit_usd:
            raise SpendingLimit(f"This session reached its own limit of ${self.limit_usd:.2f}, so the agent stopped.")
        resp = self.client.responses.create(model=self.model, store=False, **kwargs)
        u = resp.usage
        if u is not None:
            d = u.input_tokens_details
            cached, write = getattr(d, "cached_tokens", 0) or 0, getattr(d, "cache_write_tokens", 0) or 0
            # A model that is not in the list is counted at the highest price, never as free.
            price = OPENAI_PRICES.get(self.model) or max(OPENAI_PRICES.values(), key=lambda p: p["out"])
            self.ledger["calls"] += 1
            self.ledger["input"] += u.input_tokens
            self.ledger["cached"] += cached
            self.ledger["output"] += u.output_tokens
            self.ledger["usd"] += (max(0, u.input_tokens - cached - write) * price["new"] + cached * price["cached"]
                                   + write * price["write"] + u.output_tokens * price["out"]) / 1e6
        return resp

    def decide(self, agent, history: list[dict]) -> Decision:
        kwargs = {"input": self.to_input(agent, history), "max_output_tokens": MAX_OUTPUT_TOKENS}
        tools = [{"type": "function", "strict": False, **s} for s in _tool_specs(agent)]
        if tools:
            kwargs["tools"] = tools
        if re.match(r"gpt-[5-9]|o\d", self.model):       # models that think before they answer
            kwargs.update(reasoning={"effort": "medium"}, include=["reasoning.encrypted_content"])
        resp = self._create(**kwargs)
        calls = []
        for o in resp.output:
            if o.type == "function_call":
                try:
                    args = json.loads(o.arguments or "{}")
                except ValueError:                       # cut off mid-way: the tool will report it back
                    args = {"unreadable_arguments": True}
                calls.append({"id": o.call_id, "name": o.name, "arguments": args})
        text = resp.output_text or None
        if not calls and not text:
            text = "I ran out of room before I could finish. Please ask a narrower question."
        return Decision(text=text, tool_calls=calls,
                        raw=[o.to_dict(mode="json") for o in resp.output] if calls else None)

    def check(self) -> None:
        """The smallest useful call: does this key work with this model?"""
        self._create(input="Reply with the word: ready", max_output_tokens=100)


def explain_error(exc: Exception) -> str:
    """An API problem in words a person can act on. Never repeats the key."""
    code, kind = getattr(exc, "status_code", None), str(getattr(exc, "code", "") or "")
    if isinstance(exc, SpendingLimit):
        return f"{exc} Raise the limit on sheet 05 to go on."
    if isinstance(exc, ImportError):
        return "The model's package is not installed. Run: pip install -r requirements.txt"
    if code == 401 or "api_key" in str(exc).lower():
        return "The key is missing or was not accepted. Paste the lab's API key again, without spaces."
    if code == 429 and "quota" in (kind + str(exc)).lower():
        return "The account has no credit left for this project."
    if code == 429:
        return "Too many requests in a short time. Wait a minute and try again."
    if code in (403, 404):
        return "This key may not use that model. Choose the other model, or ask who manages the account."
    if code is None and type(exc).__name__ in ("APIConnectionError", "APITimeoutError"):
        return "The model's service could not be reached. Check the internet connection."
    return f"The model call failed ({type(exc).__name__}{f', {code}' if code else ''})."


class AnthropicModel:
    def __init__(self, model: str | None = None, api_key: str | None = None):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")

    @staticmethod
    def to_messages(history: list[dict]) -> list[dict]:
        msgs: list[dict] = []
        for m in history:
            if m["role"] == "user":
                msgs.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"]}
                           for c in m.get("tool_calls", [])]
                msgs.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                # Claude expects all results of one turn inside a single user message
                if msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], list):
                    msgs[-1]["content"].append(block)
                else:
                    msgs.append({"role": "user", "content": [block]})
        return msgs

    def decide(self, agent, history: list[dict]) -> Decision:
        tools = [{"name": s["name"], "description": s["description"], "input_schema": s["parameters"]}
                 for s in _tool_specs(agent)]
        kwargs = {"model": self.model, "max_tokens": 2000, "system": agent.instructions,
                  "messages": self.to_messages(history)}
        if tools:
            kwargs["tools"] = tools
        resp = self.client.messages.create(**kwargs)
        text = " ".join(b.text for b in resp.content if b.type == "text").strip() or None
        calls = [{"id": b.id, "name": b.name, "arguments": b.input} for b in resp.content if b.type == "tool_use"]
        return Decision(text=text, tool_calls=calls)


def make_model(name: str, api_key: str | None = None, model: str | None = None,
               ledger: dict | None = None, limit_usd: float | None = None):
    """``ledger`` and ``limit_usd`` track and cap spending (OpenAI only)."""
    if name == "openai":
        return OpenAIModel(model or None, api_key, ledger=ledger, limit_usd=limit_usd)
    if name == "anthropic":
        return AnthropicModel(model or None, api_key)
    from .offline import OfflineModel
    return OfflineModel()
