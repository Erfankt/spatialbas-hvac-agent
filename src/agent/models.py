"""
The MODEL part of the agent: the "brain" that decides what to do next.

Three interchangeable back-ends with the same method,
    decide(agent, history) -> Decision(text, tool_calls):

  * OfflineModel   - scripted stand-in (offline.py), so the app runs with no
                     API key. Its "reasoning" is hand-written Python that follows
                     the routine; it does not understand language.
  * OpenAIModel    - any OpenAI chat model with function calling (pip install openai)
  * AnthropicModel - any Claude model with tool use (pip install anthropic)

History is kept in one neutral format and translated for each provider:
    {"role": "user", "content": "..."}
    {"role": "assistant", "content": "..." or None, "tool_calls": [{"id", "name", "arguments"}]}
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


def _tool_specs(agent) -> list[dict]:
    specs = [t.schema() for t in agent.tools]
    for h in agent.handoffs:
        specs.append({"name": h.handoff_tool_name(),
                      "description": f"Hand the conversation off to the {h.name}.",
                      "parameters": {"type": "object", "properties": {}, "required": []}})
    return specs


# =========================================================== real LLMs
class OpenAIModel:
    def __init__(self, model: str | None = None, api_key: str | None = None):
        from openai import OpenAI  # imported here so offline use needs no install
        self.client = OpenAI(api_key=api_key) if api_key else OpenAI()  # else reads OPENAI_API_KEY
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5-mini")  # check OpenAI's current model list

    @staticmethod
    def to_messages(agent, history: list[dict]) -> list[dict]:
        msgs = [{"role": "system", "content": agent.instructions}]
        for m in history:
            if m["role"] == "user":
                msgs.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                out = {"role": "assistant", "content": m.get("content")}
                if m.get("tool_calls"):
                    out["tool_calls"] = [{"id": c["id"], "type": "function",
                                          "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                                         for c in m["tool_calls"]]
                msgs.append(out)
            elif m["role"] == "tool":
                msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        return msgs

    def decide(self, agent, history: list[dict]) -> Decision:
        tools = [{"type": "function", "function": s} for s in _tool_specs(agent)]
        kwargs = {"model": self.model, "messages": self.to_messages(agent, history)}
        if tools:
            kwargs["tools"] = tools
        msg = self.client.chat.completions.create(**kwargs).choices[0].message
        calls = [{"id": c.id, "name": c.function.name, "arguments": json.loads(c.function.arguments or "{}")}
                 for c in (msg.tool_calls or [])]
        return Decision(text=msg.content, tool_calls=calls)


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


def make_model(name: str, api_key: str | None = None, model: str | None = None):
    if name == "openai":
        return OpenAIModel(model or None, api_key)
    if name == "anthropic":
        return AnthropicModel(model or None, api_key)
    from .offline import OfflineModel
    return OfflineModel()
