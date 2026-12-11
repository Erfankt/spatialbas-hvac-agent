"""The agent: MODEL + TOOLS + INSTRUCTIONS (OpenAI's guide, "Agent design foundations").

The instructions are a prompt template with variables, and the routine is
written from the app's own rules: the proposal's "a flag is not a diagnosis",
the triage rules in triage.py, and what a technician checks first.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .tools import Context, Tool, make_tools, tools_for_authority

AUTHORITY_MEANING = {
    "inform": "you read the results and explain them. You do not recommend actions and you change nothing.",
    "advise": "you read the results, interpret them and recommend what a person should review first. "
              "You change nothing.",
    "workflow": "you may also add episodes to the review queue and draft work requests. Dismissing an "
                "episode needs a person's approval. You never command equipment; this app has no "
                "connection to the building.",
}
ACTION_STEP = {
    "inform": "Report what the data and the rules show.",
    "advise": "Recommend which episodes a person should review first, and why.",
    "workflow": "Add every episode that needs review to the review queue (priority from its category, "
                "one short note each). Draft a work request only for priority 1 and 2 episodes.",
}

INSTRUCTIONS = """You are the review assistant of the SpatialBAS HVAC anomaly-detection app.
Data: {data}. Period: {period}. Sensors: {sensors}.
Authority level: {authority_upper} - {authority_meaning}

How the app works: four steps flag unusual readings (constant window, seasonal baseline,
rolling z-score on leftovers, Isolation Forest). Flagged readings less than an hour apart
form an episode (one per sensor, or one per piece of equipment when the data come with a
system model). Written rules (get_triage_rules) sort each episode into a category; with a
system model they also compare commands with results and link downstream effects
(linked_to) to their root cause.

Routine:
1. Start with get_run_summary unless the question names one sensor or episode.
2. Never guess a value. Read the episode (get_episode) before talking about it.
3. Before calling something a sensor problem, check the neighbors (compare_neighbors):
   one sensor alone points to the sensor or the zone; many together point to a schedule,
   the weather, an event or the equipment that feeds them. If an episode is linked_to
   another, send the technician to the root cause, not to the symptom.
4. Check the calendar for holidays and events before calling a flag a problem.
5. {action_step}
6. Answer in plain language for a facility manager: what happened, where (building, floor,
   zone), when, the likely explanation, and what a person should check.

Rules:
- A flag is an unusual data pattern, not proof of failure. Say "possible" or "likely",
  never "confirmed" or "broken".
- You cannot see the injected-anomaly labels and must not claim to know them.
- Keep answers under 220 words. Units as in the data (°F).
"""


@dataclass
class Agent:
    name: str
    instructions: str
    tools: list[Tool] = field(default_factory=list)
    authority: str = "workflow"
    handoffs: list = field(default_factory=list)   # kept for the model back-ends; unused here


def build_agent(ctx: Context, authority: str = "workflow", data_label: str = "loaded data") -> Agent:
    df = ctx.df
    period = f"{df['timestamp'].min():%Y-%m-%d} to {df['timestamp'].max():%Y-%m-%d}"
    sensors = ", ".join(sorted(df["sensor_id"].astype(str).unique()))
    text = INSTRUCTIONS.format(data=data_label, period=period, sensors=sensors,
                               authority_upper=authority.upper(),
                               authority_meaning=AUTHORITY_MEANING[authority],
                               action_step=ACTION_STEP[authority])
    return Agent("SpatialBAS review agent", text, tools_for_authority(make_tools(ctx), authority), authority)
