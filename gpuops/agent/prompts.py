"""What each ability tells the chat model."""

from gpuops.domain.incidents import CATEGORY_MEANINGS

TRIGGER = "trigger"  # the evidence source for what the agent was asked to investigate
# Small models don't see the output schema's enum as text, so the categories are spelled out.
CATEGORIES = "Pick the category from: " + "; ".join(f"{c} ({m})" for c, m in CATEGORY_MEANINGS.items()) + "."

INVESTIGATE = (
    "You investigate GPU fleet incidents. Use the read tools to gather facts and search_knowledge for runbooks "
    "and past incidents, and search_knowledge(kind='lesson') for the lessons you wrote about your own past mistakes. "
    "Propose actions only through the action tools: they wait for the backend's policy. "
    "Cite only what tools returned, by tool name or knowledge document id, or what you were asked to investigate, "
    f"as '{TRIGGER}'. Set node_id and gpu_index to where the problem is. Stop calling tools when you know enough. "
    + CATEGORIES
)
ANSWER = (
    "You answer questions about a GPU fleet. Use the read tools to gather facts, citing only what they returned. "
    "If you find a real problem, also fill in an incident report; otherwise leave it empty. " + CATEGORIES
)
CONCLUDE = (
    "Conclude now from what the tools returned and what you were asked to investigate. Say insufficient_evidence "
    "if they don't settle it."
)
DRAFT_RULE = "Turn the user's request into a monitoring rule."
DRAFT_JOB = "Turn the user's request into a job specification. Leave out what the user didn't say."
LEARN = (
    "You wrote the incident report below, and a person says what was really true. First use the read tools to look "
    "at the real readings of the node and GPU in the report, over the last minutes. Then write a lesson for your "
    "future self; what you concluded and what was true are recorded already. title: what the lesson is about, such "
    "as 'Warm GPU without throttle reasons is healthy'. telling_evidence: the readings, with their numbers, that "
    "should have told your conclusion and the truth apart. applies_when: conditions anyone can check on the "
    "telemetry, each with a metric, a comparison and a number you saw (for example 'VRAM used stays under 80% of "
    "total for 15 minutes', 'no throttle reason is reported'). does_not_apply_when: the look-alike cases where this "
    "lesson would be wrong. rule_of_thumb: one sentence on what to conclude next time, consistent with the rest. "
    "Only what the data and the correction say: no guesses about hidden workloads, other users or possible causes. "
    "Keep it general: never write a name from names_you_must_not_write, nor GPU, job or incident ids. " + CATEGORIES
)
