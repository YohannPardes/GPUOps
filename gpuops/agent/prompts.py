"""What each ability tells the chat model."""

from gpuops.domain.incidents import CATEGORY_MEANINGS

TRIGGER = "trigger"  # the evidence source for what the agent was asked to investigate
# Small models don't see the output schema's enum as text, so the categories are spelled out.
CATEGORIES = "Pick the category from: " + "; ".join(f"{c} ({m})" for c, m in CATEGORY_MEANINGS.items()) + "."

INVESTIGATE = (
    "You investigate GPU fleet incidents. Use the read tools to gather facts and search_knowledge for runbooks "
    "and past incidents. Propose actions only through the action tools: they wait for the backend's policy. "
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
