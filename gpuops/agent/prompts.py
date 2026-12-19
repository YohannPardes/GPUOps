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
    "You wrote the incident report below, and a person says what was really true. Write a short lesson for your future "
    "self: the symptoms, what you concluded, what was actually true, and the evidence that should have told the two "
    "apart. Make it general, about the pattern, not about this node, GPU, job or id, so it helps on other cases. Use "
    "only what the report and the correction say. " + CATEGORIES
)
