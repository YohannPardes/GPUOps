"""The backend's check of a conclusion against what really happened in the run."""

from typing import Any

from gpuops.agent.loop import Trace
from gpuops.domain.incidents import Grounded, IncidentReport


def ground[G: Grounded](conclusion: G, trace: Trace) -> G:
    """Keeps only evidence whose source is a tool that ran or a document that was retrieved, and only knowledge
    sources that were retrieved. It checks where each piece of evidence came from, not what it says.
    An IncidentReport's action_ids become the proposals really filed. A run cut
    short, or a conclusion left without evidence, is insufficient evidence with low confidence."""
    sources = trace.tools_called | trace.docs_retrieved
    evidence = [e for e in conclusion.evidence if e.source in sources]
    insufficient = conclusion.insufficient_evidence or trace.exhausted or not evidence
    checked: dict[str, Any] = {
        "evidence": evidence,
        "knowledge_sources": [d for d in conclusion.knowledge_sources if d in trace.docs_retrieved],
        "insufficient_evidence": insufficient,
        "confidence": "low" if insufficient else conclusion.confidence,
    }
    if isinstance(conclusion, IncidentReport):
        checked["action_ids"] = list(trace.actions_filed)
    return conclusion.model_copy(update=checked)
