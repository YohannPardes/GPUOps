"""The backend's check of a conclusion against what really happened in the run."""

from gpuops.agent.loop import Trace
from gpuops.domain.incidents import Grounded


def ground[G: Grounded](conclusion: G, trace: Trace) -> G:
    """Keeps only evidence whose source is a tool that ran or a document that was retrieved, and only knowledge
    sources that were retrieved. An IncidentReport's action_ids become the proposals really filed. A run cut
    short, or a conclusion left without evidence, is insufficient evidence with low confidence."""
    raise NotImplementedError
