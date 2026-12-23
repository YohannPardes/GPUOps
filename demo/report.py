"""The agent's incident reports as text for a terminal: the cause, and where each piece of evidence came from."""

from gpuops.domain.actions import ActionProposal
from gpuops.domain.fleet import FleetConfig
from gpuops.domain.incidents import IncidentReport


def report_text(incidents: list[IncidentReport], actions: list[ActionProposal], fleet: FleetConfig) -> str:
    """One block per incident, in the order given, with the actions it proposed. Simulated machines are marked."""
    simulated = {n.id for n in fleet.nodes if n.source == "replay"}
    blocks = []
    for i in incidents:
        where = f"{i.node_id} (simulated machine)" if i.node_id in simulated else i.node_id or "the fleet"
        lines = [f"=== {where}: {i.category}, confidence {i.confidence}   {i.incident_id}"]
        lines.append(f"Cause: {i.probable_root_cause or 'not established, insufficient evidence'}")
        lines += [f"  [{e.source}] {e.observation}" for e in i.evidence]
        lines += [f"  proposes {a.kind} ({a.status}): {a.reason}" for a in actions if a.incident_id == i.incident_id]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
