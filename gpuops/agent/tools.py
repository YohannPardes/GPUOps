"""The agent's tools. Read tools return facts as JSON; action tools never act, they only file an ActionProposal
that the actions module's policy runs or holds for approval."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from langchain_core.tools import BaseTool

from gpuops.agent.loop import Trace
from gpuops.domain.actions import ActionKind, ActionProposal
from gpuops.domain.jobs import JobSpec, Placement
from gpuops.fleet.cloud.base import CloudProvider
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.storage.base import JobStore, MetricsStore, NodeStore

# files a proposal: (kind, params, reason, incident_id) -> the proposal, with its id and permission set
Propose = Callable[[ActionKind, dict[str, Any], str, str | None], ActionProposal]


@dataclass
class Backend:
    """What the tools read and file through, provided by the other modules."""

    metrics: MetricsStore
    nodes: NodeStore
    jobs: JobStore
    knowledge: KnowledgeBase
    cloud: dict[str, CloudProvider]
    estimate: Callable[[JobSpec], Placement]  # a dry run of placement, by the scheduler
    propose: Propose
    clock: Callable[[], datetime]


def make_tools(backend: Backend, trace: Trace, incident_id: str | None = None) -> list[BaseTool]:
    """Every read tool and every action tool, one per ActionKind. Search hits are recorded in trace.docs_retrieved,
    filed proposals in trace.actions_filed; proposals are linked to incident_id."""
    raise NotImplementedError
