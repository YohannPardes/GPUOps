"""What the routes call. build_system fills one Services and create_app hands it to every route."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated

from fastapi import Depends, Request

from gpuops.actions.service import ActionService
from gpuops.agent.agent import Agent
from gpuops.agent.desk import IncidentDesk
from gpuops.fleet.state import FleetState
from gpuops.monitoring.rule_book import RuleBook
from gpuops.scheduler.scheduler import Scheduler
from gpuops.storage.base import IncidentStore


@dataclass
class Services:
    fleet: FleetState
    scheduler: Scheduler
    rules: RuleBook
    actions: ActionService
    incidents: IncidentStore
    desk: IncidentDesk
    agent: Agent
    node_token: str  # what node agents send as a Bearer token
    clock: Callable[[], datetime]


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


Svc = Annotated[Services, Depends(get_services)]  # a route parameter of this type receives the services
