"""One router per resource. A new resource is a new module here, added to ROUTERS."""

from fastapi import APIRouter

from gpuops.api.routes import actions, fleet, incidents, jobs, node_agent, rules

ROUTERS: list[APIRouter] = [
    node_agent.router,
    fleet.router,
    jobs.router,
    incidents.router,
    rules.router,
    actions.router,
]
