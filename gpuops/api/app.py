"""The HTTP API: the routers, the services they call, and how domain errors become status codes."""

from collections.abc import Callable

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from gpuops.actions.service import ActionNotFound, NotPending
from gpuops.agent.agent import AgentUnavailable, DraftRefused
from gpuops.api.routes import ROUTERS
from gpuops.api.services import Services
from gpuops.fleet.state import UnknownNode
from gpuops.monitoring.rule_book import BuiltinRuleProtected, RuleOutOfFleet, UnknownRule
from gpuops.scheduler.scheduler import UnknownJob

# Domain errors any route may raise, and the status each one means
STATUS_OF: dict[type[Exception], int] = {
    UnknownNode: status.HTTP_404_NOT_FOUND,
    UnknownJob: status.HTTP_404_NOT_FOUND,
    UnknownRule: status.HTTP_404_NOT_FOUND,
    ActionNotFound: status.HTTP_404_NOT_FOUND,
    NotPending: status.HTTP_409_CONFLICT,
    BuiltinRuleProtected: status.HTTP_409_CONFLICT,
    DraftRefused: status.HTTP_422_UNPROCESSABLE_CONTENT,
    RuleOutOfFleet: status.HTTP_422_UNPROCESSABLE_CONTENT,
    AgentUnavailable: status.HTTP_503_SERVICE_UNAVAILABLE,
}


def create_app(services: Services) -> FastAPI:
    app = FastAPI(title="GPUOps")
    app.state.services = services
    for router in ROUTERS:
        app.include_router(router)
    for error, code in STATUS_OF.items():
        app.add_exception_handler(error, _answer_with(code))
    return app


def _answer_with(code: int) -> Callable[[Request, Exception], JSONResponse]:
    def handler(request: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=code)

    return handler
