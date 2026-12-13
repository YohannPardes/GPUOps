"""Jev, TypeSafe's decision-only model: about 300 ms and $0.00002 a call."""

from typing import Any

import httpx

from gpuops.decisions.base import DecisionModel
from gpuops.domain.decisions import Decision, Question

JEV_URL = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL = "jev-latest"


class JevDecisionModel(DecisionModel):
    def __init__(self, api_key: str, client: httpx.Client | None = None, timeout_s: float = 15) -> None:
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=timeout_s)

    def decide(self, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        raise NotImplementedError
