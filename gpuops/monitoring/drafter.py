"""Turns a plain-language request into a RuleDraft. The only place the LLM touches rules: once, at creation."""

from gpuops.domain.monitoring import RuleDraft
from gpuops.llm.base import LlmProvider


class InvalidRuleDraft(Exception):
    """The model couldn't produce a draft that validates. Nothing should be saved."""


class RuleDrafter:
    def __init__(self, llm: LlmProvider) -> None:
        self._llm = llm

    def draft(self, text: str) -> RuleDraft:
        """One structured-output call. Raises InvalidRuleDraft if the answer isn't a valid RuleDraft."""
        raise NotImplementedError
