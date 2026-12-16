"""Turns a plain-language request into a RuleDraft. The only place the LLM touches rules: once, at creation."""

from langchain_core.messages import HumanMessage, SystemMessage

from gpuops.domain.monitoring import RuleDraft
from gpuops.llm.base import LlmProvider

INSTRUCTIONS = (
    "Turn the administrator's request into one GPU fleet monitoring rule. Use only the metrics, comparators, "
    "severities and actions the schema allows. Durations are in seconds."
)


class InvalidRuleDraft(Exception):
    """The model couldn't produce a draft that validates. Nothing should be saved."""


class RuleDrafter:
    def __init__(self, llm: LlmProvider) -> None:
        self._llm = llm

    def draft(self, text: str) -> RuleDraft:
        """One structured-output call. Raises InvalidRuleDraft if the answer isn't a valid RuleDraft."""
        model = self._llm.chat_model().with_structured_output(RuleDraft)
        try:
            draft = model.invoke([SystemMessage(INSTRUCTIONS), HumanMessage(text)])
        except ValueError as e:  # pydantic's ValidationError and LangChain's parse errors are both ValueErrors
            raise InvalidRuleDraft(str(e)) from e
        assert isinstance(draft, RuleDraft)
        return draft
