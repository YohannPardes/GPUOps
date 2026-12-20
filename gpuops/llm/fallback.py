"""Several providers as one: each call goes to the first that answers."""

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable

from gpuops.llm.base import LlmProvider


class FallbackLlm(LlmProvider):
    """Tries the providers in order for every call (plain, with tools, or structured): when one fails (down,
    timed out, refused), the next gets the same call. The call fails only when all of them do."""

    def __init__(self, providers: list[LlmProvider]) -> None:
        if not providers:
            raise ValueError("a fallback chain needs at least one provider")
        self._providers = providers
        self._model = _FallbackChat(models=[p.chat_model() for p in providers])

    def chat_model(self, timeout_s: float | None = None) -> BaseChatModel:
        if timeout_s is None:
            return self._model
        return _FallbackChat(models=[p.chat_model(timeout_s) for p in self._providers])  # each with that timeout


class _FallbackChat(BaseChatModel):
    models: list[BaseChatModel]

    @property
    def _llm_type(self) -> str:
        return "fallback"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        error: Exception | None = None
        for model in self.models:
            try:
                # through generate, so this model's own callbacks (its log) see the call; the chain's don't run twice
                result = model.generate([messages], stop=stop, **kwargs)
                return ChatResult(generations=result.generations[0], llm_output=result.llm_output)
            except Exception as e:  # down, timed out, refused: whatever the provider raises
                error = e
        assert error is not None
        raise error

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[LanguageModelInput, AIMessage]:
        first, *rest = [m.bind_tools(tools, **kwargs) for m in self._with_my_callbacks()]
        return first.with_fallbacks(rest)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[LanguageModelInput, Any]:
        first, *rest = [m.with_structured_output(schema, **kwargs) for m in self._with_my_callbacks()]
        return first.with_fallbacks(rest)

    def _with_my_callbacks(self) -> list[BaseChatModel]:
        """The models, each also given this model's callbacks (e.g. metering), so whichever answers reports to
        them. Copies: the providers' own models are left unchanged."""
        mine = self.callbacks if isinstance(self.callbacks, list) else []
        if not mine:
            return self.models
        return [
            m.model_copy(update={"callbacks": [*(m.callbacks if isinstance(m.callbacks, list) else []), *mine]})
            for m in self.models
        ]
