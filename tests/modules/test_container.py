"""The composition root's own pieces: decision chains per need, the answerers picked from env, and the chat bot
as the entry point runs it. The rest of build_system is covered by the system tests."""

import threading
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
import yaml

from gpuops.container import (
    Dependencies,
    answerers_from_env,
    build_bot,
    build_system,
    control_plane_client,
    decision_chains,
)
from gpuops.decisions.base import DecisionModel, DecisionUnavailable
from gpuops.decisions.rules import RuleDecisions
from gpuops.domain.agent import AgentLimits, Budget
from gpuops.domain.decisions import Answerer, DecisionRoutes, Question, YesNo
from gpuops.domain.fleet import FleetConfig
from gpuops.domain.notifications import Notification
from gpuops.knowledge.vector_store import InMemoryVectorStore
from gpuops.telegram.transport import Button
from tests.fakes import ChatUser, FakeClock, FakeControlPlaneApi, FakeLlm, HashEmbedder, UnavailableDecisions

ADMIN = 1001
WAIT_S = 5  # the most a test waits for another thread; it never sleeps
BUDGET = Budget(max_tool_calls=4, timeout_s=30, max_tokens=50_000)
LIMITS = AgentLimits(incident={"info": BUDGET}, question=BUDGET, drafting=BUDGET, daily_tokens=1_000_000)
FLEET = FleetConfig.model_validate(yaml.safe_load((Path(__file__).parents[1] / "e2e" / "fleet.yaml").read_text()))
ASK: dict[str, Question] = {"retry": YesNo(instructions="Should the job be retried?")}
ASK_WITH_DEFAULT: dict[str, Question] = {"retry": YesNo(instructions="Should the job be retried?", default=False)}


def answering(value: bool) -> FakeLlm:
    """A chat model that answers the retry question once."""
    return FakeLlm(answers=[{"answers": {"retry": {"value": value, "confidence": 0.9}}}])


# Decision chains


def test_there_is_one_chain_per_need() -> None:
    chains = decision_chains(DecisionRoutes(), {"rules": RuleDecisions()})

    assert set(chains) == set(DecisionRoutes.model_fields)


def test_a_chain_moves_on_when_an_answerer_is_down() -> None:
    routes = DecisionRoutes(fast=["jev", "rules"])
    chains = decision_chains(routes, {"jev": UnavailableDecisions(), "rules": RuleDecisions()})

    assert chains["fast"].decide({}, ASK_WITH_DEFAULT)["retry"].value is False


def test_an_answerer_that_is_not_configured_is_left_out() -> None:
    chains = decision_chains(DecisionRoutes(fast=["ollama", "rules"]), {"rules": RuleDecisions()})

    assert chains["fast"].decide({}, ASK_WITH_DEFAULT)["retry"].value is False


def test_a_chain_with_no_answer_is_unavailable() -> None:
    chains = decision_chains(DecisionRoutes(fast=["jev"]), {"jev": UnavailableDecisions()})

    with pytest.raises(DecisionUnavailable):
        chains["fast"].decide({}, ASK)


# Answerers from env


def test_no_settings_no_answerers() -> None:
    assert answerers_from_env({}) == {}


def test_jev_is_there_when_its_key_is_set() -> None:
    assert set(answerers_from_env({"JEV_DECISION_MODEL_KEY": "k"})) == {"jev"}


def test_ollama_is_there_when_its_url_and_model_are_set() -> None:
    env = {"OLLAMA_URL": "http://gpu-pc:11434", "OLLAMA_MODEL": "qwen3:14b"}

    assert set(answerers_from_env(env)) == {"ollama"}


# The system's decisions


def system_with(chat_model: FakeLlm, tmp_path: Path, **answerers: DecisionModel) -> dict[str, DecisionModel]:
    deps = Dependencies(
        llm=chat_model,
        notifier=build_bot(ChatUser(), FakeControlPlaneApi().client, ADMIN),
        embedder=HashEmbedder(),
        vector_store=InMemoryVectorStore(),
        clock=FakeClock(),
        answerers=cast(dict[Answerer, DecisionModel], answerers),
    )
    return dict(build_system(FLEET, tmp_path / "gpuops.db", "token-0123456789", deps, LIMITS).decisions)


def test_the_system_answers_decisions_with_its_chat_model(tmp_path: Path) -> None:
    decisions = system_with(answering(True), tmp_path)

    assert decisions["quality"].decide({}, ASK)["retry"].value is True  # quality tries the llm first


def test_the_system_falls_back_to_the_hard_coded_answer(tmp_path: Path) -> None:
    decisions = system_with(FakeLlm(), tmp_path)  # a chat model with no answer to give

    assert decisions["quality"].decide({}, ASK_WITH_DEFAULT)["retry"].value is False


def test_a_given_answerer_replaces_the_systems_own(tmp_path: Path) -> None:
    decisions = system_with(answering(True), tmp_path, llm=UnavailableDecisions())

    assert decisions["quality"].decide({}, ASK_WITH_DEFAULT)["retry"].value is False


# The chat bot


class WatchedChat(ChatUser):
    """A chat whose test can wait, without sleeping, for the bot's next message."""

    def __init__(self) -> None:
        super().__init__()
        self.arrived = threading.Semaphore(0)

    def send(self, chat_id: int, text: str, buttons: list[list[Button]] | None = None) -> None:
        super().send(chat_id, text, buttons)
        self.arrived.release()

    def next_message(self) -> None:
        assert self.arrived.acquire(timeout=WAIT_S), "the bot sent nothing"


class SlowQuestions:
    """The control plane's API, where a question gets no answer until the test lets it through."""

    def __init__(self, api: FakeControlPlaneApi) -> None:
        self.api = api
        self.answer_now = threading.Event()

    def post(self, url: str, *, json: Any = None) -> httpx.Response:
        if url == "/api/questions":
            assert self.answer_now.wait(WAIT_S)
        return self.api.client.post(url, json=json)


def test_the_bot_is_a_notifier() -> None:
    chat = ChatUser()

    build_bot(chat, FakeControlPlaneApi().client, ADMIN).notify(
        Notification(severity="info", title="Hello", text="from GPUOps")
    )

    [(chat_id, text, _)] = chat.sent
    assert chat_id == ADMIN and "Hello" in text


def test_without_workers_a_question_is_answered_before_poll_returns() -> None:
    chat, api = ChatUser(), FakeControlPlaneApi(answer="Thermal throttling.")
    bot = build_bot(chat, api.client, ADMIN)

    chat.says(ADMIN, "Why is it slow?")
    bot.poll()

    assert "Thermal throttling." in chat.sent[-1][1]


def test_with_workers_a_press_is_not_held_up_behind_a_question() -> None:
    chat, api = WatchedChat(), SlowQuestions(FakeControlPlaneApi(pending=["a1"], answer="Thermal throttling."))
    bot = build_bot(chat, api, ADMIN, question_workers=1)

    chat.says(ADMIN, "Why is it slow?")
    chat.presses(ADMIN, Button(label="Approve", data="approve:a1"))
    bot.poll()  # returns while the question still waits for its answer

    chat.next_message()
    assert "approved" in chat.sent[-1][1]
    api.answer_now.set()
    chat.next_message()
    assert "Thermal throttling." in chat.sent[-1][1]


def test_run_handles_the_chat_on_its_thread_until_stopped() -> None:
    chat, api = WatchedChat(), FakeControlPlaneApi(answer="Thermal throttling.")
    bot, stop = build_bot(chat, api.client, ADMIN), threading.Event()
    thread = threading.Thread(target=bot.run, args=(stop,))
    thread.start()

    chat.says(ADMIN, "Why is it slow?")
    chat.next_message()
    stop.set()
    thread.join(WAIT_S)

    assert "Thermal throttling." in chat.sent[-1][1]
    assert not thread.is_alive()


def test_the_control_plane_client_waits_longer_than_a_question_may_take() -> None:
    client = control_plane_client("http://control-plane:8000", LIMITS)

    assert client.base_url == httpx.URL("http://control-plane:8000")
    assert client.timeout.read is not None and client.timeout.read > LIMITS.question.timeout_s
