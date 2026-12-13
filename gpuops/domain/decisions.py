"""Small typed decisions (route, triage, classify, check) asked of a cheap decision model instead of the chat LLM."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field


class YesNo(BaseModel):
    type: Literal["yes_no"] = "yes_no"
    instructions: str


class Choice(BaseModel):
    type: Literal["choice"] = "choice"
    instructions: str
    options: dict[str, str] = Field(min_length=2)  # option key -> what it means


class Score(BaseModel):
    type: Literal["score"] = "score"
    instructions: str
    levels: list[str] = Field(min_length=2, max_length=10)  # lowest first


Question = Annotated[YesNo | Choice | Score, Field(discriminator="type")]


class Decision(BaseModel):
    """yes_no: value is a bool. choice: an option key. score: the expected level index (may be fractional)."""

    value: bool | str | float
    confidence: float = Field(ge=0, le=1)  # callers compare it to their threshold from config.yaml
    probabilities: dict[str, float] = {}  # choice: per option key
