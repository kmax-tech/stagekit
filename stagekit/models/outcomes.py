"""What one attempt of an LLM call brought, and what became of the call.

A call draws answers from the model until one can be read or its answers run
out (``meta.max_retries`` + 1). An attempt in which the backend raised
(refused connection, time limit, server error, also a refused request) brought
no answer of the model;
it does not use up an answer (``LLMBaseModel._execute_llm_call``). So a call
without a result has one of two causes, and they are kept apart: the model
answered as often as allowed and nothing could be read ("unreadable",
"truncated", "empty"), or backend errors are why answers are missing ("lost";
asking again can still bring them).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, get_args

#: what one answer of the model is, once the parser has seen it
AnswerOutcome = Literal["answered", "unreadable", "truncated", "empty"]
#: what one attempt of a call brought: an answer of the model, or none because the backend raised
AttemptOutcome = Literal["answered", "unreadable", "truncated", "empty", "infrastructure"]
#: what became of a call after its attempts; "lost" is the only one that is not the model's doing
CallOutcome = Literal["answered", "unreadable", "truncated", "empty", "lost"]
CALL_OUTCOMES: tuple[CallOutcome, ...] = get_args(CallOutcome)

#: the finish reason of an answer cut off at the token cap, as the OpenAI-style backends report it
FINISH_REASON_CUT_OFF = "length"


def answer_outcome(*, answer: str, finish_reason: str | None, readable: bool) -> AnswerOutcome:
    """Sort one answer of the model.

    Args:
        answer: The answer text.
        finish_reason: Why the model stopped, as the backend reported it.
        readable: Whether the parser read the answer.

    Returns:
        "answered": the parser read it.
        "truncated": the answer ended at the token cap, with or without text; for a reasoning
            model the trace may have used the whole budget.
        "empty": no text and not cut at the cap; the cause is unknown. It is not taken for a
            timeout: a backend error is only what the backend raises.
        "unreadable": text arrived and the parser refused it (wrong form, a refusal).
    """
    if readable:
        return "answered"
    if finish_reason == FINISH_REASON_CUT_OFF:
        return "truncated"
    if not answer.strip():
        return "empty"
    return "unreadable"


def call_outcome(attempts: Sequence[AttemptOutcome], answers_allowed: int) -> CallOutcome:
    """What became of one call, from its attempts in the order they were made.

    Args:
        attempts: What each attempt brought.
        answers_allowed: How many answers the call may draw from the model; an attempt that
            ended in a backend error brought none and does not count against it.

    Returns:
        "answered" if an answer was read: the first readable answer is the call's result.
        Otherwise "lost" if the model gave fewer answers than allowed, so that backend errors
        are why the call has no result; asking again can still bring one.
        Otherwise the outcome of the last answer: every allowed answer came and none was read.

    Raises:
        ValueError: If no answer is allowed, the model gave more answers than allowed, or one
            after a readable answer.
    """
    if answers_allowed < 1:
        raise ValueError(f"call_outcome(): answers_allowed must be at least 1, got {answers_allowed}")
    answers: list[AttemptOutcome] = [a for a in attempts if a != "infrastructure"]
    if len(answers) > answers_allowed:
        raise ValueError(f"call_outcome(): {len(answers)} answers for {answers_allowed} allowed")
    if "answered" in answers:
        if answers[-1] != "answered" or answers.count("answered") > 1:
            raise ValueError(f"call_outcome(): an answer after the readable one: {list(attempts)}")
        return "answered"
    if len(answers) < answers_allowed:
        return "lost"
    last = answers[-1]
    if last == "answered" or last == "infrastructure":  # both ruled out above; narrows the type
        raise AssertionError(f"call_outcome(): unexpected last answer {last!r}")
    return last
