# stagekit/models/backends/labkit_backend.py
"""Answers through labkit: the model is a `models.toml` alias, the call
``labkit.run.llm.complete_response``, the cache labkit's cache of raw
answers (``labkit.run.llm_cache.Cache``).

A labkit cache belongs to one labkit run (it writes the run's
``llm-calls.jsonl`` and fixes its mode — normal, replay, repeat — when the
run opens it). The caller opens it and binds it around the pipeline with
:func:`answers_through`; every call of this backend then goes through it.
Without a binding, a call goes to the model uncached.

Parsing stays in stagekit (``LLMBaseModel``): the cache holds raw answers,
so a corrected parser applies to them at once. stagekit's own cache of
parsed answers (``meta.enable_cache``) is the wrong second store here:
building a model on this backend with it on raises ValueError.

A retry after a parse failure (``meta.max_retries``) asks labkit for
another answer to the same call: the number of answers that did not parse
goes to ``Cache.complete`` as ``redraw``, and each redraw is stored under
its own key. A continued run reads every stored redraw and asks the model
only for the next one. ``redraw`` is passed from 1 on, so a first answer
works with any labkit; a retry needs a labkit whose ``Cache.complete``
takes ``redraw`` (after 0.119.0) and is refused as a
``BackendContractError`` without it, since that labkit would hand back the
stored answer; the retry loop stops there, and the item fails with error
type ``backend_contract`` after two attempts, the refused one counted.
``attempts`` in labkit's ``Cache.complete`` are its transport retries of
one call, in stagekit's ``LLMCallResult`` the passes of the retry loop.
Without a bound cache nothing is stored, and every call asks the model.
labkit retries transport errors itself.

Several independent answers to one prompt (a task's ``sample_slot``, e.g.
three generations per argument) are a second thing beside the redraw: each
slot is one answer the caller wants, and each can be unreadable and drawn
again. The slot goes to ``Cache.complete`` as ``LABKIT_SAMPLE_ARGUMENT``,
so labkit keys each slot's answers apart. A labkit whose ``Cache.complete``
lacks that argument keys all slots alike and would hand the first stored
answer back for each; a call with a slot is refused there as a
``BackendContractError``. A call without a slot passes no such argument,
so its stored answers keep their key.

The token cap is ``model.max_tokens``, sent as given; unset (None),
labkit sends its own default (``labkit.run.llm.DEFAULT_MAX_TOKENS``, 512),
which cuts off a reasoning model whose trace counts against the cap. labkit
keys its cache on the cap as sent.

One call is sent at a time unless the caller names more where it binds the
cache (``answers_through(cache, simultaneous_calls=N)``): a served model
that answers several requests at once can answer each differently
(server-side batching), so the number is a condition of the measurement,
and the caller that owns the run sets and records it. A batch then sends
the smaller of that number and ``meta.max_workers``. labkit's cache takes
calls from several threads: each key's answer is written once as a whole
file, and the lines of ``llm-calls.jsonl`` are appended under a lock
(labkit 0.121.0, ``labkit/run/llm_cache.py``, ``labkit/formats/files.py``
``write_once``); two calls with the same key at once both ask the model,
and the first stored answer is the one later runs read.

labkit is an optional dependency (``pip install stagekit[labkit]``),
imported when a call is made.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from stagekit.models.backends.backends_base import (
    FINISH_REASON_UNKNOWN,
    Answer,
    BackendContractError,
    LLMBackend,
)
from stagekit.models.backends.factory import register_backend
from stagekit.models.llm_cache import CacheCorruptionError, CacheMiss

if TYPE_CHECKING:
    from labkit.run.llm_cache import Cache

#: the argument of labkit's ``Cache.complete`` that names one of several independent answers to
#: the same call. In no labkit release up to 0.120.0; if labkit names it otherwise, change it here.
LABKIT_SAMPLE_ARGUMENT = "sample"

#: calls the backend sends at the same time when no binding names another number
ONE_CALL_AT_A_TIME = 1


@dataclass(frozen=True)
class _Binding:
    """What `answers_through` binds: the cache, and how many calls may go through it at once."""

    cache: Cache
    simultaneous_calls: int


#: the binding made by `answers_through`, one per process, under the key "cache"
_bound: dict[str, _Binding] = {}
_bound_lock = threading.Lock()


@contextmanager
def answers_through(cache: Cache, *, simultaneous_calls: int = ONE_CALL_AT_A_TIME) -> Generator[None, None, None]:
    """Route every call of the labkit backend through CACHE while the block runs.

    Args:
        simultaneous_calls: How many calls a batch may send at the same time
            while the block runs (the backend's ``max_safe_workers``); the
            batch sends the smaller of this and ``meta.max_workers``. Above
            1, a served model can answer differently than asked one call at
            a time (module docstring).

    Raises:
        ValueError: SIMULTANEOUS_CALLS is not an int of 1 or more.
        RuntimeError: When another cache is bound already — two caches in
            one process would mix two runs' records.
    """
    if type(simultaneous_calls) is not int or simultaneous_calls < 1:
        raise ValueError(f"simultaneous_calls must be an int of 1 or more, got {simultaneous_calls!r}")
    with _bound_lock:
        if "cache" in _bound:
            raise RuntimeError("a labkit cache is bound already; one run at a time")
        _bound["cache"] = _Binding(cache, simultaneous_calls)
    try:
        yield
    finally:
        with _bound_lock:
            del _bound["cache"]


def labkit_cache_bound() -> bool:
    """Whether a labkit cache is bound (`answers_through`): then every call of
    this backend goes through it, else to the model uncached."""
    return "cache" in _bound


def _which_answer(cache: Cache, *, redraw: int, sample_slot: str | None) -> dict[str, Any]:
    """The arguments that ask ``cache.complete`` for another answer than the first one of the call.

    Returns:
        ``redraw`` if it is above 0, the sample slot under ``LABKIT_SAMPLE_ARGUMENT`` if one is
        given; empty for the first answer without a slot, which every labkit takes.

    Raises:
        BackendContractError: ``cache.complete`` lacks an argument that is needed: that labkit
            would hand back the answer it stored for the call before.
    """
    accepted = inspect.signature(cache.complete).parameters
    arguments: dict[str, Any] = {}  # splatted into complete(); a narrower value type fits no single parameter
    if redraw > 0:
        if "redraw" not in accepted:
            raise BackendContractError(
                "the answer did not parse, and this labkit's Cache.complete takes no "
                "`redraw`: a retry would read the same stored answer again — install a "
                "labkit after 0.119.0, or set meta.max_retries=0"
            )
        arguments["redraw"] = redraw
    if sample_slot is not None:
        if LABKIT_SAMPLE_ARGUMENT not in accepted:
            raise BackendContractError(
                f"the call asks for sample slot {sample_slot!r}, and this labkit's Cache.complete "
                f"takes no `{LABKIT_SAMPLE_ARGUMENT}`: every slot would read the one stored answer "
                "— install a labkit that keys independent answers, or bind one cache per slot"
            )
        arguments[LABKIT_SAMPLE_ARGUMENT] = sample_slot
    return arguments


@register_backend("labkit")
class LabkitBackend(LLMBackend):
    """``model_name`` is the `models.toml` alias; temperature and token cap are sent as given.

    One request at a time, as stagekit's ollama backend with one server,
    unless the bound cache's binding names more (`answers_through`).
    """

    name = "labkit"
    config_fields = ("max_tokens",)

    @property
    def max_safe_workers(self) -> int:  # type: ignore[override]  # the base class holds a fixed number
        """Calls a batch may send at once: the binding's number, 1 without a binding."""
        binding = _bound.get("cache")
        return ONE_CALL_AT_A_TIME if binding is None else binding.simultaneous_calls

    def __init__(self, model_name: str, temperature: float = 1, max_tokens: int | None = None):
        """Args:
            max_tokens: The answer's token cap (``model.max_tokens``); None
                leaves it to labkit, which then sends 512.
        """
        super().__init__(model_name, temperature)
        self.max_tokens = max_tokens

    def generate(self, prompt: str, *, redraw: int = 0, sample_slot: str | None = None) -> Answer:
        """One completion through the bound cache, or uncached without one.

        Args:
            redraw: How many answers to PROMPT did not parse before this
                call; from 1 on it is passed to the bound cache, which
                stores each redraw under its own key. Without a bound cache
                the model is asked anew at any number.
            sample_slot: Which of several independent answers to PROMPT this
                call asks for; passed to the bound cache, which stores each
                slot's answers apart. None: the call's only answer.

        Raises:
            CacheMiss: A replay found no stored answer (labkit's CacheMiss,
                re-raised as stagekit's so the run stops instead of
                retrying).
            CacheCorruptionError: A stored entry is not one.
            BackendContractError: A redraw or a sample slot is asked of a
                bound cache whose ``complete`` takes no argument for it.
        """
        from labkit.run import llm, llm_cache

        binding = _bound.get("cache")
        cache = None if binding is None else binding.cache
        try:
            if cache is None:
                response = llm.complete_response(
                    self.model_name, prompt, temperature=self.temperature, max_tokens=self.max_tokens,
                )
            else:
                response = cache.complete(
                    self.model_name, prompt, temperature=self.temperature, max_tokens=self.max_tokens,
                    **_which_answer(cache, redraw=redraw, sample_slot=sample_slot),
                ).response
        except llm_cache.CacheMiss as exc:
            raise CacheMiss(f"labkit replay: {exc}") from exc
        except llm_cache.CacheCorruptionError as exc:
            raise CacheCorruptionError(f"labkit cache: {exc}") from exc
        return Answer(
            raw=response.text, thinking=response.thinking,
            finish_reason=response.finish_reason or FINISH_REASON_UNKNOWN,
        )
