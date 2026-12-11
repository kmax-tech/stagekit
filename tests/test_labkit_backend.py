"""The labkit backend: calls go through the bound labkit cache, a replay miss stops the run.

labkit's cache needs a labkit run; these tests bind a stand-in with the
same ``complete`` signature. The real cache runs in fallacy-detection's
area experiments/02-pilot-bigbench-zs-raw (step 4b of the stagekit plan, labkit docs/notes/2026-11-03-stagekit-plan.md).
"""

from threading import Barrier
from types import SimpleNamespace

import pytest
from labkit.run import llm, llm_cache

from stagekit.models.backends.factory import build_backend
from stagekit.models.backends.labkit_backend import (
    LabkitBackend,
    answers_through,
    labkit_cache_bound,
)
from stagekit.models.llm_cache import CacheCorruptionError, CacheMiss
from stagekit.prompts.base import PromptTemplate
from tests.llm_harness import FakeParser, HarnessModel, meta_cfg, model_cfg


def _response(text, finish_reason="stop"):
    return SimpleNamespace(text=text, thinking="trace", finish_reason=finish_reason)


class FakeCache:
    """labkit's ``Cache.complete`` as the backend calls it, answering or raising."""

    def __init__(self, error=None):
        self.calls = []
        self.redraws = []
        self.samples = []
        self.error = error

    def complete(self, alias, prompt, *, temperature=None, max_tokens=None, redraw=0, sample=None):
        self.calls.append((alias, prompt, temperature, max_tokens))
        self.redraws.append(redraw)
        self.samples.append(sample)
        if self.error is not None:
            raise self.error
        which = f"answer {redraw}" if sample is None else f"answer {redraw} of sample {sample}"
        return SimpleNamespace(response=_response(f"{which} to {prompt}"), origin=None)


class CacheWithoutRedraw:
    """``Cache.complete`` of a labkit up to 0.119.0: no ``redraw`` argument, and none for a sample."""

    def __init__(self):
        self.calls = 0

    def complete(self, alias, prompt, *, temperature=None, max_tokens=None):
        self.calls += 1
        return SimpleNamespace(response=_response("stored answer"), origin=None)


def _backend(**overrides):
    return build_backend(model_cfg(backend="labkit", model_name="llama3.2", temperature=0.3, **overrides))


def test_a_call_goes_through_the_bound_cache():
    cache = FakeCache()
    backend = _backend()
    with answers_through(cache):
        answer = backend.generate("p")
    assert isinstance(backend, LabkitBackend)
    assert (answer.raw, answer.thinking, answer.finish_reason) == ("answer 0 to p", "trace", "stop")
    assert cache.calls == [("llama3.2", "p", 0.3, None)]


def test_without_a_binding_the_model_is_asked_uncached(monkeypatch):
    calls = []
    monkeypatch.setattr(
        llm, "complete_response",
        lambda alias, prompt, *, temperature=None, max_tokens=None:
            calls.append((alias, prompt, temperature, max_tokens)) or _response("x"),
    )
    assert _backend().generate("p").raw == "x"
    assert calls == [("llama3.2", "p", 0.3, None)]


def test_the_binding_ends_with_the_block_and_is_one_at_a_time(monkeypatch):
    monkeypatch.setattr(llm, "complete_response", lambda *a, **k: _response("uncached"))
    with answers_through(FakeCache()):
        with pytest.raises(RuntimeError, match="bound already"):
            with answers_through(FakeCache()):
                pass
    assert _backend().generate("p").raw == "uncached"


def test_one_request_at_a_time_unless_the_binding_names_more(monkeypatch):
    backend = _backend()
    assert backend.max_safe_workers == 1
    with answers_through(FakeCache()):
        assert backend.max_safe_workers == 1
    with answers_through(FakeCache(), simultaneous_calls=4):
        assert backend.max_safe_workers == 4
    assert backend.max_safe_workers == 1


@pytest.mark.parametrize("not_a_count", [0, -1, 2.0, True])
def test_a_binding_refuses_a_number_of_simultaneous_calls_that_is_no_count(not_a_count):
    with pytest.raises(ValueError, match="simultaneous_calls"):
        with answers_through(FakeCache(), simultaneous_calls=not_a_count):
            pass
    assert not labkit_cache_bound()


class CacheThatWaitsForFour(FakeCache):
    """Answers only once four calls are inside ``complete`` together; alone, a call times out."""

    def __init__(self):
        super().__init__()
        self.together = Barrier(4)

    def complete(self, alias, prompt, **arguments):
        self.together.wait(timeout=5)
        return super().complete(alias, prompt, **arguments)


def test_a_batch_sends_as_many_calls_at_once_as_the_binding_names():
    """Eight tasks with 50 configured workers: the binding's 4 is the limit that holds, and each
    task gets the answer to its own prompt."""
    cache = CacheThatWaitsForFour()
    model = HarnessModel(
        model_cfg(backend="labkit"), meta_cfg(max_workers=50, max_retries=0), backend=_backend(),
    )
    template = PromptTemplate(name="t", template_str="Q: $question", required_fields=["question"])
    tasks = [{"question": str(i), "item_id": f"i{i}"} for i in range(8)]
    with answers_through(cache, simultaneous_calls=4):
        results = model.run_llm_tasks_with(template=template, parser=FakeParser(), tasks=tasks, desc="d")
    assert [r.value for r in results] == [{"text": f"answer 0 to Q: {i}"} for i in range(8)]


def test_a_replay_miss_stops_the_call_instead_of_being_retried():
    """labkit's CacheMiss becomes stagekit's, which the retry loop re-raises."""
    cache = FakeCache(error=llm_cache.CacheMiss("no stored answer"))
    model = HarnessModel(model_cfg(backend="labkit"), meta_cfg(max_retries=3), backend=_backend())
    with answers_through(cache), pytest.raises(CacheMiss, match="labkit replay"):
        model._execute_llm_call(
            prompt="p", parser_fields={}, max_retries=3, prompt_version="v1", item_id="i1",
        )
    assert len(cache.calls) == 1


def test_an_unreadable_answer_is_drawn_again_under_the_next_redraw_number():
    """labkit stores every answer under its key; without the number a retry
    reads the stored, unreadable answer again."""
    from tests.llm_harness import FakeParser

    cache = FakeCache()
    model = HarnessModel(
        model_cfg(backend="labkit"), meta_cfg(max_retries=3), backend=_backend(), parser=FakeParser(script=["none", "none"]),
    )
    with answers_through(cache):
        result = model._execute_llm_call(
            prompt="p", parser_fields={}, max_retries=3, prompt_version="v1", item_id="i1",
        )
    assert cache.redraws == [0, 1, 2]
    assert (result.success, result.attempts, result.raw_response) == (True, 3, "answer 2 to p")


def test_a_labkit_without_redraw_ends_the_retry_instead_of_reading_the_same_answer():
    """Up to labkit 0.119.0 a second call reads the stored answer again:
    retrying is refused once, as a fault of the setup, not repeated."""
    from tests.llm_harness import FakeParser

    cache = CacheWithoutRedraw()
    model = HarnessModel(
        model_cfg(backend="labkit"), meta_cfg(max_retries=3), backend=_backend(), parser=FakeParser(script=["none"]),
    )
    with answers_through(cache):
        result = model._execute_llm_call(
            prompt="p", parser_fields={}, max_retries=3, prompt_version="v1", item_id="i1",
        )
    assert cache.calls == 1
    assert (result.success, result.attempts, result.error_type) == (False, 2, "backend_contract")
    assert "redraw" in (result.error or "")


def test_each_sample_slot_is_its_own_stored_answer():
    """Three independent answers to one prompt: each slot goes to labkit, which keys it."""
    cache = FakeCache()
    model = HarnessModel(model_cfg(backend="labkit"), meta_cfg(max_retries=0), backend=_backend())
    with answers_through(cache):
        results = [
            model._execute_llm_call(
                prompt="p", parser_fields={}, max_retries=0, prompt_version="v1", item_id="i1", sample_slot=slot,
            )
            for slot in ("g1", "g2", "g3")
        ]
    assert cache.samples == ["g1", "g2", "g3"]
    assert [r.raw_response for r in results] == [
        "answer 0 of sample g1 to p", "answer 0 of sample g2 to p", "answer 0 of sample g3 to p",
    ]


def test_a_call_without_a_sample_slot_names_none_to_labkit():
    """The stored answers of every run made so far keep their key."""

    class CacheRefusingSample(FakeCache):
        def complete(self, alias, prompt, *, temperature=None, max_tokens=None, redraw=0):
            return super().complete(alias, prompt, temperature=temperature, max_tokens=max_tokens, redraw=redraw)

    cache = CacheRefusingSample()
    with answers_through(cache):
        assert _backend().generate("p").raw == "answer 0 to p"


def test_an_unreadable_answer_of_a_sample_is_drawn_again_within_that_sample():
    from tests.llm_harness import FakeParser

    cache = FakeCache()
    model = HarnessModel(
        model_cfg(backend="labkit"), meta_cfg(max_retries=1), backend=_backend(), parser=FakeParser(script=["none"]),
    )
    with answers_through(cache):
        result = model._execute_llm_call(
            prompt="p", parser_fields={}, max_retries=1, prompt_version="v1", item_id="i1", sample_slot="g2",
        )
    assert (cache.redraws, cache.samples) == ([0, 1], ["g2", "g2"])
    assert result.raw_response == "answer 1 of sample g2 to p"


def test_a_labkit_without_samples_refuses_a_sample_slot_instead_of_reading_one_answer_for_all():
    """Such a labkit keys the three calls alike and would hand the first answer back three times."""
    cache = CacheWithoutRedraw()
    model = HarnessModel(model_cfg(backend="labkit"), meta_cfg(max_retries=3), backend=_backend())
    with answers_through(cache):
        result = model._execute_llm_call(
            prompt="p", parser_fields={}, max_retries=3, prompt_version="v1", item_id="i1", sample_slot="g1",
        )
    assert cache.calls == 0
    assert (result.success, result.attempts, result.error_type) == (False, 1, "backend_contract")
    assert "sample" in (result.error or "")


def test_a_corrupt_entry_stops_too():
    cache = FakeCache(error=llm_cache.CacheCorruptionError("not an entry"))
    with answers_through(cache), pytest.raises(CacheCorruptionError, match="labkit cache"):
        _backend().generate("p")


def test_a_cut_off_answer_says_so_through_its_finish_reason(monkeypatch):
    """labkit's finish_reason reaches the Answer: "length" is a model that
    ran out of tokens, a cut-off answer whatever the parser makes of it."""
    monkeypatch.setattr(llm, "complete_response", lambda *a, **k: _response('{"ranking": ["A5"', "length"))
    answer = _backend().generate("p")
    assert (answer.raw, answer.finish_reason) == ('{"ranking": ["A5"', "length")


def test_no_finish_reason_from_labkit_is_recorded_as_unknown(monkeypatch):
    """Never invented: labkit's None becomes the plain value "unknown"."""
    monkeypatch.setattr(llm, "complete_response", lambda *a, **k: _response("x", None))
    assert _backend().generate("p").finish_reason == "unknown"


def test_the_configured_token_cap_reaches_labkit_cached_and_uncached(monkeypatch):
    """model.max_tokens is sent: labkit keys its cache on it, and without it
    labkit sends its own default of 512, which cuts off a reasoning model."""
    cache = FakeCache()
    with answers_through(cache):
        _backend(max_tokens=4096).generate("p")
    assert cache.calls == [("llama3.2", "p", 0.3, 4096)]

    calls = []
    monkeypatch.setattr(
        llm, "complete_response",
        lambda alias, prompt, *, temperature=None, max_tokens=None:
            calls.append(max_tokens) or _response("x"),
    )
    _backend(max_tokens=4096).generate("p")
    assert calls == [4096]


def test_a_set_token_cap_is_run_identity_an_unset_one_leaves_stored_hashes():
    """labkit runs were stored before the backend sent a cap; they carry
    max_tokens None, and at that value it enters neither the repro hash nor
    stagekit's cache key, so their stored hashes recompute."""
    from stagekit.analysis.repro_hash import _model_canon

    unset = {"backend": "labkit", "model_name": "m", "temperature": 1.0, "max_tokens": None}
    assert "max_tokens" not in _model_canon(unset)
    assert _model_canon({**unset, "max_tokens": 4096})["max_tokens"] == 4096

    def params(max_tokens):
        model = HarnessModel(model_cfg(backend="labkit", max_tokens=max_tokens), meta_cfg(), backend=_backend())
        return model._backend_params("labkit")

    assert params(None) == {}
    assert params(4096) == {"max_tokens": 4096}


def test_stagekit_s_cache_of_parsed_answers_is_refused_on_the_labkit_backend(tmp_path):
    """Two caches, one word: labkit's cache holds the raw answers; stagekit's
    (meta.enable_cache) would be a second store that a corrected parser
    never reaches. Refused when the model is built, so a stage's own model
    is covered too."""
    from stagekit.models.llm_model import GenericLLMModel

    with pytest.raises(ValueError, match=r"stagekit's cache of parsed answers .*meta\.enable_cache=false"):
        GenericLLMModel(model_cfg(backend="labkit"), None, meta_cfg(enable_cache=True, cache_dir=str(tmp_path)))
    assert GenericLLMModel(model_cfg(backend="labkit"), None, meta_cfg(enable_cache=False)).cache is None


def test_the_run_log_says_where_answers_come_from():
    from stagekit.config.classes import AppConfig, MetaConfig
    from stagekit.main_pipeline import answer_sources

    cfg = AppConfig(meta=MetaConfig(enable_cache=False), model=model_cfg(backend="labkit"))
    assert answer_sources(cfg) == "stagekit's cache of parsed answers: off; labkit cache of raw answers: none bound"
    with answers_through(FakeCache()):
        assert answer_sources(cfg).endswith("labkit cache of raw answers: bound")
