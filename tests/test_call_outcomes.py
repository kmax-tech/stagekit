"""What became of a call: an unreadable answer stays apart from a call lost to backend errors.

The two rules (`stagekit.models.outcomes`) on hand-made cases, and the retry loop that feeds
them: a backend error uses up no answer of the model, has its own limit, and every attempt's
outcome stands in the result.
"""

import pytest

import stagekit.models.base as base_module
from stagekit.models.backends.backends_base import Answer, BackendContractError
from stagekit.models.outcomes import answer_outcome, call_outcome
from tests.llm_harness import FakeBackend, FakeParser, HarnessModel, meta_cfg


@pytest.fixture(autouse=True)
def sleeps(monkeypatch) -> list[float]:
    """Record backoff delays instead of serving them."""
    recorded: list[float] = []
    monkeypatch.setattr(base_module.time, "sleep", recorded.append)
    return recorded


def _call(model: HarnessModel, max_retries: int):
    return model._execute_llm_call(prompt="p", parser_fields={}, max_retries=max_retries,
                                   prompt_version="v1", item_id="i1")


class TestAnswerOutcome:
    def test_a_read_answer_is_answered_whatever_else_holds(self):
        assert answer_outcome(answer="", finish_reason="length", readable=True) == "answered"

    def test_cut_at_the_token_cap_is_truncated_with_or_without_text(self):
        assert answer_outcome(answer="half an", finish_reason="length", readable=False) == "truncated"
        assert answer_outcome(answer="", finish_reason="length", readable=False) == "truncated"

    def test_no_text_and_not_cut_is_empty(self):
        assert answer_outcome(answer="  \n", finish_reason="stop", readable=False) == "empty"

    def test_text_the_parser_refused_is_unreadable(self):
        assert answer_outcome(answer="Both.", finish_reason="stop", readable=False) == "unreadable"


class TestCallOutcome:
    def test_the_first_readable_answer_is_the_result(self):
        assert call_outcome(["unreadable", "infrastructure", "answered"], 3) == "answered"

    def test_fewer_answers_than_allowed_is_lost(self):
        """Backend errors are why answers are missing, also when one answer came."""
        assert call_outcome(["unreadable", "infrastructure", "infrastructure"], 3) == "lost"
        assert call_outcome([], 3) == "lost"

    def test_all_allowed_answers_and_none_read_takes_the_last_answer(self):
        assert call_outcome(["unreadable", "infrastructure", "empty", "truncated"], 3) == "truncated"

    def test_a_backend_error_after_the_last_answer_changes_nothing(self):
        assert call_outcome(["unreadable", "unreadable", "infrastructure"], 2) == "unreadable"

    def test_more_answers_than_allowed_raise(self):
        with pytest.raises(ValueError, match="3 answers for 2 allowed"):
            call_outcome(["unreadable", "empty", "unreadable"], 2)

    def test_an_answer_after_the_readable_one_raises(self):
        with pytest.raises(ValueError, match="after the readable one"):
            call_outcome(["answered", "unreadable"], 3)

    def test_no_allowed_answer_raises(self):
        with pytest.raises(ValueError, match="at least 1"):
            call_outcome([], 0)


class TestTheLoopKeepsTheTwoBudgetsApart:
    def test_a_backend_error_uses_up_no_answer(self):
        """Three answers are allowed. Two time limits come in between; the third answer is
        still drawn, and it is the result. Under one shared budget the call ended after the
        first unreadable answer and the two errors."""
        backend = FakeBackend(script=[
            Answer(raw="Both."), ValueError("timeout"), ValueError("timeout"), Answer(raw="Neither."), Answer(raw="A"),
        ])
        model = HarnessModel(backend=backend, parser=FakeParser(script=["none", "none"]))

        result = _call(model, max_retries=2)

        assert (result.success, result.raw_response) == (True, "A")
        assert result.attempt_outcomes == ("unreadable", "infrastructure", "infrastructure", "unreadable", "answered")
        assert (result.answers_drawn, result.infrastructure_errors, result.attempts) == (3, 2, 5)
        assert result.outcome == "answered"
        assert backend.redraws == [0, 1, 1, 1, 2]

    def test_all_answers_unreadable_is_unreadable_not_lost(self):
        backend = FakeBackend(script=[Answer(raw="Both."), ValueError("timeout"), Answer(raw="Neither.")])
        model = HarnessModel(backend=backend, parser=FakeParser(script=["none", "none"]))

        result = _call(model, max_retries=1)

        assert result.success is False
        assert result.attempt_outcomes == ("unreadable", "infrastructure", "unreadable")
        assert (result.outcome, result.answers_drawn, result.answers_allowed) == ("unreadable", 2, 2)

    def test_backend_errors_beyond_their_limit_leave_the_call_lost(self):
        """One unreadable answer, then the backend fails for good: the model still owes two
        answers, so the call is lost, although its last error is not the only thing it met."""
        backend = FakeBackend(script=[Answer(raw="Both.")], error=ValueError("Connection refused"))
        model = HarnessModel(meta_cfg_=meta_cfg(max_infrastructure_retries=1), backend=backend,
                             parser=FakeParser(script=["none"]))

        result = _call(model, max_retries=2)

        assert result.success is False
        assert result.attempt_outcomes == ("unreadable", "infrastructure", "infrastructure")
        assert (result.outcome, result.answers_drawn, result.infrastructure_errors) == ("lost", 1, 2)
        assert result.error_type == "connection"

    def test_without_the_setting_backend_errors_are_limited_like_answers(self):
        """meta.max_infrastructure_retries unset: as many retries as meta.max_retries."""
        backend = FakeBackend(error=ValueError("timeout"))
        result = _call(HarnessModel(backend=backend), max_retries=3)
        assert (backend.calls, result.infrastructure_errors, result.outcome) == (4, 4, "lost")

    def test_zero_tolerates_no_backend_error(self):
        backend = FakeBackend(error=ValueError("timeout"))
        model = HarnessModel(meta_cfg_=meta_cfg(max_infrastructure_retries=0), backend=backend)
        result = _call(model, max_retries=3)
        assert (backend.calls, result.outcome) == (1, "lost")

    def test_a_truncated_and_an_empty_answer_are_told_apart(self):
        backend = FakeBackend(script=[Answer(raw="", finish_reason="stop"), Answer(raw="", finish_reason="length")])
        model = HarnessModel(backend=backend, parser=FakeParser(script=["none", "none"]))

        result = _call(model, max_retries=1)

        assert result.attempt_outcomes == ("empty", "truncated")
        assert result.outcome == "truncated"

    def test_an_error_no_retry_can_fix_leaves_the_call_lost_at_once(self):
        backend = FakeBackend(error=BackendContractError("misconfigured"))
        result = _call(HarnessModel(backend=backend), max_retries=5)
        assert (backend.calls, result.attempt_outcomes, result.outcome) == (1, ("infrastructure",), "lost")
        assert result.stopped_on_fatal_error is True

    def test_a_call_lost_to_transient_errors_did_not_stop_on_a_fatal_one(self):
        result = _call(HarnessModel(backend=FakeBackend(error=ValueError("timeout"))), max_retries=1)
        assert (result.outcome, result.stopped_on_fatal_error) == ("lost", False)

    def test_the_wait_grows_with_the_backend_errors_not_with_the_answers(self, sleeps: list[float]):
        """Two unreadable answers come first and wait for nothing; the first backend error
        then waits the first, short delay."""
        backend = FakeBackend(script=[Answer(raw="x"), Answer(raw="y"), ValueError("timeout"), Answer(raw="A")])
        model = HarnessModel(backend=backend, parser=FakeParser(script=["none", "none"]))

        result = _call(model, max_retries=3)

        assert result.success is True
        assert len(sleeps) == 1 and 0.5 <= sleeps[0] < 1.0

    def test_a_cache_hit_is_answered_without_an_attempt(self, tmp_path):
        model = HarnessModel(meta_cfg_=meta_cfg(enable_cache=True, cache_dir=str(tmp_path)), cache_dir=tmp_path)
        call = dict(prompt="p", parser_fields={}, max_retries=1, prompt_version="v1", item_id="i1", dataset_id="ds")
        first = model._execute_llm_call(**call)
        second = model._execute_llm_call(**call)
        assert (first.source, first.attempt_outcomes, first.outcome) == ("llm", ("answered",), "answered")
        assert (second.source, second.attempt_outcomes, second.outcome) == ("cache", (), "answered")


class _StoringBackend:
    """A backend that keeps each answer under its redraw number, as the labkit backend does
    through labkit's cache: asked again for a number it has, it hands the stored answer back."""

    name = "storing"
    max_safe_workers = 1

    def __init__(self, fresh: list) -> None:
        self.fresh = list(fresh)  # what the model or the transport gives next, in order
        self.stored: dict[int, Answer] = {}
        self.drawn_fresh: list[int] = []

    def generate(self, prompt: str, *, redraw: int = 0, sample_slot: str | None = None) -> Answer:
        if redraw in self.stored:
            return self.stored[redraw]
        step = self.fresh.pop(0)
        if isinstance(step, Exception):
            raise step
        self.stored[redraw] = step
        self.drawn_fresh.append(redraw)
        return step


class _LetterParser(FakeParser):
    """Reads the answers "A" and "B" and nothing else."""

    def parse_with_logging(self, raw, fields=None, entry_meta=None, template_str=None, already_repaired=False):
        return {"letter": raw} if raw in ("A", "B") else None


def test_a_backend_error_uses_up_no_answer_and_the_next_run_makes_up_for_it():
    """First run: the first answer is unreadable, then the backend fails for good. The call
    ends lost with one of three answers. Second run, no error: it reads the stored first
    answer, draws the second and the third, and takes the letter from the third."""
    backend = _StoringBackend(fresh=[Answer(raw="Both."), ValueError("timeout"), ValueError("timeout")])
    model = HarnessModel(meta_cfg_=meta_cfg(max_infrastructure_retries=1), backend=backend, parser=_LetterParser())

    first = _call(model, max_retries=2)

    assert (first.outcome, first.answers_drawn, first.answers_allowed) == ("lost", 1, 3)
    assert first.attempt_outcomes == ("unreadable", "infrastructure", "infrastructure")

    backend.fresh = [Answer(raw="Neither."), Answer(raw="B")]
    second = _call(model, max_retries=2)

    assert (second.outcome, second.value) == ("answered", {"letter": "B"})
    assert second.attempt_outcomes == ("unreadable", "unreadable", "answered")
    assert backend.drawn_fresh == [0, 1, 2]  # three answers of the model in all, none drawn twice
