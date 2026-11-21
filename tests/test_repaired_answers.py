"""A model answer that stagekit changed before parsing stays recognisable.

What the model returned (the raw answer), whether stagekit's repair changed
it, and the backend's finish reason travel with every parsed answer, into
``LLMCallResult`` and the parse diagnostics. Whether a repaired answer may
enter a result number is the experiment's registered evaluation rule, not
stagekit's: nothing here counts or excludes one.

Answers are synthetic; no model is called.
"""

from stagekit.models.backends.backends_base import Answer
from tests.llm_harness import FakeBackend, HarnessModel, meta_cfg, model_cfg


def _call(model):
    return model._execute_llm_call(
        prompt="p", parser_fields={}, max_retries=0, prompt_version="v1", item_id="i1",
    )


def _diagnostics(model):
    return [d for entries in model.llm_stats.parse_diagnostics.values() for d in entries]


# ------------------------------------------------------------------
# The backend's finish reason
# ------------------------------------------------------------------
class TestFinishReason:
    def test_it_reaches_the_call_result_and_the_diagnostic(self):
        model = HarnessModel(
            model_cfg(), meta_cfg(store_parse_diagnostics=True),
            backend=FakeBackend(Answer(raw="cut", finish_reason="length")),
        )
        result = _call(model)
        assert result.finish_reason == "length"
        assert _diagnostics(model)[0].finish_reason == "length"

    def test_a_failed_call_keeps_it_too(self):
        """A cut-off answer that does not parse is the case a reader most
        needs the reason for."""
        model = HarnessModel(
            model_cfg(), meta_cfg(store_parse_diagnostics=True),
            backend=FakeBackend(Answer(raw="cut", finish_reason="length")),
        )
        model.parser.script = ["none"]
        result = _call(model)
        assert not result.success
        assert result.finish_reason == "length"

    def test_none_when_the_backend_reports_none(self):
        result = _call(HarnessModel(backend=FakeBackend(Answer(raw="fine"))))
        assert result.success and result.finish_reason is None
