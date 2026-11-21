"""A model answer that stagekit changed before parsing stays recognisable.

What the model returned (the raw answer), whether stagekit's repair changed
it, and the backend's finish reason travel with every parsed answer, into
``LLMCallResult`` and the parse diagnostics. Whether a repaired answer may
enter a result number is the experiment's registered evaluation rule, not
stagekit's: nothing here counts or excludes one.

Answers are synthetic; no model is called.
"""

import json

import pytest

from stagekit.config.classes import MetaConfig
from stagekit.models.backends.backends_base import Answer
from stagekit.parsers.base import BaseResponseParser
from stagekit.parsers.repair import AnswerRefusedError
from stagekit.utils.parse_diagnostics import ParseDiagnostics, select_parse_diagnostics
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

    def test_unknown_when_the_backend_reports_none(self):
        model = HarnessModel(
            model_cfg(), meta_cfg(store_parse_diagnostics=True),
            backend=FakeBackend(Answer(raw="fine")),
        )
        result = _call(model)
        assert result.success and result.finish_reason == "unknown"
        assert _diagnostics(model)[0].finish_reason == "unknown"

    def test_unknown_on_a_cache_hit(self, tmp_path):
        """A hit reads the parsed value only; its finish reason is not known."""
        model = HarnessModel(
            model_cfg(), meta_cfg(enable_cache=True),
            backend=FakeBackend(Answer(raw="fine", finish_reason="stop")), cache_dir=tmp_path,
        )
        call = dict(prompt="p", parser_fields={}, max_retries=0, prompt_version="v1",
                    item_id="i1", dataset_id="ds")
        assert model._execute_llm_call(**call).finish_reason == "stop"
        hit = model._execute_llm_call(**call)
        assert hit.source == "cache" and hit.finish_reason == "unknown"


# ------------------------------------------------------------------
# Parsers for the repair cases
# ------------------------------------------------------------------
class RankingParser(BaseResponseParser):
    """``{"ranking": [ids]}`` read with json.loads, as the demo's parser."""

    cache_id = "ranking_test"

    def parse(self, response_str, fields=None):
        obj = json.loads(response_str)
        return {"ranking": obj["ranking"]}


class PlainTextParser(BaseResponseParser):
    """A parser of plain text: it turns the repair off by overriding it."""

    cache_id = "plain_test"

    @classmethod
    def repair_json(cls, response_str):
        return response_str

    def parse(self, response_str, fields=None):
        return {"text": response_str}


class CoercingParser(RankingParser):
    """Stands in for a parser whose OUTPUT_SCHEMA makes json_repair coerce a
    type and fill a default (json_repair needs jsonschema for that, which
    stagekit does not install)."""

    @classmethod
    def repair_json(cls, response_str):
        return json.dumps({"n": int(json.loads(response_str)["n"]), "x": "default"})


TRUNCATED = '{"ranking": ["A5", "A1", "A5"'
TRAILING = '{"ranking": ["A1", "A2"]} and also A4'
VALID = '{"ranking": ["A1", "A2"]}'


# ------------------------------------------------------------------
# What the repair did to one answer
# ------------------------------------------------------------------
class TestRepairOfOneAnswer:
    def test_a_truncated_answer_is_marked_repaired(self):
        repair = RankingParser().repair_answer(TRUNCATED, enabled=True)
        assert repair.repaired
        assert repair.kinds == ("ends_open",)
        assert repair.text == '{"ranking": ["A5", "A1", "A5"]}'

    def test_text_after_the_json_is_marked_and_dropped_from_the_text(self):
        repair = RankingParser().repair_answer(TRAILING, enabled=True)
        assert repair.repaired
        assert repair.kinds == ("text_after_json",)
        assert repair.text == VALID

    def test_a_valid_answer_is_not_marked(self):
        """Twin: valid JSON goes through as it is."""
        repair = RankingParser().repair_answer(VALID, enabled=True)
        assert not repair.repaired
        assert repair.kinds == ()
        assert repair.text == VALID

    def test_reformatting_valid_json_is_no_repair(self):
        """json_repair rewrites '{"a":1}' as '{"a": 1}'; the value is the
        model's, so it is not marked."""
        repair = RankingParser().repair_answer('{"ranking":["A1"]}', enabled=True)
        assert not repair.repaired

    def test_a_schema_that_changes_values_counts_as_repaired(self):
        repair = CoercingParser().repair_answer('{"n": "3"}', enabled=True)
        assert repair.repaired
        assert repair.kinds == ("schema_changed_values",)

    def test_an_answer_without_json_is_marked(self):
        """The triage's case: a numbered plain list becomes ''."""
        repair = RankingParser().repair_answer("1. A1\n2. A2", enabled=True)
        assert repair.repaired
        assert repair.kinds == ("no_json_found",)
        assert repair.text == ""

    def test_a_code_fence_is_marked(self):
        repair = RankingParser().repair_answer('```json\n{"ranking": ["A1"]}\n```', enabled=True)
        assert repair.repaired
        assert repair.kinds == ("code_fence",)

    def test_a_plain_text_parser_leaves_its_answer_unmarked(self):
        repair = PlainTextParser().repair_answer("1. A1\n2. A2", enabled=True)
        assert not repair.repaired
        assert repair.text == "1. A1\n2. A2"


# ------------------------------------------------------------------
# Through the model: result, diagnostic, stats
# ------------------------------------------------------------------
class TestRepairThroughTheModel:
    def test_a_truncated_answer_is_marked_and_its_raw_kept(self):
        """Diagnostics are off: a repaired answer is recorded anyway."""
        model = HarnessModel(
            model_cfg(), meta_cfg(store_parse_diagnostics=False),
            backend=FakeBackend(Answer(raw=TRUNCATED, finish_reason="length")),
            parser=RankingParser(),
        )
        result = _call(model)
        assert result.success
        assert result.value == {"ranking": ["A5", "A1", "A5"]}
        assert result.raw_response == TRUNCATED
        assert result.repair is not None and result.repair.repaired
        assert result.repair.kinds == ("ends_open",)
        (diag,) = _diagnostics(model)
        assert diag.raw_response == TRUNCATED
        assert diag.parsed_text == '{"ranking": ["A5", "A1", "A5"]}'
        assert (diag.repaired, diag.repair_kinds) == (True, ["ends_open"])
        assert diag.finish_reason == "length"
        assert model.llm_stats.summary()["parse_repaired"] == 1

    def test_trailing_text_stays_readable_in_the_raw_answer(self):
        model = HarnessModel(
            model_cfg(), meta_cfg(),
            backend=FakeBackend(Answer(raw=TRAILING)), parser=RankingParser(),
        )
        result = _call(model)
        assert result.repair is not None and result.repair.kinds == ("text_after_json",)
        (diag,) = _diagnostics(model)
        assert diag.raw_response.endswith("and also A4")
        assert diag.parsed_text == VALID

    def test_a_valid_answer_is_unmarked_and_unchanged(self):
        """Twin: the value is today's, nothing is recorded with diagnostics off."""
        model = HarnessModel(
            model_cfg(), meta_cfg(store_parse_diagnostics=False),
            backend=FakeBackend(Answer(raw=VALID)), parser=RankingParser(),
        )
        result = _call(model)
        assert result.value == {"ranking": ["A1", "A2"]}
        assert result.repair is not None and not result.repair.repaired
        assert _diagnostics(model) == []
        assert model.llm_stats.summary()["parse_repaired"] == 0


# ------------------------------------------------------------------
# What reaches diagnostics/parse/<stage>.jsonl
# ------------------------------------------------------------------
def _diag(item_id, *, repaired, parsed=True):
    return ParseDiagnostics(
        parser_id="p", backend="b", item_id=item_id, attempt=0, prompt_version="v1",
        raw_response="raw", parsed_output={"x": 1} if parsed else None,
        repaired=repaired,
    )


class TestWhichDiagnosticsAreWritten:
    def test_a_repaired_answer_is_written_whatever_the_switches_say(self):
        diags = [_diag("ok", repaired=False), _diag("rep", repaired=True),
                 _diag("fail", repaired=False, parsed=False)]
        for meta in (
            MetaConfig(store_parse_diagnostics=False),
            MetaConfig(store_only_failed_parses=True, max_parse_diagnostics_per_stage=0),
        ):
            assert "rep" in [d.item_id for d in select_parse_diagnostics(diags, meta)]

    def test_the_others_follow_the_switches_as_before(self):
        """Twin: without a repaired answer the selection is today's."""
        diags = [_diag("ok", repaired=False), _diag("fail1", repaired=False, parsed=False),
                 _diag("fail2", repaired=False, parsed=False)]
        ids = lambda meta: [d.item_id for d in select_parse_diagnostics(diags, meta)]
        assert ids(MetaConfig(store_parse_diagnostics=False)) == []
        assert ids(MetaConfig()) == ["fail1", "fail2"]
        assert ids(MetaConfig(store_only_failed_parses=False)) == ["ok", "fail1", "fail2"]
        assert ids(MetaConfig(max_parse_diagnostics_per_stage=1)) == ["fail1"]


def test_an_answer_cut_inside_a_string_is_not_taken_for_trailing_text():
    """'"abc' is no leading JSON value, and its repair '' is none either; two
    absent values must not compare as one kept value."""
    repair = RankingParser().repair_answer('"abc', enabled=True)
    assert repair.repaired
    assert repair.kinds == ("no_json_found",)


def test_the_raw_answer_is_kept_byte_for_byte_and_the_repaired_text_apart():
    """Surrounding whitespace is the one normalisation before the repair
    compares; the stored raw answer keeps it."""
    raw = "\n  " + TRUNCATED + "  \n"
    model = HarnessModel(
        model_cfg(), meta_cfg(), backend=FakeBackend(Answer(raw=raw)), parser=RankingParser(),
    )
    result = _call(model)
    (diag,) = _diagnostics(model)
    assert result.raw_response == raw and diag.raw_response == raw
    assert diag.parsed_text == '{"ranking": ["A5", "A1", "A5"]}'
    assert result.repair is not None and result.repair.text == diag.parsed_text


# ------------------------------------------------------------------
# Repair switched off (meta.repair_answers: false)
# ------------------------------------------------------------------
class TestRepairOff:
    def test_a_truncated_answer_is_refused_with_a_message_that_says_why(self):
        with pytest.raises(AnswerRefusedError) as exc:
            RankingParser().repair_answer(TRUNCATED, enabled=False)
        message = str(exc.value)
        assert "the repair would change this answer" in message
        assert "ends_open" in message
        assert "meta.repair_answers" in message
        assert TRUNCATED in message

    def test_through_the_model_it_is_a_failed_call_naming_the_answer(self):
        model = HarnessModel(
            model_cfg(), meta_cfg(store_parse_diagnostics=True, repair_answers=False),
            backend=FakeBackend(Answer(raw=TRUNCATED, finish_reason="length")),
            parser=RankingParser(),
        )
        result = _call(model)
        assert not result.success
        assert result.error_type == "parse_failure"
        assert result.error is not None
        assert "item i1" in result.error and "ranking_test" in result.error
        assert "repair is off" in result.error
        assert result.raw_response == TRUNCATED
        (diag,) = _diagnostics(model)
        assert diag.parsed_output is None and diag.repair_enabled is False
        assert (diag.repaired, diag.repair_kinds, diag.parsed_text) == (False, ["ends_open"], None)
        assert model.llm_stats.summary()["parse_failure"] == 1

    def test_a_valid_answer_works_unchanged(self):
        """Twin: valid JSON parses as with the repair on."""
        model = HarnessModel(
            model_cfg(), meta_cfg(repair_answers=False),
            backend=FakeBackend(Answer(raw=VALID)), parser=RankingParser(),
        )
        result = _call(model)
        assert result.value == {"ranking": ["A1", "A2"]}
        assert result.repair is not None
        assert (result.repair.repaired, result.repair.enabled) == (False, False)

    def test_a_plain_text_parser_works_unchanged(self):
        model = HarnessModel(
            model_cfg(), meta_cfg(repair_answers=False),
            backend=FakeBackend(Answer(raw="1. A1\n2. A2")), parser=PlainTextParser(),
        )
        assert _call(model).value == {"text": "1. A1\n2. A2"}

    def test_the_default_repairs_as_before(self):
        assert MetaConfig().repair_answers is True
