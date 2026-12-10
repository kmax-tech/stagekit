"""The four CASA stages without a model: declarations, chaining, skips as
data, aggregation and diagnostics on constructed units, export wiring.

The fake model answers by template name and records every step; the
negator is faked so no spaCy model loads.
"""

import logging
from pathlib import Path

import pytest

import stagekit_casa.parsers
import stagekit_casa.prompts  # noqa: F401 — registers the prompts the stages name
from stagekit.config.classes import AppConfig, PipelineStageConfig
from stagekit.models.base import LLMCallResult
from stagekit.stages.base import StageContext
from stagekit_casa import intervene as intervene_module
from stagekit_casa import nli_pairs
from stagekit_casa.claims import (
    CasaClaimExtractStage,
    CasaGivenClaimsStage,
    choices_listing,
    given_context,
    given_parts,
    segment,
)
from stagekit_casa.estimate import CasaEstimateStage
from stagekit_casa.intervene import (
    CasaInterveneStage,
    join_given,
    negate_sentence,
    new_nonwords,
)
from stagekit_casa.score import (
    CasaScoreStage,
    combine_premises,
    diagnostics,
    macro_f1,
    score_premise,
    vote_prediction,
)

# ── fakes ─────────────────────────────────────────────────────────────

class _FakeCasaModel:
    """Answers by template name; picks the LAST claim as conclusion."""

    def __init__(self, *, unparseable=(), empty_sampling=(), n_contexts=3, fail=(), unreadable=None,
                 first_of_several=()):
        self.first_of_several = set(first_of_several)
        self.calls = []
        self.parsers = []
        self.unreadable = dict(unreadable or {})  # revision item_id -> reason, as the chat parser reports it
        self.unparseable = set(unparseable)
        self.empty_sampling = set(empty_sampling)
        self.fail = set(fail)
        self.n_contexts = n_contexts

    def run_llm_tasks_with(self, *, template, parser, tasks, desc):
        self.calls.append((template.name, [dict(t) for t in tasks]))
        self.parsers.append(type(parser).__name__)
        out = []
        for task in tasks:
            if task["item_id"] in self.fail:
                out.append(LLMCallResult(value=None, success=False, error="boom", error_type="timeout", attempts=3,
                                         answers_drawn=1, answers_allowed=3, infrastructure_errors=2,
                                         attempt_outcomes=("unreadable", "infrastructure", "infrastructure")))
                continue
            if template.name == "casa_claim_extract":
                idx = None if task["item_id"] in self.unparseable else task["n_claims"] - 1
                value = {"index": idx}
            elif template.name.startswith("casa_sample"):
                if task["item_id"] in self.empty_sampling:
                    out.append(LLMCallResult(value={"contexts": [], "response": ""}, success=True,
                                             finish_reason="length"))
                    continue
                else:
                    value = {"contexts": [
                        f"world {i} where {task['neg_premise']}" for i in range(self.n_contexts)
                    ], "response": "raw sampling"}
            elif template.name == "casa_revise" and task["item_id"] in self.unreadable:
                out.append(LLMCallResult(
                    value={"revised": "", "unreadable": self.unreadable[task["item_id"]],
                           "response": "I can't revise the text."},
                    success=True, finish_reason="length"))
                continue
            elif template.name == "casa_revise":
                value = {"revised": f"{task['context']} but {task['premise']}",
                         "response": f"Text: {task['context']} but {task['premise']}"}
                if task["item_id"] in self.first_of_several:
                    value["first_of_several"] = True
            else:
                raise AssertionError(template.name)
            out.append(LLMCallResult(value=value, success=True))
        return out


class _FakeVocab:
    """Knows every word but the two the real negator once made up."""

    class _Lexeme:
        def __init__(self, is_oov):
            self.is_oov = is_oov

    def __getitem__(self, word):
        return self._Lexeme(word in {"saided", "didwant"})


class _FakeNegator:
    class spacy_model:
        meta = {"name": "core_web_fake", "version": "0.0"}
        vocab = _FakeVocab()

    logger = logging.getLogger("FakeNegator")

    def negate_sentence(self, s):
        if s.startswith("UNCHANGED"):
            return s
        if s.startswith("RAISE"):
            raise ValueError("unsupported")
        if s.startswith("You said"):
            return "You saided you didwant to miss it."
        if s.startswith("UNSUPPORTED"):
            # the real negator's own words (negate 1.1.6, negate.py:987)
            self.logger.warning("Sentence not supported. Output might be arbitrary.")
            return "NOT " + s
        return "NOT " + s


@pytest.fixture
def fake_negator(monkeypatch):
    monkeypatch.setattr(intervene_module, "_negator", None)
    monkeypatch.setattr(intervene_module, "_load_negator", lambda: _FakeNegator())


def _ctx(name, stage_type, tmp_path, *, artifacts=None, depends_on=None, **override):
    cfg = AppConfig()
    cfg.meta.experiment_name = "casa-test"
    cfg.data.data_name = "casa-test"
    return StageContext(
        cfg=cfg, artifacts=artifacts or {},
        stage_cfg=PipelineStageConfig(
            name=name, stage_type=stage_type, config_override=override,
            depends_on=depends_on or [],
        ),
        stage_dir=Path(tmp_path),
    )


RECORDS = [
    {"id": "r1", "text": "Premise one is stated, and premise two is stated, so the conclusion here.",
     "labels": {"fallacy_status": "fallacy"}},
    {"id": "r2", "text": "Only one claim here.", "labels": {"fallacy_status": "non-fallacy"}},
    {"id": "r3", "text": "Alpha statement here. Beta conclusion here.",
     "labels": {"fallacy_status": "non-fallacy"}},
]


# ── pure helpers ──────────────────────────────────────────────────────

class TestSegment:
    def test_punctuation_first(self):
        assert segment("Premise one is stated, and premise two, so conclusion here.") == [
            "Premise one is stated", "and premise two", "so conclusion here.",
        ]

    def test_conjunctions_as_fallback(self):
        assert segment("Marijuana is natural so it cannot be bad for you") == [
            "Marijuana is natural", "it cannot be bad for you",
        ]

    def test_short_fragments_dropped(self):
        assert segment("Yes. A long enough second claim here.") == [
            "A long enough second claim here.",
        ]

    def test_choices_listing(self):
        assert choices_listing(["a claim", "b claim"]) == "1. a claim\n2. b claim"


class TestNegateSentence:
    def test_period_is_added_before_negating(self):
        assert negate_sentence(_FakeNegator(), "He is here") == ("NOT He is here.", False)

    def test_unchanged_is_flagged_not_dropped(self):
        assert negate_sentence(_FakeNegator(), "UNCHANGED fragment.") == ("UNCHANGED fragment.", True)

    def test_exception_is_none(self):
        assert negate_sentence(_FakeNegator(), "RAISE this") == (None, False)

    def test_version_names_package_and_spacy_model(self, monkeypatch):
        monkeypatch.setattr(intervene_module.importlib.metadata, "version", lambda name: "1.1.6")
        assert intervene_module.negator_version(_FakeNegator()) == "negate-1.1.6/core_web_fake-0.0"


# ── casa_claim_extract ────────────────────────────────────────────────

class TestClaimExtract:
    def test_declarations(self):
        s = CasaClaimExtractStage
        assert s.requires_data and s.requires_model and s.manages_own_prompts
        assert s.provides_artifacts == ["claims", "skipped"]
        assert s.uses_prompts == ["casa_claim_extract"]
        assert s.uses_parsers == ["casa_conclusion_index"]

    def test_segments_and_skips_single_claims(self, tmp_path):
        model = _FakeCasaModel()
        result = CasaClaimExtractStage().run(
            model, RECORDS, _ctx("casa_claim_extract", "casa_claim_extract", tmp_path),
        )
        claims = result.artifacts["casa_claim_extract.claims"]
        assert [c["id"] for c in claims] == ["r1", "r3"]
        assert claims[0]["premises"] == ["Premise one is stated", "and premise two is stated"]
        assert claims[0]["conclusion"] == "so the conclusion here."
        assert claims[0]["conclusion_index"] == 2
        assert result.artifacts["casa_claim_extract.skipped"] == [{"id": "r2", "reason": "no_premise"}]
        assert result.metrics["skipped_by_reason"] == {"no_premise": 1}
        # one task per multi-claim record, cache scope injected
        name, tasks = model.calls[0]
        assert name == "casa_claim_extract" and len(tasks) == 2
        assert tasks[0]["choices"].startswith("1. Premise one is stated\n2. ")
        assert tasks[0]["n_claims"] == 3
        assert all(t["dataset_id"] == "casa-test" for t in tasks)

    def test_unreadable_index_is_a_skip(self, tmp_path):
        model = _FakeCasaModel(unparseable={"r1"})
        result = CasaClaimExtractStage().run(
            model, RECORDS, _ctx("casa_claim_extract", "casa_claim_extract", tmp_path),
        )
        assert [c["id"] for c in result.artifacts["casa_claim_extract.claims"]] == ["r3"]
        assert {"id": "r1", "reason": "extract_unparseable"} in result.artifacts["casa_claim_extract.skipped"]

    def test_a_failed_call_is_a_skip_that_says_why(self, tmp_path):
        model = _FakeCasaModel(fail={"r1"})
        result = CasaClaimExtractStage().run(
            model, RECORDS, _ctx("casa_claim_extract", "casa_claim_extract", tmp_path),
        )
        assert {"id": "r1", "reason": "llm_failed",
                "outcome": "lost", "attempt_outcomes": ["unreadable", "infrastructure", "infrastructure"],
                "answers_drawn": 1, "infrastructure_errors": 2, "error_type": "timeout", "error": "boom"} in \
            result.artifacts["casa_claim_extract.skipped"]

    def test_total_skip_raises(self, tmp_path):
        with pytest.raises(RuntimeError, match="every record was skipped"):
            CasaClaimExtractStage().run(
                _FakeCasaModel(), [RECORDS[1]],
                _ctx("casa_claim_extract", "casa_claim_extract", tmp_path),
            )


# ── casa_intervene ────────────────────────────────────────────────────

CLAIMS = [
    {"id": "r1", "text": "t1", "claims": ["p one", "p two", "c one"],
     "conclusion_index": 2, "conclusion": "c one", "premises": ["p one", "p two"]},
    {"id": "r3", "text": "t3", "claims": ["p three", "c three"],
     "conclusion_index": 1, "conclusion": "c three", "premises": ["p three"]},
]


def _intervene(model, tmp_path, claims=CLAIMS, **override):
    ctx = _ctx("casa_intervene", "casa_intervene", tmp_path,
               artifacts={"casa_claim_extract.claims": claims},
               depends_on=["casa_claim_extract"], **override)
    return CasaInterveneStage().run(model, None, ctx)


class TestIntervene:
    def test_declarations(self):
        s = CasaInterveneStage
        assert s._upstream_field == "claims" and not s.requires_data
        assert s.publishes == {"units": "casa_units.json"}
        assert set(s.uses_prompts) == {"casa_sample_single", "casa_sample_multi", "casa_revise"}
        assert s.uses_parsers == [] and s.parser_config_keys == ["context_parser", "revision_parser"]
        assert s.configured_parsers(None) == ["casa_context_lines", "casa_revision"]

    def test_chains_sampling_into_revision(self, tmp_path, fake_negator):
        model = _FakeCasaModel()
        result = _intervene(model, tmp_path)

        names = [n for n, _ in model.calls]
        assert names == ["casa_sample_single", "casa_sample_multi", "casa_revise"]
        single, multi, revise = (t for _, t in model.calls)
        # r3 has one premise -> single; r1 two premises -> multi with the other as context
        assert [t["item_id"] for t in single] == ["r3|p0"]
        assert [t["item_id"] for t in multi] == ["r1|p0", "r1|p1"]
        assert multi[0]["other_premises"] == "p two" and multi[1]["other_premises"] == "p one"
        assert multi[0]["neg_premise"] == "NOT p one." and multi[0]["neg_conclusion"] == "NOT c one."
        assert all(t["n"] == 3 for t in single + multi)
        # 3 premise stages x 3 contexts = 9 revisions, each fed the sampled context
        assert len(revise) == 9
        assert revise[0]["item_id"] == "r3|p0|u0"
        assert revise[0]["context"].startswith("world 0 where NOT p three.")
        assert revise[0]["premise"] == "p three"

        units = result.artifacts["casa_intervene.units"]
        assert len(units) == 9
        u = units[0]
        assert u["id"] == "r3" and u["premise_index"] == 0 and u["unit_index"] == 0
        assert u["n_requested"] == 3
        assert u["revised"].endswith("but p three")
        assert u["revision_response"].startswith("Text: ")
        assert u["sample_response"] == "raw sampling"
        assert u["negator"] == intervene_module.negator_version(_FakeNegator())
        assert u["neg_premise_unchanged"] is False
        assert result.artifacts["casa_intervene.skipped"] == []
        assert result.metrics["n_premise_stages"] == 3
        assert result.metrics["count"] == 9

    def test_n_contexts_is_the_single_knob(self, tmp_path, fake_negator):
        model = _FakeCasaModel(n_contexts=2)
        result = _intervene(model, tmp_path, n_contexts=2)
        units = result.artifacts["casa_intervene.units"]
        assert len(units) == 6 and all(u["n_requested"] == 2 for u in units)
        assert all(t["n"] == 2 for _, ts in model.calls[:2] for t in ts)

    def test_unchanged_negation_is_kept_and_flagged(self, tmp_path, fake_negator):
        claims = [{**CLAIMS[1], "premises": ["UNCHANGED fragment"]}]
        result = _intervene(_FakeCasaModel(), tmp_path, claims=claims)
        units = result.artifacts["casa_intervene.units"]
        assert len(units) == 3 and all(u["neg_premise_unchanged"] for u in units)
        assert result.metrics["negation_unchanged_stages"] == 1

    def test_unchanged_conclusion_negation_is_kept_and_flagged(self, tmp_path, fake_negator):
        claims = [{**CLAIMS[1], "conclusion": "UNCHANGED conclusion"}, CLAIMS[0]]
        result = _intervene(_FakeCasaModel(), tmp_path, claims=claims)
        units = result.artifacts["casa_intervene.units"]
        assert {u["neg_conclusion_unchanged"] for u in units if u["id"] == "r3"} == {True}
        assert {u["neg_conclusion_unchanged"] for u in units if u["id"] == "r1"} == {False}
        assert result.metrics["negation_unchanged_conclusions"] == 1
        assert result.metrics["negation_unchanged_stages"] == 0

    def test_negation_failure_and_empty_sampling_are_skips(self, tmp_path, fake_negator):
        claims = [
            {**CLAIMS[0], "premises": ["RAISE me", "p two"]},
            CLAIMS[1],
        ]
        model = _FakeCasaModel(empty_sampling={"r3|p0"})
        result = _intervene(model, tmp_path, claims=claims)
        skipped = result.artifacts["casa_intervene.skipped"]
        assert {"id": "r1", "premise_index": 0, "reason": "negation_failed"} in skipped
        assert {"id": "r3", "premise_index": 0, "reason": "no_contexts", "finish_reason": "length",
                "sample_response": ""} in skipped
        units = result.artifacts["casa_intervene.units"]
        assert {(u["id"], u["premise_index"]) for u in units} == {("r1", 1)}

    def test_failed_calls_are_skips_that_say_why(self, tmp_path, fake_negator):
        model = _FakeCasaModel(fail={"r3|p0", "r1|p0|u1"})
        skipped = _intervene(model, tmp_path).artifacts["casa_intervene.skipped"]
        assert {"id": "r3", "premise_index": 0, "reason": "llm_failed",
                "outcome": "lost", "attempt_outcomes": ["unreadable", "infrastructure", "infrastructure"],
                "answers_drawn": 1, "infrastructure_errors": 2, "error_type": "timeout", "error": "boom"} in skipped
        assert {"id": "r1", "premise_index": 0, "unit_index": 1, "reason": "revision_failed",
                "outcome": "lost", "attempt_outcomes": ["unreadable", "infrastructure", "infrastructure"],
                "answers_drawn": 1, "infrastructure_errors": 2, "error_type": "timeout", "error": "boom"} in skipped

    def test_failed_conclusion_negation_skips_the_item(self, tmp_path, fake_negator):
        claims = [{**CLAIMS[1], "conclusion": "RAISE conclusion"}, CLAIMS[0]]
        result = _intervene(_FakeCasaModel(), tmp_path, claims=claims)
        assert {"id": "r3", "premise_index": None, "reason": "negation_failed"} in \
            result.artifacts["casa_intervene.skipped"]
        assert {u["id"] for u in result.artifacts["casa_intervene.units"]} == {"r1"}

    def test_nothing_survives_raises(self, tmp_path, fake_negator):
        with pytest.raises(RuntimeError, match="no unit survived"):
            _intervene(_FakeCasaModel(empty_sampling={"r3|p0"}), tmp_path, claims=[CLAIMS[1]])

    def test_config_rule(self):
        cfg = PipelineStageConfig(name="casa_intervene", stage_type="casa_intervene",
                                  config_override={"n_contexts": 0})
        assert any("n_contexts" in e for e in CasaInterveneStage.check_stage_config(cfg, AppConfig()))

    def test_a_negation_with_a_made_up_word_is_flagged_and_still_used(self, tmp_path, fake_negator):
        claims = [{**CLAIMS[1], "premises": ["You said you didn't want to miss it"]}, CLAIMS[0]]
        result = _intervene(_FakeCasaModel(), tmp_path, claims=claims)
        assert result.artifacts["casa_intervene.flagged_negations"] == [{
            "id": "r3", "premise_index": 0, "sentence": "You said you didn't want to miss it",
            "negation": "You saided you didwant to miss it.", "nonwords": ["saided", "didwant"],
            "negator_warned": False}]
        assert result.metrics["negation_flagged_stages"] == 1
        assert result.metrics["negation_flagged_conclusions"] == 0
        # flagged, not dropped: the published method uses the negation as it comes
        assert len([u for u in result.artifacts["casa_intervene.units"] if u["id"] == "r3"]) == 3

    def test_a_flagged_conclusion_has_no_premise_index(self, tmp_path, fake_negator):
        claims = [{**CLAIMS[1], "conclusion": "You said you didn't want to miss it"}]
        result = _intervene(_FakeCasaModel(), tmp_path, claims=claims)
        assert [(f["id"], f["premise_index"]) for f in result.artifacts["casa_intervene.flagged_negations"]] == \
            [("r3", None)]
        assert result.metrics["negation_flagged_conclusions"] == 1
        assert result.metrics["negation_flagged_stages"] == 0

    def test_a_sentence_the_negator_warns_about_is_recorded_and_still_used(self, tmp_path, fake_negator):
        claims = [{**CLAIMS[1], "premises": ["UNSUPPORTED sentence here"]}, CLAIMS[0]]
        result = _intervene(_FakeCasaModel(), tmp_path, claims=claims)
        assert result.artifacts["casa_intervene.flagged_negations"] == [{
            "id": "r3", "premise_index": 0, "sentence": "UNSUPPORTED sentence here",
            "negation": "NOT UNSUPPORTED sentence here.", "nonwords": [], "negator_warned": True}]
        assert result.metrics["negation_warned_stages"] == 1
        assert result.metrics["negation_warned_conclusions"] == 0
        assert result.metrics["negation_flagged_stages"] == 0  # no made-up word
        assert len([u for u in result.artifacts["casa_intervene.units"] if u["id"] == "r3"]) == 3

    def test_a_warning_on_the_conclusion_is_counted_apart(self, tmp_path, fake_negator):
        claims = [{**CLAIMS[1], "conclusion": "UNSUPPORTED conclusion here"}]
        result = _intervene(_FakeCasaModel(), tmp_path, claims=claims)
        assert result.metrics["negation_warned_conclusions"] == 1
        assert result.metrics["negation_warned_stages"] == 0

    def test_no_flag_without_a_made_up_word(self, tmp_path, fake_negator):
        result = _intervene(_FakeCasaModel(), tmp_path)
        assert result.artifacts["casa_intervene.flagged_negations"] == []


class TestNewNonwords:
    WORDS = frozenset(["you", "said", "did", "didn", "didn't", "want", "to", "miss", "it", "he", "twice", "so", "must", "be", "good", "s", "too", "early", "does", "doesn"])
    KNOWN = staticmethod(lambda word: word in TestNewNonwords.WORDS)

    def test_words_the_negation_adds_that_are_no_words(self):
        assert new_nonwords("You said you didn't want to miss it",
                            "You saided you didwant to miss it.", self.KNOWN) == ["saided", "didwant"]

    def test_a_word_already_in_the_sentence_is_not_the_negators(self):
        assert new_nonwords("He saided it twice", "He didn't saided it twice.", self.KNOWN) == []

    def test_contractions_the_vocabulary_lacks_are_words(self):
        assert new_nonwords("So it must be good", "So it mustn't be good.", self.KNOWN) == []

    def test_a_form_glued_to_its_neighbour_is_flagged(self):
        assert new_nonwords("It\u2019s too early", "Itdoesn't \u2019s too early.", self.KNOWN) == ["itdoesn't"]


class TestInterveneParsers:
    def test_the_published_parsers_are_the_default(self, tmp_path, fake_negator):
        model = _FakeCasaModel()
        _intervene(model, tmp_path)
        assert model.parsers == ["ContextLinesParser", "ContextLinesParser", "RevisionParser"]

    def test_the_config_names_the_parsers_for_chat_answers(self, tmp_path, fake_negator):
        model = _FakeCasaModel()
        _intervene(model, tmp_path, context_parser="casa_context_lines_chat",
                   revision_parser="casa_revision_chat")
        assert model.parsers == ["ChatContextLinesParser", "ChatContextLinesParser", "ChatRevisionParser"]
        assert CasaInterveneStage.configured_parsers(
            {"context_parser": "casa_context_lines_chat", "revision_parser": "casa_revision_chat"},
        ) == ["casa_context_lines_chat", "casa_revision_chat"]

    def test_the_instrument_snapshot_names_the_parsers_the_run_uses_and_no_others(self):
        from stagekit.analysis.repro_hash import instrument_snapshot

        def parsers(**override):
            stage = {"name": "casa_intervene", "config_override": override}
            return sorted(instrument_snapshot({"pipeline": {"stages": [stage]}})["parsers"])

        assert parsers() == ["casa_context_lines", "casa_revision"]
        assert parsers(context_parser="casa_context_lines_chat", revision_parser="casa_revision_chat") == \
            ["casa_context_lines_chat", "casa_revision_chat"]
        assert parsers(revision_parser="casa_revision_chat") == ["casa_context_lines", "casa_revision_chat"]

    def test_a_first_of_several_versions_is_marked_on_its_unit_and_counted(self, tmp_path, fake_negator):
        result = _intervene(_FakeCasaModel(first_of_several={"r3|p0|u1"}), tmp_path)
        marked = [(u["id"], u["unit_index"]) for u in result.artifacts["casa_intervene.units"]
                  if u["first_of_several"]]
        assert marked == [("r3", 1)]
        assert result.metrics["revisions_first_of_several"] == 1

    def test_a_parser_of_another_step_is_refused_at_config_time(self):
        cfg = PipelineStageConfig(name="casa_intervene", stage_type="casa_intervene",
                                  config_override={"revision_parser": "casa_context_lines_chat"})
        assert any("revision_parser" in e for e in CasaInterveneStage.check_stage_config(cfg, AppConfig()))

    def test_an_unreadable_revision_is_a_skip_with_its_reason_not_a_unit(self, tmp_path, fake_negator):
        model = _FakeCasaModel(unreadable={"r3|p0|u1": "refusal", "r1|p0|u0": "unrecognized_frame"})
        result = _intervene(model, tmp_path)
        skipped = result.artifacts["casa_intervene.skipped"]
        # the reason the model stopped tells an empty revision that ran out of budget from any other
        assert {"id": "r3", "premise_index": 0, "unit_index": 1, "reason": "revision_refusal",
                "finish_reason": "length", "revision_response": "I can't revise the text."} in skipped
        assert {"id": "r1", "premise_index": 0, "unit_index": 0, "reason": "revision_unrecognized_frame",
                "finish_reason": "length", "revision_response": "I can't revise the text."} in skipped
        units = result.artifacts["casa_intervene.units"]
        assert len(units) == 7 and all(u["revised"] for u in units)
        assert ("r3", 0, 1) not in {(u["id"], u["premise_index"], u["unit_index"]) for u in units}
        assert result.metrics["skipped_by_reason"] == {
            "revision_refusal": 1, "revision_unrecognized_frame": 1}


# ── casa_estimate ─────────────────────────────────────────────────────

UNITS = [
    {"id": "r1", "premise_index": 0, "unit_index": k, "n_requested": 3, "premise": "p one",
     "neg_premise": "NOT p one.", "neg_premise_unchanged": False, "conclusion": "c one",
     "neg_conclusion": "NOT c one.", "context": f"ctx {k}", "revised": f"ctx {k} but p one",
     "revision_response": "", "sample_response": "", "negator": "x"}
    for k in range(3)
]


class TestEstimate:
    def test_scores_every_unit_with_the_declared_model(self, tmp_path, monkeypatch):
        seen = {}

        def fake_score_pairs(pairs, *, model_name, batch_size):
            seen["pairs"], seen["model"], seen["batch"] = pairs, model_name, batch_size
            return [{"contradiction": 0.1, "neutral": 0.2, "entailment": 0.7} for _ in pairs]

        monkeypatch.setattr("stagekit_casa.nli_pairs.score_pairs", fake_score_pairs)
        ctx = _ctx("casa_estimate", "casa_estimate", tmp_path,
                   artifacts={"casa_intervene.units": UNITS}, depends_on=["casa_intervene"],
                   units_artifact="casa_intervene.units", nli_model="some/nli", batch_size=4)
        result = CasaEstimateStage().run(None, None, ctx)

        assert seen["pairs"] == [(f"ctx {k} but p one", "c one") for k in range(3)]
        assert seen["model"] == "some/nli" and seen["batch"] == 4
        scores = result.artifacts["casa_estimate.unit_scores"]
        assert [(s["id"], s["premise_index"], s["unit_index"]) for s in scores] == \
            [("r1", 0, k) for k in range(3)]
        assert scores[0]["nli"]["entailment"] == 0.7
        assert result.metrics["nli_model"] == "some/nli"
        assert result.metrics["mean_entailment"] == 0.7

    def test_a_model_with_other_label_names_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.setattr("stagekit_casa.nli_pairs.score_pairs",
                            lambda pairs, **kw: [{"label_0": 0.1, "label_1": 0.9} for _ in pairs])
        ctx = _ctx("casa_estimate", "casa_estimate", tmp_path,
                   artifacts={"casa_intervene.units": UNITS}, depends_on=["casa_intervene"],
                   units_artifact="casa_intervene.units", nli_model="some/other-labels")
        with pytest.raises(RuntimeError, match="some/other-labels.*lacks the labels"):
            CasaEstimateStage().run(None, None, ctx)

    def test_default_model_is_casas(self):
        assert nli_pairs.DEFAULT_NLI_MODEL == "facebook/bart-large-mnli"

    def test_artifact_must_come_from_a_dependency(self):
        cfg = PipelineStageConfig(name="casa_estimate", stage_type="casa_estimate",
                                  config_override={"units_artifact": "typo.units"},
                                  depends_on=["casa_intervene"])
        errors = CasaEstimateStage.check_stage_config(cfg, AppConfig())
        assert any("not in depends_on" in e for e in errors)


# ── casa_score ────────────────────────────────────────────────────────

def _nli(c, n, e):
    return {"contradiction": c, "neutral": n, "entailment": e}


class TestScoringFunctions:
    def test_vote_majority_and_tiebreak(self):
        assert vote_prediction([_nli(0.9, 0.05, 0.05), _nli(0.8, 0.1, 0.1), _nli(0.1, 0.1, 0.8)]) == "insufficient"
        assert vote_prediction([_nli(0.1, 0.1, 0.8)] * 2 + [_nli(0.9, 0.05, 0.05)]) == "sufficient"
        # neutral argmax on all three: tie 0:0, prob sums decide
        assert vote_prediction([_nli(0.3, 0.5, 0.2)] * 3) == "insufficient"
        assert vote_prediction([_nli(0.2, 0.5, 0.3)] * 3) == "sufficient"

    def test_score_premise(self):
        got = score_premise([_nli(0.1, 0.1, 0.8), _nli(0.1, 0.5, 0.4)])
        assert got == {"ps_mean": 0.6, "pred_vote": "sufficient", "n_units": 2}

    def test_combine_rules(self):
        per = [{"pred_vote": "sufficient"}, {"pred_vote": "insufficient"}, {"pred_vote": "sufficient"}]
        assert combine_premises(per, "any_insufficient", []) == "insufficient"
        assert combine_premises(per, "majority", []) == "sufficient"
        tie = per[:2]
        assert combine_premises(tie, "majority", [_nli(0.9, 0.05, 0.05)]) == "insufficient"
        with pytest.raises(ValueError):
            combine_premises(per, "median", [])

    def test_macro_f1(self):
        assert macro_f1([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
        assert macro_f1([1, 1, 0, 0], [1, 0, 0, 1]) == 0.5


class TestDiagnostics:
    def test_counts_every_defect_once(self):
        units = [
            # stage (r1,0): full, one empty intervention, one parser rest, one concessive
            {"id": "r1", "premise_index": 0, "unit_index": 0, "n_requested": 3,
             "premise": "the premise words", "context": "a world", "revised": "a world",
             "neg_premise_unchanged": False},
            {"id": "r1", "premise_index": 0, "unit_index": 1, "n_requested": 3,
             "premise": "the premise words", "context": "b world",
             "revised": "Text: b world with the premise words", "neg_premise_unchanged": False},
            {"id": "r1", "premise_index": 0, "unit_index": 2, "n_requested": 3,
             "premise": "the premise words", "context": "c world",
             "revised": "Although c world, the premise words", "neg_premise_unchanged": False},
            # stage (r1,1): short (2 of 3), duplicate contexts, negation unchanged
            {"id": "r1", "premise_index": 1, "unit_index": 0, "n_requested": 3,
             "premise": "other", "context": "same", "revised": "same but other",
             "neg_premise_unchanged": True},
            {"id": "r1", "premise_index": 1, "unit_index": 1, "n_requested": 3,
             "premise": "other", "context": "same", "revised": "same but other",
             "neg_premise_unchanged": True},
        ]
        scores = {
            ("r1", 0, 0): _nli(0.9, 0.05, 0.05), ("r1", 0, 1): _nli(0.1, 0.1, 0.8),
            ("r1", 0, 2): _nli(0.9, 0.05, 0.05), ("r1", 1, 0): _nli(0.1, 0.8, 0.1),
            ("r1", 1, 1): _nli(0.1, 0.8, 0.1),
        }
        d = diagnostics(units, scores)
        assert d["units"] == 5 and d["premise_stages"] == 2 and d["units_expected"] == 6
        assert d["unit_yield"] == round(5 / 6, 4)
        assert d["stages_short"] == 1
        assert d["stages_duplicate_context"] == 1
        assert d["stages_negation_unchanged"] == 1
        assert d["empty_interventions"] == 1
        assert d["premise_missing"] == 1          # the empty intervention lacks the premise
        assert d["parser_prefix_rest"] == 1
        assert d["concessive_introduced"] == 1
        assert d["adversative_introduced"] == 2   # "but" in the two duplicate units
        assert d["contradiction_rate_with_new_concessive"] == 1.0
        assert d["contradiction_rate_without_new_concessive"] == 0.25


class TestScoreStage:
    def _run(self, tmp_path, rule=None, *, drop=(), missing_premise=None, nli_override=None):
        claims = [
            {"id": "r1", "text": "t1", "claims": ["p one", "p two", "c one"], "conclusion_index": 2,
             "conclusion": "c one", "premises": ["p one", "p two"]},
            {"id": "r3", "text": "t3", "claims": ["p three", "c three"], "conclusion_index": 1,
             "conclusion": "c three", "premises": ["p three"]},
        ]
        units = []
        for rid, j in (("r1", 0), ("r1", 1), ("r3", 0)):
            for k in range(3):
                units.append({"id": rid, "premise_index": j, "unit_index": k, "n_requested": 3,
                              "premise": f"p{j}", "neg_premise": "n", "neg_premise_unchanged": False,
                              "conclusion": "c", "neg_conclusion": "nc", "context": f"ctx{k}",
                              "revised": f"ctx{k} p{j}", "revision_response": "", "sample_response": "",
                              "negator": "x"})
        units = [u for u in units if (u["id"], u["premise_index"]) not in drop]
        # r1: premise 0 sufficient, premise 1 insufficient; r3 sufficient
        scores = []
        for u in units:
            insuff = u["id"] == "r1" and u["premise_index"] == 1
            scores.append({"id": u["id"], "premise_index": u["premise_index"],
                           "unit_index": u["unit_index"],
                           "nli": _nli(0.9, 0.05, 0.05) if insuff else _nli(0.05, 0.15, 0.8)})
        override = {"claims_artifact": "casa_claim_extract.claims",
                    "units_artifact": "casa_intervene.units",
                    "scores_artifact": "casa_estimate.unit_scores"}
        if rule:
            override["premise_rule"] = rule
        if missing_premise:
            override["missing_premise"] = missing_premise
        if nli_override:
            scores = [{**s, "nli": nli_override} for s in scores]
        ctx = _ctx("casa_score", "casa_score", tmp_path,
                   artifacts={"casa_claim_extract.claims": claims, "casa_intervene.units": units,
                              "casa_estimate.unit_scores": scores},
                   depends_on=["casa_claim_extract", "casa_intervene", "casa_estimate"], **override)
        return CasaScoreStage().run(None, RECORDS, ctx), ctx

    def test_verdicts_predictions_and_stories(self, tmp_path):
        result, ctx = self._run(tmp_path)
        items = {i["id"]: i for i in result.artifacts["casa_score.casa_scores"]}
        assert items["r1"]["pred_vote"] == "insufficient"      # any_insufficient
        assert items["r1"]["ps_mean"] == round((0.8 + 0.05) / 2, 4)
        assert items["r1"]["ps_min"] == 0.05
        assert items["r1"]["n_premises_scored"] == 2
        assert items["r3"]["pred_vote"] == "sufficient"
        preds = {p["id"]: p["type"]["fallacy_status"] for p in result.artifacts["casa_score.predictions"]}
        assert preds == {"r1": "fallacy", "r3": "non-fallacy"}
        assert (ctx.stage_dir / "stories.md").exists()
        text = (ctx.stage_dir / "stories.md").read_text(encoding="utf-8")
        assert "## r1 · pred: insufficient" in text and "**Revised** (do(X=1))" in text

    def test_an_item_with_a_premise_without_units_gets_no_verdict(self, tmp_path):
        """r1's insufficient premise lost all its units: scored on the rest it
        would read 'sufficient'. By default the item is a skip, and counted."""
        result, _ = self._run(tmp_path, drop={("r1", 1)})
        assert [i["id"] for i in result.artifacts["casa_score.casa_scores"]] == ["r3"]
        assert [p["id"] for p in result.artifacts["casa_score.predictions"]] == ["r3"]
        assert result.artifacts["casa_score.skipped"] == [
            {"id": "r1", "reason": "premise_without_units", "premise_indices": [1]}]
        m = result.metrics
        assert m["items_with_unscored_premise"] == 1
        assert m["skipped_by_reason"] == {"premise_without_units": 1}
        assert m["missing_premise"] == "skip_item"

    def test_scoring_the_remaining_premises_is_a_named_choice(self, tmp_path):
        result, _ = self._run(tmp_path, drop={("r1", 1)}, missing_premise="score_rest")
        items = {i["id"]: i for i in result.artifacts["casa_score.casa_scores"]}
        assert items["r1"]["pred_vote"] == "sufficient"       # the released code's behaviour
        assert items["r1"]["n_premises"] == 2 and items["r1"]["n_premises_scored"] == 1
        assert result.artifacts["casa_score.skipped"] == []
        assert result.metrics["items_with_unscored_premise"] == 1   # counted either way

    def test_an_item_without_any_unit_is_a_skip_in_both_modes(self, tmp_path):
        for mode in ("skip_item", "score_rest"):
            result, _ = self._run(tmp_path, drop={("r3", 0)}, missing_premise=mode)
            assert {"id": "r3", "reason": "no_units"} in [
                {k: s[k] for k in ("id", "reason")} for s in result.artifacts["casa_score.skipped"]]

    def test_complete_items_are_scored_as_before(self, tmp_path):
        result, _ = self._run(tmp_path)
        assert result.artifacts["casa_score.skipped"] == []
        assert result.metrics["items_with_unscored_premise"] == 0

    def test_nli_scores_without_the_two_labels_are_refused(self, tmp_path):
        """A checkpoint with label names LABEL_0.. would otherwise read as 'sufficient' everywhere."""
        with pytest.raises(RuntimeError, match=r"lacks the labels \['contradiction', 'entailment'\]"):
            self._run(tmp_path, nli_override={"label_0": 0.1, "label_1": 0.2, "label_2": 0.7})

    def test_missing_premise_config_rule(self):
        cfg = PipelineStageConfig(
            name="casa_score", stage_type="casa_score",
            depends_on=["casa_claim_extract", "casa_intervene", "casa_estimate"],
            config_override={"claims_artifact": "casa_claim_extract.claims",
                             "units_artifact": "casa_intervene.units",
                             "scores_artifact": "casa_estimate.unit_scores",
                             "missing_premise": "drop"})
        assert any("missing_premise" in e for e in CasaScoreStage.check_stage_config(cfg, AppConfig()))

    def test_majority_rule_flips_the_tie(self, tmp_path):
        result, _ = self._run(tmp_path, rule="majority")
        items = {i["id"]: i for i in result.artifacts["casa_score.casa_scores"]}
        # 1:1 over premises -> vote over all six units: 3 entail vs 3 contra -> prob sums
        assert items["r1"]["pred_vote"] == "insufficient"
        assert result.metrics["premise_rule"] == "majority"

    def test_two_denominators(self, tmp_path):
        result, _ = self._run(tmp_path)
        m = result.metrics
        # r2 (gold non-fallacy) has no claims -> counted as wrong in the all-items numbers
        assert m["n_items_all"] == 3 and m["n_items_scored"] == 2
        assert m["n_items_unlabelled"] == 0
        assert m["accuracy_all_items"] == round(2 / 3, 4)
        assert m["macro_f1_all_items"] == round(macro_f1([1, 0, 0], [1, 1, 0]), 4)
        assert m["unit_yield"] == 1.0 and m["count"] == 2

    def test_items_without_a_readable_label_are_counted_not_just_dropped(self):
        records = [*RECORDS, {"id": "r9", "text": "no label here"},
                   {"id": "r8", "text": "odd label", "labels": {"fallacy_status": "maybe"}}]
        metrics = CasaScoreStage._all_items_metrics(
            records, [{"id": "r1", "type": {"fallacy_status": "fallacy"}}])
        assert metrics["n_items_all"] == 3
        assert metrics["n_items_unlabelled"] == 2

    def test_config_rules(self):
        base = {"claims_artifact": "casa_claim_extract.claims", "units_artifact": "casa_intervene.units",
                "scores_artifact": "casa_estimate.unit_scores"}
        deps = ["casa_claim_extract", "casa_intervene", "casa_estimate"]
        ok = PipelineStageConfig(name="casa_score", stage_type="casa_score", config_override=base,
                                 depends_on=deps)
        assert CasaScoreStage.check_stage_config(ok, AppConfig()) == []
        bad_rule = PipelineStageConfig(name="casa_score", stage_type="casa_score",
                                       config_override={**base, "premise_rule": "mean"}, depends_on=deps)
        assert any("premise_rule" in e for e in CasaScoreStage.check_stage_config(bad_rule, AppConfig()))
        bad_dep = PipelineStageConfig(name="casa_score", stage_type="casa_score", config_override=base,
                                      depends_on=deps[:2])
        assert any("casa_estimate" in e for e in CasaScoreStage.check_stage_config(bad_dep, AppConfig()))


class TestPinWiring:
    def test_the_topic_names_the_two_stages_that_publish(self):
        """What the names resolve to in a project: tests/test_casa_topic.py."""
        import stagekit_casa

        assert stagekit_casa.PUBLISHER_STAGE_TYPES == ["casa_intervene", "casa_score"]
        assert CasaInterveneStage.publishes == {"units": "casa_units.json"}
        assert CasaScoreStage.publishes == {"casa_scores": "casa_scores.json"}


# ── casa_given_claims ─────────────────────────────────────────────────

GIVEN = [
    {"id": "g1", "premises": ["  Most swans seen so far are white. ", "This bird is a swan."],
     "claim": "This bird is white."},
    {"id": "g2", "premises": [], "claim": "A claim without support."},
    {"id": "g3", "premises": ["It rained all night."], "claim": "The street is wet."},
]


def _given(tmp_path, records, **override):
    config = {"premises_field": "premises", "conclusion_field": "claim", **override}
    ctx = _ctx("casa_given_claims", "casa_given_claims", tmp_path, **config)
    return CasaGivenClaimsStage().run(None, records, ctx)


class TestGivenParts:
    def test_parts_are_stripped_and_kept_in_order(self):
        assert given_parts(GIVEN[0], "premises", "claim") == (
            ["Most swans seen so far are white.", "This bird is a swan."], "This bird is white.",
        )

    def test_missing_field_names_the_record(self):
        with pytest.raises(ValueError, match="record 'g1' has no field 'conclusion'"):
            given_parts(GIVEN[0], "premises", "conclusion")

    @pytest.mark.parametrize("premises", ["one premise as text", ["ok", ""], ["ok", 3], None])
    def test_premises_must_be_a_list_of_nonempty_strings(self, premises):
        with pytest.raises(ValueError, match="'premises' must be a list of non-empty strings"):
            given_parts({"id": "x", "premises": premises, "claim": "c"}, "premises", "claim")

    @pytest.mark.parametrize("claim", ["", "   ", None, ["c"]])
    def test_conclusion_must_be_a_nonempty_string(self, claim):
        with pytest.raises(ValueError, match="'claim' must be a non-empty string"):
            given_parts({"id": "x", "premises": ["p"], "claim": claim}, "premises", "claim")


class TestGivenClaims:
    def test_declarations(self):
        s = CasaGivenClaimsStage
        assert s.requires_data and not s.requires_model
        assert s.provides_artifacts == CasaClaimExtractStage.provides_artifacts
        assert s.artifact_schemas == CasaClaimExtractStage.artifact_schemas
        assert s.required_config == ["premises_field", "conclusion_field"]

    def test_writes_the_claims_artifact_of_the_extraction(self, tmp_path):
        result = _given(tmp_path, GIVEN)
        claims = result.artifacts["casa_given_claims.claims"]
        assert claims == [
            {"id": "g1",
             "text": "Most swans seen so far are white. This bird is a swan. This bird is white.",
             "claims": ["Most swans seen so far are white.", "This bird is a swan.",
                        "This bird is white."],
             "conclusion_index": 2, "conclusion": "This bird is white.",
             "premises": ["Most swans seen so far are white.", "This bird is a swan."]},
            {"id": "g3", "text": "It rained all night. The street is wet.",
             "claims": ["It rained all night.", "The street is wet."],
             "conclusion_index": 1, "conclusion": "The street is wet.",
             "premises": ["It rained all night."]},
        ]
        assert result.artifacts["casa_given_claims.skipped"] == [{"id": "g2", "reason": "no_premise"}]
        assert result.metrics["count"] == 2 and result.metrics["n_input"] == 3
        assert result.metrics["n_premises"] == 3
        assert result.metrics["skipped_by_reason"] == {"no_premise": 1}

    def test_the_artifact_passes_the_schema_the_next_stage_expects(self, tmp_path):
        from stagekit.stages.artifact_schemas import validate_artifact
        from stagekit_casa.schemas import CASA_CLAIMS

        claims = _given(tmp_path, GIVEN).artifacts["casa_given_claims.claims"]
        assert validate_artifact(claims, CASA_CLAIMS, stage_name="casa_given_claims",
                                 artifact_key="casa_given_claims.claims") == []
        broken = [{k: v for k, v in claims[0].items() if k != "premises"}]
        assert validate_artifact(broken, CASA_CLAIMS, stage_name="casa_given_claims",
                                 artifact_key="casa_given_claims.claims") != []

    def test_intervene_reads_it_like_the_extraction(self, tmp_path, fake_negator):
        claims = _given(tmp_path, GIVEN).artifacts["casa_given_claims.claims"]
        ctx = _ctx("casa_intervene", "casa_intervene", tmp_path,
                   artifacts={"casa_given_claims.claims": claims},
                   depends_on=["casa_given_claims"])
        model = _FakeCasaModel()
        units = CasaInterveneStage().run(model, None, ctx).artifacts["casa_intervene.units"]
        # g1: two premises (multi prompt, the other premise as context), g3: one
        assert {(u["id"], u["premise_index"]) for u in units} == {("g1", 0), ("g1", 1), ("g3", 0)}
        multi = dict(model.calls)["casa_sample_multi"]
        assert multi[0]["other_premises"] == "This bird is a swan."
        assert multi[0]["neg_conclusion"] == "NOT This bird is white."

    def test_other_field_names(self, tmp_path):
        records = [{"id": "h1", "evidence": ["It rained."], "hypothesis": "It is wet."}]
        result = _given(tmp_path, records, premises_field="evidence", conclusion_field="hypothesis")
        assert result.artifacts["casa_given_claims.claims"][0]["conclusion"] == "It is wet."

    def test_bad_record_raises_instead_of_being_skipped(self, tmp_path):
        with pytest.raises(ValueError, match="record 'g1'"):
            _given(tmp_path, [{"id": "g1", "premises": "as text", "claim": "c"}])

    def test_total_skip_raises(self, tmp_path):
        with pytest.raises(RuntimeError, match="every record was skipped"):
            _given(tmp_path, [GIVEN[1]])


# ── given context (a record's background) ─────────────────────────────

BACKGROUND = "A visitor spent one month in England and asked people about cheese."


class TestJoinGiven:
    def test_one_part_is_unchanged(self):
        assert join_given(["p two"]) == "p two"
        assert join_given(["A whole sentence."]) == "A whole sentence."

    def test_parts_without_periods_join_as_the_lab_did(self):
        assert join_given(["p one", "p two", "p three"]) == "p one. p two. p three"

    def test_a_closing_period_is_not_doubled(self):
        assert join_given(["First sentence.", "Second sentence."]) == "First sentence. Second sentence."

    def test_an_ellipsis_is_left_alone(self):
        assert join_given(["and so on...", "p two"]) == "and so on.... p two"

    def test_nothing_given_is_empty(self):
        assert join_given([]) == ""


class TestGivenContext:
    def test_text_is_stripped(self):
        assert given_context({"id": "x", "background": f"  {BACKGROUND} "}, "background") == BACKGROUND

    @pytest.mark.parametrize("empty", ["", "   "])
    def test_an_empty_text_means_none(self, empty):
        assert given_context({"id": "x", "background": empty}, "background") is None

    def test_a_missing_field_names_the_record(self):
        with pytest.raises(ValueError, match="record 'x' has no field 'background'"):
            given_context({"id": "x"}, "background")

    @pytest.mark.parametrize("value", [None, ["a sentence"], 3])
    def test_anything_but_text_is_refused(self, value):
        with pytest.raises(ValueError, match="'background' must be a string"):
            given_context({"id": "x", "background": value}, "background")

    def test_the_stage_carries_it_into_the_claims(self, tmp_path):
        records = [{**GIVEN[0], "background": BACKGROUND}, {**GIVEN[2], "background": ""}]
        claims = _given(tmp_path, records, given_context_field="background").artifacts[
            "casa_given_claims.claims"]
        assert claims[0]["given_context"] == BACKGROUND
        assert "given_context" not in claims[1]
        # the argument itself is unchanged: the background is no premise
        assert claims[0]["premises"] == ["Most swans seen so far are white.", "This bird is a swan."]
        assert BACKGROUND not in claims[0]["text"]

    def test_without_the_config_key_no_entry_has_one(self, tmp_path):
        records = [{**GIVEN[0], "background": BACKGROUND}]
        claims = _given(tmp_path, records).artifacts["casa_given_claims.claims"]
        assert "given_context" not in claims[0]


class TestInterveneWithGivenContext:
    def _run(self, tmp_path, claims):
        ctx = _ctx("casa_intervene", "casa_intervene", tmp_path,
                   artifacts={"casa_given_claims.claims": claims}, depends_on=["casa_given_claims"])
        model = _FakeCasaModel()
        return model, CasaInterveneStage().run(model, None, ctx)

    def test_one_premise_with_background_uses_the_prompt_with_given_text(self, tmp_path, fake_negator):
        claims = [{**CLAIMS[1], "given_context": BACKGROUND}]
        model, result = self._run(tmp_path, claims)
        names = [n for n, _ in model.calls]
        assert names == ["casa_sample_multi", "casa_revise"]
        assert model.calls[0][1][0]["other_premises"] == BACKGROUND
        # neither negated nor revised in: only the premise is
        assert model.calls[0][1][0]["neg_premise"] == "NOT p three."
        assert all(t["premise"] == "p three" for t in model.calls[1][1])
        units = result.artifacts["casa_intervene.units"]
        assert all(u["given_context"] == BACKGROUND for u in units)

    def test_background_stands_before_the_other_premises(self, tmp_path, fake_negator):
        claims = [{**CLAIMS[0], "given_context": BACKGROUND}]
        model, _ = self._run(tmp_path, claims)
        multi = dict(model.calls)["casa_sample_multi"]
        assert multi[0]["other_premises"] == f"{BACKGROUND} p two"
        assert multi[1]["other_premises"] == f"{BACKGROUND} p one"

    def test_without_background_tasks_and_units_are_as_before(self, tmp_path, fake_negator):
        model, result = self._run(tmp_path, CLAIMS)
        assert [n for n, _ in model.calls] == ["casa_sample_single", "casa_sample_multi", "casa_revise"]
        assert dict(model.calls)["casa_sample_multi"][0]["other_premises"] == "p two"
        assert all("given_context" not in u for u in result.artifacts["casa_intervene.units"])


def test_skip_metrics_count_the_skips_and_their_reasons():
    from stagekit_casa.checks import skip_metrics

    skipped = [{"id": 1, "reason": "no_premise"}, {"id": 2, "reason": "llm_failed"},
               {"id": 3, "reason": "no_premise"}]
    assert skip_metrics(skipped) == {"skipped_total": 3,
                                     "skipped_by_reason": {"no_premise": 2, "llm_failed": 1}}
    assert skip_metrics([]) == {"skipped_total": 0, "skipped_by_reason": {}}
