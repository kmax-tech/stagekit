"""CASA's intervention: negate, sample contexts, revise each to hold the premise.

casa_intervene
    Per premise: negate premise and conclusion with the rule-based
    negator (Anschütz et al. 2023, the original's), sample n contexts
    consistent with ¬P ∧ ¬C — with the other premises, and an entry's
    ``given_context`` where it has one, as given context (§2.5,
    Table 7b) — and revise each
    context to contain the premise (Table 8). Every unit keeps context,
    revision and raw response, so a verdict can be read back to the text
    that produced it.

The stage records skips as data (id + reason) and never drops a record
silently; a 100 % skip raises. The negator returns an unsupported
sentence UNCHANGED (the lab and the original let that through — on
Climate 30 % of premises, 2 % on BIG-bench); the port keeps the unit so
the item-wise diff against the lab run holds, but flags it
(``neg_premise_unchanged``) and counts it, because a unit whose
"negation" is the premise itself measures nothing. The same holds for the
conclusion: its contexts are then sampled for ¬P ∧ C, and every unit of
the item carries ``neg_conclusion_unchanged``.
"""

import importlib.metadata
import logging
import re
from collections.abc import Callable

from stagekit.config.classes import AppConfig, PipelineStageConfig
from stagekit.models.base import LLMCallResult
from stagekit.pipeline.registry import register_stage
from stagekit.stages.base import LLMWorkflowStage, StageContext, StageResult
from stagekit_casa.checks import count_reasons, failure_of, skip_metrics
from stagekit_casa.schemas import CASA_FLAGGED_NEGATIONS, CASA_SKIPPED, CASA_UNITS

logger = logging.getLogger(__name__)

DEFAULT_N_CONTEXTS = 3  # CASA §3.2: n = 3 units per argument

#: The parsers ``context_parser`` / ``revision_parser`` may name; the first
#: is the default (raw completion, as published), the second reads a chat
#: model's answer (stagekit_casa/parsers.py).
CONTEXT_PARSERS = ("casa_context_lines", "casa_context_lines_chat")
REVISION_PARSERS = ("casa_revision", "casa_revision_chat")

#: One closing period (not an ellipsis) at the end of a part.
_CLOSING_PERIOD = re.compile(r"(?<!\.)\.$")

_negator = None


def join_given(parts: list[str]) -> str:
    """The texts a sampled context has to contain, as one string for Table 7b.

    Joined with ``". "`` as the lab did. A part that already ends in one
    period loses it before the joining period, so whole sentences (a
    background, premises taken from the data) do not come out as
    ``"First.. Second."``. For parts without a closing period — what
    CASA's own segmentation yields except for the text's last segment —
    the result is the lab's, byte for byte.
    """
    stripped = [p.strip() for p in parts]
    return ". ".join([*(_CLOSING_PERIOD.sub("", p) for p in stripped[:-1]), *stripped[-1:]]).strip()


def _load_negator():
    """The rule-based negator, loaded once (spaCy model behind it)."""
    global _negator
    if _negator is None:
        # negate comes with the extra "casa" and may be absent where pyright runs;
        # the package re-exports Negator, pyright wants the source module.
        from negate.negate import Negator  # pyright: ignore[reportMissingImports]
        _negator = Negator()
    return _negator


def negator_version(negator) -> str:
    """``negate-<ver>/<spacy model>-<ver>`` — the negation determines the
    prompts but lives outside the repro hash, so it is written into the
    artifact and the metrics instead."""
    try:
        version = importlib.metadata.version("negate")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        version = "unknown"
    meta = getattr(getattr(negator, "spacy_model", None), "meta", {}) or {}
    return f"negate-{version}/{meta.get('name', '?')}-{meta.get('version', '?')}"


def negate_sentence(negator, sentence: str) -> tuple[str | None, bool]:
    """Negate one sentence the way the lab did: close it with a period first.

    Returns ``(negation, unchanged)``: None when the negator raised;
    ``unchanged`` is True when it returned the input (an unsupported
    sentence) — kept, flagged, counted.
    """
    closed = sentence.strip().rstrip(".") + "."
    try:
        negated = negator.negate_sentence(closed)
    except Exception as exc:  # noqa: BLE001 — the library raises assorted types; recorded, not fatal
        logger.warning("negation raised on %r: %s", sentence, exc)
        return None, False
    negated = (negated or "").strip()
    if not negated:
        return None, False
    return negated, negated == closed


#: How the negator's own warning about a sentence begins (negate 1.1.6,
#: negate.py: "Sentence not supported. Output might be arbitrary.").
NEGATOR_WARNING = "Sentence not supported"


class _Records(logging.Handler):
    """Keeps the messages logged while it is attached."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def negate_and_listen(negator, sentence: str) -> tuple[str | None, bool, bool]:
    """``negate_sentence``, and whether the negator warned about the sentence.

    Returns:
        ``(negation, unchanged, warned)``: the first two as
        ``negate_sentence`` returns them; ``warned`` is True when the
        negator logged that it does not support the sentence
        (``NEGATOR_WARNING``). The negation is returned all the same.
    """
    heard = _Records()
    negator.logger.addHandler(heard)
    try:
        negation, unchanged = negate_sentence(negator, sentence)
    finally:
        negator.logger.removeHandler(heard)
    return negation, unchanged, any(m.startswith(NEGATOR_WARNING) for m in heard.messages)


_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
#: Negated forms that are words although the spaCy vocabulary of the proof
#: run (en_core_web_md 3.8.0) does not list them ("mustn't" was reported as
#: unknown on 47 claims of BIG-bench-LFD, 2026-12-07).
KNOWN_NEGATED_FORMS = frozenset({"mustn't", "shan't", "oughtn't", "needn't", "mightn't", "daren't"})


def new_nonwords(sentence: str, negation: str, is_known: Callable[[str], bool]) -> list[str]:
    """The words a negation adds to its sentence that are no words.

    The rule-based negator builds verb forms that do not exist ("You
    saided you didwant to miss it.") and glues its auxiliary to the word
    before a typographic apostrophe ("Itdoesn't ’s too early."). This
    finds those two kinds. It is a list of suspects, not a check of the
    negation: a negation of real words with the wrong meaning passes.

    Args:
        sentence: The sentence as it went into the negator.
        negation: What the negator returned.
        is_known: Whether a lower-cased word, or its part before an
            apostrophe, is in the vocabulary.

    Returns:
        The lower-cased words of *negation* that are not in *sentence*,
        not in ``KNOWN_NEGATED_FORMS`` and unknown to *is_known*, in order.
    """
    given = set(_WORD.findall(sentence.lower()))
    return [
        word for word in _WORD.findall(negation.lower())
        if word not in given and word not in KNOWN_NEGATED_FORMS
        and not is_known(word) and not is_known(word.split("'")[0])
    ]


def vocabulary_of(negator) -> Callable[[str], bool]:
    """Whether a word is in the vocabulary of the negator's spaCy model."""
    vocab = negator.spacy_model.vocab
    return lambda word: not vocab[word].is_oov


@register_stage("casa_intervene")
class CasaInterveneStage(LLMWorkflowStage):
    """Negate, sample n contexts per premise (Table 7), revise each (Table 8).

    Config keys:
        n_contexts: Contexts per premise (default 3, CASA §3.2). The only
            place the number is set; every unit carries it as ``n_requested``.

    A claims entry may carry ``given_context`` (``casa_given_claims``): a
    text that holds in the situation without being a premise. It stands
    before the other premises in the sampling prompt and is copied into
    the entry's units; it is never negated or revised in.

    Metrics: ``n_premise_stages`` and ``negation_unchanged_stages`` count
    (argument, premise) pairs — the lab's word for the unit contexts are
    sampled for, not pipeline stages. A call that failed, or succeeded
    with an empty value, is a skip here (``not r.value``); the framework's
    own generate stages drop only a value that is None.

    Config keys for a chat model's answers (default: the two parsers of
    the published method, which read a raw completion):
        context_parser: ``casa_context_lines`` | ``casa_context_lines_chat``.
        revision_parser: ``casa_revision`` | ``casa_revision_chat``. With the
            chat parser a revision that is a refusal or carries frame the
            parser does not recognise is a skip (``revision_refusal``,
            ``revision_unrecognized_frame``, ``revision_empty``), not a unit:
            it never reaches the NLI model, and the skip carries the raw answer
            and the reason the model stopped (``finish_reason``). The premise is scored on the
            units that remain; one with none left falls under
            ``casa_score``'s ``missing_premise`` rule.
            Of several versions in one answer ("Option 1 …, Option 2 …")
            the first is the revision; the unit says so
            (``first_of_several``) and ``revisions_first_of_several`` counts them.

    ``negation_flagged_stages`` and ``negation_flagged_conclusions`` count
    negations in which the negator made up a word (``new_nonwords``),
    ``negation_warned_stages`` and ``negation_warned_conclusions`` those it
    logged as unsupported itself (``negate_and_listen``). The sentences of
    both stand in the artifact ``flagged_negations`` with ``nonwords`` and
    ``negator_warned``. They are used as they come, as the released code
    does (github.com/xxxiaol/CASA, code/claim_extraction.py): the counts
    say on how many premises the measurement rests on a doubtful sentence,
    at least.

    Artifacts: ``units`` (one per (item, premise, context), each carrying the
    raw sampling response of its stage — the diff against another run needs
    the bytes, not only the parsed contexts) and ``skipped``
    (id, premise_index, reason: negation_failed | no_contexts |
    llm_failed | revision_failed | revision_refusal |
    revision_unrecognized_frame | revision_empty).
    """

    requires_data = False
    _upstream_field = "claims"
    provides_artifacts = ["units", "skipped", "flagged_negations"]
    publishes = {"units": "casa_units.json"}
    artifact_schemas = {"units": CASA_UNITS, "skipped": CASA_SKIPPED,
                        "flagged_negations": CASA_FLAGGED_NEGATIONS}
    uses_prompts = ["casa_sample_single", "casa_sample_multi", "casa_revise"]
    # No fixed parser: which two read the answers follows from the config
    # (configured_parsers), so a run's instrument snapshot and its repro
    # hash name the parsers it used and no others.
    uses_parsers: list[str] = []
    parser_config_keys = ["context_parser", "revision_parser"]
    optional_config = ["n_contexts", "context_parser", "revision_parser"]

    @classmethod
    def configured_parsers(cls, config_override) -> list[str]:
        """The two parsers this config makes the stage use, sorted: the ones
        it names, and for a key it leaves out the published method's."""
        override = config_override or {}
        return sorted({
            override.get("context_parser") or CONTEXT_PARSERS[0],
            override.get("revision_parser") or REVISION_PARSERS[0],
        })

    @classmethod
    def check_stage_config(cls, stage_cfg: PipelineStageConfig, cfg: AppConfig) -> list[str]:
        errors = super().check_stage_config(stage_cfg, cfg)
        n = (stage_cfg.config_override or {}).get("n_contexts")
        if n is not None and (not isinstance(n, int) or n < 1):
            errors.append(f"stage '{stage_cfg.name}': n_contexts must be an integer >= 1, got {n!r}")
        for key, allowed in (("context_parser", CONTEXT_PARSERS), ("revision_parser", REVISION_PARSERS)):
            name = (stage_cfg.config_override or {}).get(key)
            if name is not None and name not in allowed:
                errors.append(f"stage '{stage_cfg.name}': {key} must be one of {list(allowed)}, got {name!r}")
        return errors

    def run(self, model, data, ctx: StageContext) -> StageResult:
        stage_name = ctx.stage_cfg.name  # type: ignore[union-attr]  # always set at runtime
        co = self.get_config(ctx.stage_cfg)
        n_contexts = int(co.get("n_contexts", DEFAULT_N_CONTEXTS))
        context_parser = co.get("context_parser", CONTEXT_PARSERS[0])
        revision_parser = co.get("revision_parser", REVISION_PARSERS[0])
        entries = self.resolve_upstream_artifact(ctx)

        negator = _load_negator()
        negator_id = negator_version(negator)
        is_known = vocabulary_of(negator)
        # negations with a made-up word, or that the negator itself warned about:
        # recorded, counted, used as they are
        flagged: list[dict] = []

        # 1 — negation, then one sampling task per (item, premise)
        skipped: list[dict] = []
        sample_jobs: list[dict] = []   # meta + fields; grouped by prompt below
        n_unchanged = 0
        n_conclusions_unchanged = 0
        for entry in entries:
            neg_conclusion, conclusion_unchanged, warned = negate_and_listen(negator, entry["conclusion"])
            if neg_conclusion is None:
                skipped.append({"id": entry["id"], "premise_index": None,
                                "reason": "negation_failed"})
                continue
            n_conclusions_unchanged += conclusion_unchanged
            nonwords = new_nonwords(entry["conclusion"], neg_conclusion, is_known)
            if nonwords or warned:
                flagged.append({"id": entry["id"], "premise_index": None, "sentence": entry["conclusion"],
                                "negation": neg_conclusion, "nonwords": nonwords, "negator_warned": warned})
            premises = entry["premises"]
            for j, premise in enumerate(premises):
                neg_premise, unchanged, warned = negate_and_listen(negator, premise)
                if neg_premise is None:
                    skipped.append({"id": entry["id"], "premise_index": j,
                                    "reason": "negation_failed"})
                    continue
                n_unchanged += unchanged
                nonwords = new_nonwords(premise, neg_premise, is_known)
                if nonwords or warned:
                    flagged.append({"id": entry["id"], "premise_index": j, "sentence": premise,
                                    "negation": neg_premise, "nonwords": nonwords, "negator_warned": warned})
                given = [entry["given_context"]] if entry.get("given_context") else []
                others = join_given([*given, *(p for k, p in enumerate(premises) if k != j)])
                fields = {
                    "n": n_contexts, "neg_premise": neg_premise,
                    "neg_conclusion": neg_conclusion,
                    "item_id": f"{entry['id']}|p{j}",
                }
                if others:
                    fields["other_premises"] = others
                sample_jobs.append({
                    "prompt": "casa_sample_multi" if others else "casa_sample_single",
                    "fields": fields,
                    "meta": {
                        "id": entry["id"], "premise_index": j, "premise": premise,
                        "neg_premise": neg_premise, "neg_premise_unchanged": unchanged,
                        "conclusion": entry["conclusion"], "neg_conclusion": neg_conclusion,
                        "neg_conclusion_unchanged": conclusion_unchanged,
                        **({"given_context": entry["given_context"]} if given else {}),
                    },
                })

        # 2 — sampling: one run_llm_step per prompt, results re-aligned by position
        all_results: list[LLMCallResult] = []
        stages_with_contexts: list[tuple[dict, list[str]]] = []
        for prompt in ("casa_sample_single", "casa_sample_multi"):
            group = [job for job in sample_jobs if job["prompt"] == prompt]
            if not group:
                continue
            results = self.run_llm_step(
                model, prompt=prompt, parser=context_parser,
                tasks=[job["fields"] for job in group], ctx=ctx, label=prompt,
            )
            all_results.extend(results)
            for job, r in zip(group, results):
                meta = job["meta"]
                if not r.success or not r.value:
                    skipped.append({"id": meta["id"], "premise_index": meta["premise_index"],
                                    "reason": "llm_failed", **failure_of(r)})
                    continue
                contexts = r.value.get("contexts") or []
                if not contexts:
                    # finish_reason "length" with an empty answer: the budget ended in the trace
                    skipped.append({"id": meta["id"], "premise_index": meta["premise_index"],
                                    "reason": "no_contexts", "finish_reason": r.finish_reason,
                                    "sample_response": r.value.get("response", "")})
                    continue
                stages_with_contexts.append(({**meta, "sample_response": r.value.get("response", "")}, contexts))

        # 3 — revision: one task per (item, premise, context)
        revise_tasks, revise_meta = [], []
        for meta, contexts in stages_with_contexts:
            for k, context in enumerate(contexts):
                revise_tasks.append({
                    "context": context, "premise": meta["premise"],
                    "item_id": f"{meta['id']}|p{meta['premise_index']}|u{k}",
                })
                revise_meta.append((meta, k, context))
        revise_results = self.run_llm_step(
            model, prompt="casa_revise", parser=revision_parser,
            tasks=revise_tasks, ctx=ctx, label="casa_revise",
        ) if revise_tasks else []
        all_results.extend(revise_results)

        units = []
        for (meta, k, context), r in zip(revise_meta, revise_results):
            if not r.success or not r.value:
                skipped.append({"id": meta["id"], "premise_index": meta["premise_index"],
                                "unit_index": k, "reason": "revision_failed", **failure_of(r)})
                continue
            # only the chat parser sets "unreadable": a refusal, or frame it does not recognise
            if r.value.get("unreadable"):
                skipped.append({"id": meta["id"], "premise_index": meta["premise_index"],
                                "unit_index": k, "reason": f"revision_{r.value['unreadable']}",
                                # "length" with an empty answer: the budget ended in the trace
                                "finish_reason": r.finish_reason,
                                "revision_response": r.value.get("response", "")})
                continue
            units.append({
                **meta, "unit_index": k, "n_requested": n_contexts,
                "context": context, "revised": r.value.get("revised", ""),
                # True only with the chat parser: the answer offered several versions, this is the first
                "first_of_several": bool(r.value.get("first_of_several", False)),
                "revision_response": r.value.get("response", ""),
                "negator": negator_id,
            })

        if entries and not units:
            raise RuntimeError(
                f"{stage_name}: no unit survived ({count_reasons(skipped)}) — nothing to measure"
            )

        self.publish_output(ctx, stage_name, "units", units)
        metrics = {
            "count": len(units),
            "n_items": len(entries),
            "n_premise_stages": len(sample_jobs),
            "n_contexts": n_contexts,
            "negation_unchanged_stages": n_unchanged,
            "negation_unchanged_conclusions": n_conclusions_unchanged,
            "revisions_first_of_several": sum(u["first_of_several"] for u in units),
            "negation_flagged_stages": sum(bool(f["nonwords"]) and f["premise_index"] is not None for f in flagged),
            "negation_flagged_conclusions": sum(bool(f["nonwords"]) and f["premise_index"] is None for f in flagged),
            "negation_warned_stages": sum(f["negator_warned"] and f["premise_index"] is not None for f in flagged),
            "negation_warned_conclusions": sum(f["negator_warned"] and f["premise_index"] is None for f in flagged),
            "negator": negator_id,
            **skip_metrics(skipped),
            **LLMCallResult.summarize(all_results),
        }
        return StageResult(
            metrics=metrics,
            artifacts={f"{stage_name}.units": units, f"{stage_name}.skipped": skipped,
                       f"{stage_name}.flagged_negations": flagged},
            data=data,
        )
