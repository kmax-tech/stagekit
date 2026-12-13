"""Pairwise choice and its Bradley-Terry ranking: each record holds two options; the model picks one.

A record carries the two options' texts (``option_fields``) and whatever
else a template shows (``context_fields``). For every form in
``prompts_by_form`` ({form: template}) and both orders the stage asks one
A/B question: order ``lr`` puts the first option on slot A, ``rl`` on slot
B, so a position preference shows up and cancels in the fold
(``stagekit.analysis.bradley_terry.fold_orders``). One row per call goes to
the row artifact ``choices`` (JSONL):

    id            the row id (``row_id``, str.format over the record's fields, form and order)
    item_id       the record's ``id``
    form, order   the form and "lr" | "rl"
    first, second the options' ids (``option_id_fields``), else "first" / "second"
    prompt_sha256 sha256 of the prompt as sent
    answer        the raw answer, never repaired; for a call without a
                  read answer, the last answer that was not empty ("" when
                  all were or none came)
    letter        "A" | "B" | "TIE" | None, by the stage's ``parser`` (``{"letter": ...}``).
                  None is a call without a read letter; ``outcome`` says why.
                  "TIE" is a third answer, neither option preferred: only a
                  parser a project registers for a prompt that offers it
                  returns it, the core's ``ab_letter`` parsers never do
    chosen        "first" | "second" | "tie" | None — the option the letter
                  picked; "tie" for the letter "TIE", in both orders
    finish_reason as the backend reported it
    outcome       what became of the call (``stagekit.models.outcomes``):
                  "answered"; "unreadable" | "truncated" | "empty" — the model
                  gave all ``meta.max_retries`` + 1 answers and the parser
                  read none (with ``ab_letter`` an answer without a letter
                  parses, so the row is "answered" with letter None);
                  "lost" — backend errors are why answers are missing. A
                  lost call stops the stage; with ``skip_lost_calls`` it is
                  a row and the stage goes on
    attempt_outcomes  what each pass of the retry loop brought, in order: an
                  answer's outcome, or "infrastructure" for a backend error.
                  Empty for a hit in stagekit's cache of parsed answers
    answers_drawn, infrastructure_errors  the two counts of those passes. An
                  answer the labkit backend read from labkit's cache counts
                  like one the model gave; labkit's own transport retries
                  inside one pass are not counted
    attempts      answers_drawn + infrastructure_errors
    + keep_fields copied from the record
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, ClassVar

from stagekit.analysis.bradley_terry import strengths_by_group
from stagekit.config.classes import AppConfig, PipelineStageConfig
from stagekit.models.base import LLMCallResult
from stagekit.pipeline.registry import register_stage
from stagekit.prompts.base import PromptRenderer
from stagekit.stages.base import (
    LLMWorkflowStage,
    PipelineStage,
    StageContext,
    StageResult,
)

logger = logging.getLogger(__name__)

#: order -> (option on slot A, option on slot B)
ORDERS: dict[str, tuple[str, str]] = {"lr": ("first", "second"), "rl": ("second", "first")}
#: placeholders the two options fill when the config names none
DEFAULT_SLOTS = ("a", "b")
DEFAULT_ROW_ID = "{id}|{form}|{order}"
#: the letter of the third answer (neither option preferred), and its value in ``chosen``
TIE_LETTER = "TIE"
TIE = "tie"


def chosen_option(order: str, letter: str | None) -> str | None:
    """What LETTER picks under ORDER: the option on its slot ("first" | "second") for "A" and "B",
    ``TIE`` for ``TIE_LETTER`` whatever the order; None for no letter.

    Raises:
        ValueError: LETTER is none of "A", "B", ``TIE_LETTER`` — never read as slot B.
    """
    if letter is None:
        return None
    if letter == TIE_LETTER:
        return TIE
    on_a, on_b = ORDERS[order]
    if letter == "A":
        return on_a
    if letter == "B":
        return on_b
    raise ValueError(f"letter {letter!r} is none of 'A', 'B', {TIE_LETTER!r}")


def _two(value: Any) -> bool:
    """Whether VALUE is two distinct non-empty strings."""
    return (isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, str) and v for v in value)
            and value[0] != value[1])


@register_stage("pairwise_choice")
class PairwiseChoiceStage(LLMWorkflowStage):
    """Ask every record's two options in each form of ``prompts_by_form`` and both orders; rows in ``choices``.

    Config (``config_override``):
        prompts_by_form: {form: template} — the templates sent, one per form.
        parser: the parser reading each answer; returns ``{"letter": "A" | "B" | None}`` (``ab_letter``,
            or ``ab_letter_required``, which asks again for an answer without a letter). A project's
            parser for a prompt with a third answer may also return ``"TIE"``; the row then has
            ``chosen`` "tie", the metrics count it under ``ties``, and ``bradley_terry`` refuses
            such rows. Any other letter stops the stage.
        option_fields: [first, second] — the record fields holding the two option texts.
        option_id_fields: [first, second] — record fields naming the options in the rows (optional).
        slots: [A, B] — the template placeholders the options fill (default ["a", "b"]).
        context_fields: {placeholder: record field} — what else the template shows (default none).
        row_id: str.format template of the row id over the record's fields, ``form`` and ``order``
            (default "{id}|{form}|{order}").
        keep_fields: record fields copied into every row (default none).
        skip_lost_calls: true writes a call lost to backend errors as a row with outcome "lost"
            and goes on; false (default) stops the stage there, so that the same command asks it
            again. What an evaluation does with an item that lacks a comparison is the project's
            rule; the fold drops a pair with a missing order (``BradleyTerryStage``).
    """

    requires_data = True
    provides_artifacts: ClassVar[list[str]] = ["choices"]
    row_artifacts: ClassVar[list[str]] = ["choices"]
    prompt_config_keys: ClassVar[list[str]] = ["prompts_by_form"]
    parser_config_keys: ClassVar[list[str]] = ["parser"]
    required_config: ClassVar[list[str]] = ["prompts_by_form", "parser", "option_fields"]
    optional_config: ClassVar[list[str]] = [
        *LLMWorkflowStage.optional_config,
        "option_id_fields", "slots", "context_fields", "row_id", "keep_fields", "batch_size",
        "skip_lost_calls",
    ]

    @classmethod
    def check_stage_config(cls, stage_cfg: PipelineStageConfig, cfg: AppConfig) -> list[str]:
        """The base checks, and the shape of each key."""
        errors = super().check_stage_config(stage_cfg, cfg)
        co = stage_cfg.config_override or {}
        where = f"stage '{stage_cfg.name}'"
        forms = co.get("prompts_by_form")
        if forms is not None and not (isinstance(forms, dict) and forms
                                      and all(isinstance(k, str) and isinstance(v, str) for k, v in forms.items())):
            errors.append(f"{where}: prompts_by_form must map form names to templates, got {forms!r}")
        if "option_fields" in co and not _two(co["option_fields"]):
            errors.append(f"{where}: option_fields must be two record fields, got {co['option_fields']!r}")
        if "option_id_fields" in co and not _two(co["option_id_fields"]):
            errors.append(f"{where}: option_id_fields must be two record fields, got {co['option_id_fields']!r}")
        if "slots" in co and not _two(co["slots"]):
            errors.append(f"{where}: slots must be two distinct placeholder names, got {co['slots']!r}")
        context = co.get("context_fields", {})
        if not (isinstance(context, dict) and all(isinstance(v, str) for v in context.values())):
            errors.append(f"{where}: context_fields must map placeholders to record fields, got {context!r}")
        if not isinstance(co.get("skip_lost_calls", False), bool):
            errors.append(f"{where}: skip_lost_calls must be true or false, got {co['skip_lost_calls']!r}")
        return errors

    def run(self, model, data, ctx: StageContext) -> StageResult:  # type: ignore[override]
        """0 read the config · 1 per form: build the tasks (``_tasks``), ask them (``run_llm_step``),
        turn each result into a row (``_row``) · 2 refuse duplicate row ids · 3 return the rows.

        Ends early: a record without a named field raises KeyError (1); a lost call — backend
        errors are why it has no answer — raises RuntimeError (1) unless ``skip_lost_calls`` is
        true; a parser result without ``letter``, or with a letter that is none of "A", "B",
        "TIE", raises ValueError (1); two rows under one id raise ValueError (2). A call whose answers all came and were not read ends nothing: it is
        a row with letter None.
        """
        stage_name = ctx.stage_cfg.name
        co = self.get_config(ctx.stage_cfg)  # 0
        records = self.resolve_data(data)
        skip_lost_calls = co.get("skip_lost_calls", False)

        rows: list[dict] = []
        results: list[LLMCallResult] = []
        for form, template_name in co["prompts_by_form"].items():  # 1
            tasks = self._tasks(records, form, co)
            step = self.run_llm_step(model, prompt=template_name, parser=co["parser"],
                                     tasks=[task["fields"] for task in tasks], ctx=ctx, label=template_name,
                                     batch_size=co.get("batch_size"))
            rows += [self._row(task, template_name, co["parser"], result, skip_lost_calls=skip_lost_calls)
                     for task, result in zip(tasks, step, strict=True)]
            results += step

        ids = [row["id"] for row in rows]  # 2
        doubled = sorted({i for i in ids if ids.count(i) > 1})
        if doubled:
            raise ValueError(f"{stage_name}: row ids are not unique (row_id {co.get('row_id', DEFAULT_ROW_ID)!r}): {doubled[:5]}")

        return StageResult(  # 3
            metrics={"count": len(rows),
                     "unreadable": sum(r["letter"] is None and r["outcome"] != "lost" for r in rows),
                     "ties": sum(r["chosen"] == TIE for r in rows),
                     "lost": sum(r["outcome"] == "lost" for r in rows),
                     **LLMCallResult.summarize(results)},
            artifacts={f"{stage_name}.choices": rows},
            data=data,
        )

    @staticmethod
    def _tasks(records: list[dict], form: str, co: dict) -> list[dict]:
        """One task per record and order: ``fields`` fill the template, ``row`` starts the row.

        Raises:
            KeyError: A record lacks a field the config names.
        """
        first_field, second_field = co["option_fields"]
        slot_a, slot_b = co.get("slots", DEFAULT_SLOTS)
        context = dict(co.get("context_fields", {}))
        id_fields = co.get("option_id_fields")
        keep = list(co.get("keep_fields", []))
        needed = ["id", first_field, second_field, *context.values(), *(id_fields or []), *keep]
        tasks = []
        for record in records:
            missing = sorted({f for f in needed if f not in record})
            if missing:
                raise KeyError(f"record {record.get('id')!r} lacks {missing}")
            options = {"first": record[first_field], "second": record[second_field]}
            names = ({"first": record[id_fields[0]], "second": record[id_fields[1]]} if id_fields
                     else {"first": "first", "second": "second"})
            for order, (on_a, on_b) in ORDERS.items():
                row_id = co.get("row_id", DEFAULT_ROW_ID).format(**record, form=form, order=order)
                tasks.append({
                    "fields": {slot_a: options[on_a], slot_b: options[on_b],
                               **{p: record[f] for p, f in context.items()}, "item_id": row_id},
                    "row": {"id": row_id, "item_id": record["id"], "form": form, "order": order,
                            "first": names["first"], "second": names["second"],
                            **{f: record[f] for f in keep}},
                })
        return tasks

    @staticmethod
    def _row(task: dict, template_name: str, parser_name: str, result: LLMCallResult, *,
             skip_lost_calls: bool = False) -> dict:
        """The row of one call: the task's row fields, the sent prompt's sha256, answer, letter, choice
        and what became of the call (``LLMCallResult.outcome``).

        A call whose allowed answers all came and were not read is a row
        with letter None and the last answer that was not empty. A lost
        call — the model gave fewer answers than allowed, because backend
        errors came in between or ended the call — stops the stage, also
        when an earlier attempt left a raw answer; with ``skip_lost_calls``
        it is a row with letter None and outcome "lost".

        Raises:
            RuntimeError: The call was lost and ``skip_lost_calls`` is false; or it ended on an
                error no retry can fix (``LLMCallResult.stopped_on_fatal_error``), whatever the switch.
            ValueError: The parser returned no ``letter``, or one that is none of "A", "B", "TIE".
        """
        from stagekit.parsers.registry import get_parser
        from stagekit.prompts.registry import get_prompt

        row = task["row"]
        outcome = result.outcome
        if result.stopped_on_fatal_error:  # not skipped: every call would fail the same way
            raise RuntimeError(
                f"{row['id']}: the call ended on an error no retry can fix ({result.error_type}: {result.error}); "
                f"fix the configuration, skip_lost_calls does not apply")
        if outcome == "lost" and not skip_lost_calls:
            raise RuntimeError(
                f"{row['id']}: the call is lost to backend errors ({result.error_type}: {result.error}) after "
                f"{result.answers_drawn} of {result.answers_allowed} answers. Run the same command again; "
                f"skip_lost_calls writes it as a row with outcome 'lost' instead")
        if outcome != "answered":
            letter = None
        elif isinstance(result.value, dict) and "letter" in result.value:
            letter = result.value["letter"]
        else:
            raise ValueError(f"parser '{parser_name}' returned no 'letter' for {row['id']}: {result.value!r}")
        try:
            chosen = chosen_option(row["order"], letter)
        except ValueError as exc:
            raise ValueError(f"{row['id']}: parser '{parser_name}' returned a {exc}") from exc
        fields = get_parser(parser_name).prepare_fields(dict(task["fields"]))
        prompt = PromptRenderer.render(get_prompt(template_name), fields)
        return {**row, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "answer": result.raw_response or "",
                "letter": letter, "chosen": chosen, "finish_reason": result.finish_reason,
                "outcome": outcome, "attempt_outcomes": list(result.attempt_outcomes),
                "answers_drawn": result.answers_drawn, "infrastructure_errors": result.infrastructure_errors,
                "attempts": result.attempts}


@register_stage("bradley_terry")
class BradleyTerryStage(PipelineStage):
    """Bradley-Terry log-strengths per group from the ``choices`` rows of the stage it depends on.

    No model. A row whose ``chosen`` is "tie" (a third answer of ``pairwise_choice``) stops the
    stage with ValueError: the fold has no rule for it. The rows are folded per pair over both orders
    (``stagekit.analysis.bradley_terry.fold_orders``) and fitted per group
    (``strengths_by_group``). Row artifact ``strengths``: one row per group
    and option — the ``group_by`` fields, ``option``, ``log_strength``
    (normalised to sum 0 within the group), ``n_pairs``.

    Config (``config_override``), all required — each moves the numbers:
        group_by: row fields whose values form one group (e.g. ["item_id", "form"]).
        iters: MM iterations.
        prior: pseudo-ties per ordered pair (0 adds none).
    """

    requires_data = False
    _upstream_field = "choices"
    provides_artifacts: ClassVar[list[str]] = ["strengths"]
    row_artifacts: ClassVar[list[str]] = ["strengths"]
    required_config: ClassVar[list[str]] = ["group_by", "iters", "prior"]

    def run(self, model, data, ctx: StageContext) -> StageResult:  # model: none, this stage fits numbers
        """Fold and fit the upstream rows; the dropped pairs (one order without a
        readable answer) are counted in the metrics and logged, never silent."""
        stage_name = ctx.stage_cfg.name
        co = self.get_config(ctx.stage_cfg)
        rows = self.resolve_upstream_artifact(ctx)
        strengths, dropped = strengths_by_group(rows, group_by=list(co["group_by"]), iters=int(co["iters"]),
                                                prior=float(co["prior"]))
        if dropped:
            logger.warning("%s: %d pairs dropped — one order without a readable answer, e.g. %s",
                           stage_name, len(dropped), dropped[:3])
        groups = {tuple(r[f] for f in co["group_by"]) for r in strengths}
        return StageResult(
            metrics={"groups": len(groups), "options": len(strengths),
                     "pairs": sum(r["n_pairs"] for r in strengths) // 2, "pairs_dropped": len(dropped)},
            artifacts={f"{stage_name}.strengths": strengths},
            data=data,
        )
