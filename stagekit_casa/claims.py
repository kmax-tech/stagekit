"""CASA's first step: which sentences are the premises, which is the conclusion.

Two stages write the same ``claims`` artifact:

casa_claim_extract
    Segment the argument at punctuation, then conjunctions (§2.1 / A.1),
    list the claims, and ask the model which one is the conclusion
    (Table 6). The rest are premises; how they relate is not modelled.
    Port of the lab scorer counterfactual-worlds 06-casa-repro/scripts/casa.py.

casa_given_claims
    Take premises and conclusion from fields of the record. No model call.
    Not part of the published method.

Both record skips as data (id + reason) and never drop a record silently;
a 100 % skip raises.
"""

import logging
import re

from stagekit.models.base import LLMCallResult
from stagekit.pipeline.registry import register_stage
from stagekit.stages.base import (
    LLMWorkflowStage,
    PipelineStage,
    StageContext,
    StageResult,
)
from stagekit_casa.checks import count_reasons, failure_of
from stagekit_casa.schemas import CASA_CLAIMS, CASA_SKIPPED

logger = logging.getLogger(__name__)

# ── segmentation (port of CASA's claim_extraction.py, verbatim) ──────
SPLIT_PUNCT = r"; |, |\. |\? |- "
SPLIT_CONJ = (r" because | so | if | and | but | otherwise | or "
              r"| Because | So | If | And | But | Otherwise | Or ")
#: A shorter fragment is never a claim (lab value; also the parsers' floor).
MIN_CLAIM_CHARS = 10


def segment(text: str, min_chars: int = MIN_CLAIM_CHARS) -> list[str]:
    """Argument -> candidate claims: punctuation first, conjunctions as fallback.

    A.1: "we first check if the argument can be split with punctuation
    marks like periods and semicolons. If not, we further split it with
    conjunction words like because and so." The released code (and this
    port) also splits at commas and dashes.
    """
    parts = [p.strip() for p in re.split(SPLIT_PUNCT, text) if len(p.strip()) >= min_chars]
    if len(parts) == 1:
        sub = re.split(SPLIT_CONJ, " " + parts[0] + " ")
        parts = [s.strip() for s in sub if len(s.strip()) >= min_chars]
    return parts


def choices_listing(claims: list[str]) -> str:
    """The numbered list the extraction prompt shows: ``1. ...\\n2. ...``."""
    return "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))


def given_parts(record: dict, premises_field: str, conclusion_field: str) -> tuple[list[str], str]:
    """The premises and the conclusion a record carries, stripped.

    Returns:
        ``(premises, conclusion)``; the premise list may be empty.

    Raises:
        ValueError: If a field is missing, the premises are not a list of
            non-empty strings, or the conclusion is not a non-empty string.
            The message names the record.
    """
    rid = record.get("id")
    for field in (premises_field, conclusion_field):
        if field not in record:
            raise ValueError(f"record {rid!r} has no field {field!r} (has: {sorted(record)})")
    premises, conclusion = record[premises_field], record[conclusion_field]
    if not isinstance(premises, list) or not all(isinstance(p, str) and p.strip() for p in premises):
        raise ValueError(
            f"record {rid!r}: {premises_field!r} must be a list of non-empty strings, got {premises!r}"
        )
    if not isinstance(conclusion, str) or not conclusion.strip():
        raise ValueError(
            f"record {rid!r}: {conclusion_field!r} must be a non-empty string, got {conclusion!r}"
        )
    return [p.strip() for p in premises], conclusion.strip()


def given_context(record: dict, field: str) -> str | None:
    """The text a record gives as holding in every sampled context, stripped.

    Returns:
        The text, or None when the field is an empty string (a record of
        a dataset without such a text).

    Raises:
        ValueError: If the field is missing or not a string. The message
            names the record.
    """
    rid = record.get("id")
    if field not in record:
        raise ValueError(f"record {rid!r} has no field {field!r} (has: {sorted(record)})")
    value = record[field]
    if not isinstance(value, str):
        # ValueError like every other bad record of this stage, so a caller catches one type
        raise ValueError(f"record {rid!r}: {field!r} must be a string, got {value!r}")  # noqa: TRY004
    return value.strip() or None


@register_stage("casa_claim_extract")
class CasaClaimExtractStage(LLMWorkflowStage):
    """Segment the argument and let the model pick the conclusion (Table 6).

    Config keys:
        min_claim_chars: Segments shorter than this are dropped (default 10).

    Artifacts: ``claims`` (id, text, claims, conclusion_index, conclusion,
    premises) and ``skipped`` (id, reason: no_premise |
    extract_unparseable | llm_failed).
    """

    requires_data = True
    provides_artifacts = ["claims", "skipped"]
    artifact_schemas = {"claims": CASA_CLAIMS, "skipped": CASA_SKIPPED}
    uses_prompts = ["casa_claim_extract"]
    uses_parsers = ["casa_conclusion_index"]
    optional_config = ["min_claim_chars"]

    def run(self, model, data, ctx: StageContext) -> StageResult:
        data = self.resolve_data(data)
        stage_name = ctx.stage_cfg.name  # type: ignore[union-attr]  # always set at runtime
        co = self.get_config(ctx.stage_cfg)
        min_chars = int(co.get("min_claim_chars", MIN_CLAIM_CHARS))

        tasks, task_meta, skipped = [], [], []
        for rec in data:
            claims = segment(rec["text"], min_chars)
            if len(claims) < 2:
                # CASA's Climate filter exists for this case: one claim has
                # no premise, so sufficiency is undefined.
                skipped.append({"id": rec["id"], "reason": "no_premise"})
                continue
            tasks.append({
                "text": rec["text"], "choices": choices_listing(claims),
                "n_claims": len(claims), "item_id": rec["id"],
            })
            task_meta.append((rec["id"], rec["text"], claims))

        results = self.run_llm_step(
            model, prompt="casa_claim_extract", parser="casa_conclusion_index",
            tasks=tasks, ctx=ctx, label="claim_extract",
        )

        entries = []
        for (rid, text, claims), r in zip(task_meta, results):
            if not r.success or not r.value:
                skipped.append({"id": rid, "reason": "llm_failed", **failure_of(r)})
                continue
            idx = r.value.get("index")
            if idx is None:
                skipped.append({"id": rid, "reason": "extract_unparseable"})
                continue
            entries.append({
                "id": rid, "text": text, "claims": claims,
                "conclusion_index": idx, "conclusion": claims[idx],
                "premises": [c for i, c in enumerate(claims) if i != idx],
            })

        if data and not entries:
            raise RuntimeError(
                f"{stage_name}: every record was skipped "
                f"({count_reasons(skipped)}) — nothing to measure"
            )

        self.publish_output(ctx, stage_name, "claims", entries)
        metrics = {
            "count": len(entries),
            "n_input": len(data),
            "n_premises": sum(len(e["premises"]) for e in entries),
            "skipped_total": len(skipped),
            "skipped_by_reason": count_reasons(skipped),
            **LLMCallResult.summarize(results),
        }
        return StageResult(
            metrics=metrics,
            artifacts={f"{stage_name}.claims": entries, f"{stage_name}.skipped": skipped},
            data=data,
        )


@register_stage("casa_given_claims")
class CasaGivenClaimsStage(PipelineStage):
    """Take premises and conclusion from the records; no model call.

    For data that already carries the argument's parts. CASA's own first
    stage (``casa_claim_extract``) splits the text at punctuation and lets
    the model pick the conclusion; this stage replaces it and writes the
    same ``claims`` artifact, so ``casa_intervene`` and ``casa_score``
    run unchanged. It is a deviation from the published method, and a
    report that uses it says so.

    Config keys:
        premises_field: Record key holding the premises, a list of
            strings (required).
        conclusion_field: Record key holding the conclusion, a string
            (required).
        given_context_field: Record key holding a text that is given in
            the situation without being a premise, e.g. a background
            sentence (optional). ``casa_intervene`` asks for it in every
            sampled context, the way CASA asks for the other premises
            (Table 7b); it is neither negated nor revised in. An empty
            string means the record has none. Not part of the published
            method.

    Artifacts: ``claims`` (as ``casa_claim_extract`` writes it; ``text``
    is the premises and the conclusion joined by spaces, ``claims`` the
    premises followed by the conclusion; ``given_context`` only where the
    record has one) and ``skipped`` (id, reason: no_premise).

    Raises:
        ValueError: If a record lacks a configured field, the premises
            are not a list of strings, the conclusion is not a non-empty
            string, or the given context is not a string. A record with an empty premise list is a
            skip (``no_premise``): sufficiency is undefined without a
            premise, as in ``casa_claim_extract``.
        RuntimeError: If every record was skipped.
    """

    requires_data = True
    provides_artifacts = ["claims", "skipped"]
    artifact_schemas = {"claims": CASA_CLAIMS, "skipped": CASA_SKIPPED}
    required_config = ["premises_field", "conclusion_field"]
    optional_config = ["given_context_field"]

    def run(self, model, data, ctx: StageContext) -> StageResult:
        data = self.resolve_data(data)
        stage_name = ctx.stage_cfg.name  # type: ignore[union-attr]  # always set at runtime
        co = self.get_config(ctx.stage_cfg)

        entries, skipped = [], []
        for rec in data:
            premises, conclusion = given_parts(rec, co["premises_field"], co["conclusion_field"])
            if not premises:
                skipped.append({"id": rec["id"], "reason": "no_premise"})
                continue
            entry = {
                "id": rec["id"], "text": " ".join([*premises, conclusion]),
                "claims": [*premises, conclusion],
                "conclusion_index": len(premises), "conclusion": conclusion,
                "premises": premises,
            }
            context_field = co.get("given_context_field")
            context = given_context(rec, context_field) if context_field else None
            if context:
                entry["given_context"] = context
            entries.append(entry)

        if data and not entries:
            raise RuntimeError(
                f"{stage_name}: every record was skipped "
                f"({count_reasons(skipped)}) — nothing to measure"
            )

        self.publish_output(ctx, stage_name, "claims", entries)
        metrics = {
            "count": len(entries),
            "n_input": len(data),
            "n_premises": sum(len(e["premises"]) for e in entries),
            "skipped_total": len(skipped),
            "skipped_by_reason": count_reasons(skipped),
            "n_with_given_context": sum(1 for e in entries if "given_context" in e),
        }
        return StageResult(
            metrics=metrics,
            artifacts={f"{stage_name}.claims": entries, f"{stage_name}.skipped": skipped},
            data=data,
        )
