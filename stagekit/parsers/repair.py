"""What stagekit's repair did to one model answer before the parser read it.

``BaseResponseParser.repair_answer`` runs the parser's ``repair_json`` over
the answer and describes the result with :func:`describe_repair`. The
description is a record, not a verdict: whether a repaired answer may enter
a result number is the experiment's registered evaluation rule, not
stagekit's. stagekit neither drops nor down-weights a repaired answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

#: The kinds of change :func:`describe_repair` names, each a property of the
#: raw answer (what the model returned) or of the repaired value:
#:
#: - ``ends_open``: the raw answer ends inside an open string, array or
#:   object (counted from its first ``{`` or ``[``) — what a cut-off answer
#:   looks like. The text alone cannot tell a cut-off from a model that
#:   never closed its JSON; the backend's finish reason can ("length"), and
#:   with finish reason "unknown" the two stay apart only as far as this.
#: - ``text_after_json``: the raw answer starts with a complete JSON value
#:   and other text follows it; the repair kept that value and dropped the
#:   text.
#: - ``code_fence``: the raw answer starts with a Markdown code fence.
#: - ``no_json_found``: the repair produced no JSON value (empty text).
#: - ``schema_changed_values``: the raw answer is valid JSON, but the
#:   repaired value differs — the parser's ``OUTPUT_SCHEMA`` (or its own
#:   ``repair_json``) coerced a type, filled a default or dropped a key.
#: - ``other``: changed, but none of the above applies (quotes or commas
#:   fixed, text before the JSON dropped, …): a format fix this module does
#:   not tell apart further.
REPAIR_KINDS = (
    "ends_open", "text_after_json", "code_fence", "no_json_found",
    "schema_changed_values", "other",
)


class AnswerRefusedError(ValueError):
    """The repair is off (``meta.repair_answers: false``) and the repair
    would have changed the answer — it may be broken JSON, or valid JSON a
    schema would coerce.

    Attributes:
        kinds: The changes the repair would have made (``REPAIR_KINDS``).
    """

    def __init__(self, message: str, kinds: tuple[str, ...]) -> None:
        super().__init__(message)
        self.kinds = kinds


def refusal_message(raw: str, repair: AnswerRepair) -> str:
    """Why an answer is refused with the repair off: what the repair would
    have changed (its kinds), where the switch is, and the answer itself
    (its first 300 characters)."""
    shown = raw if len(raw) <= 300 else raw[:300] + f"... ({len(raw)} characters)"
    return (
        f"the repair would change this answer ({', '.join(repair.kinds)}); "
        f"repair is off (meta.repair_answers: false in the config's meta "
        f"section), so the answer is refused, not repaired. Answer: {shown!r}"
    )


@dataclass(frozen=True)
class AnswerRepair:
    """What the parser read, and whether the repair changed the model's answer.

    Attributes:
        text: The text ``parse()`` reads: the repaired answer, or the raw
            answer when the repair is off.
        repaired: True when ``text`` differs from the raw answer by the
            rule of ``describe_repair`` (compared after stripping
            surrounding whitespace). Valid JSON that the repair only
            re-spaced is not repaired; a schema that coerced a type or
            filled a default is.
        kinds: Which changes were seen (``REPAIR_KINDS``), in that order;
            empty when not repaired.
        enabled: Whether the repair ran (``meta.repair_answers``).
    """

    text: str
    repaired: bool
    kinds: tuple[str, ...]
    enabled: bool


def describe_repair(raw: str, text: str) -> AnswerRepair:
    """Compare a raw answer with its repaired text (the repair was on).

    The rule: the answer counts as repaired unless ``text`` equals ``raw``,
    or both decode as JSON to the same value. Values are compared in a
    canonical spelling (``json.dumps`` with sorted keys), so re-spacing and
    key order are no repair, while ``true`` against ``1`` or ``"3"``
    against ``3`` is. The one normalisation before the comparison is the
    caller's: ``LLMBaseModel`` strips surrounding whitespace from the
    answer it hands over; the raw answer it stores keeps it.

    Args:
        raw: The answer as the parser received it.
        text: What the parser's ``repair_json`` made of it.

    Returns:
        The repair, with the kinds of change seen (``REPAIR_KINDS``).
    """
    raw_value = _json_value(raw)
    if text == raw or (raw_value is not None and raw_value == _json_value(text)):
        return AnswerRepair(text=text, repaired=False, kinds=(), enabled=True)
    leading = _leading_json_value(raw)
    kinds = [
        kind for kind, seen in (
            ("ends_open", _ends_open(raw)),
            ("text_after_json", leading is not None and leading == _json_value(text)),
            ("code_fence", raw.lstrip().startswith("```")),
            ("no_json_found", text.strip() == ""),
            ("schema_changed_values", raw_value is not None),
        ) if seen
    ]
    return AnswerRepair(text=text, repaired=True, kinds=tuple(kinds or ["other"]), enabled=True)


def _json_value(text: str) -> str | None:
    """TEXT's JSON value in a canonical spelling, or None if TEXT is no JSON."""
    try:
        return json.dumps(json.loads(text), sort_keys=True)
    except json.JSONDecodeError:
        return None


def _leading_json_value(raw: str) -> str | None:
    """The canonical JSON value RAW starts with when other text follows it,
    else None (RAW is one JSON value, or does not start with one)."""
    stripped = raw.strip()
    try:
        value, end = json.JSONDecoder().raw_decode(stripped)
    except json.JSONDecodeError:
        return None
    return json.dumps(value, sort_keys=True) if end < len(stripped) else None


def _ends_open(raw: str) -> bool:
    """Whether RAW, from its first ``{`` or ``[``, ends inside an open string,
    array or object. Brackets inside strings do not count; whether the
    brackets match in kind is not checked."""
    starts = [i for i in (raw.find("{"), raw.find("[")) if i >= 0]
    if not starts:
        return False
    depth, in_string, escaped = 0, False, False
    for char in raw[min(starts):]:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
    return in_string or depth > 0
