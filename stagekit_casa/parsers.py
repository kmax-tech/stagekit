"""Parsers for the three LLM steps of CASA (plain text, not JSON).

Ported from the counterfactual-worlds lab area 06-casa-repro
(``scripts/casa.py``: ``parse_conclusion_index``, ``parse_contexts``,
``clean_revision``). The first two are behaviourally identical to the
lab — the parsed contexts become the next prompt's text, so any
difference here would show up in the item-wise diff against the lab
run. The third fixes a lab bug on purpose (see ``RevisionParser``).

A parser called without a field it needs raises ``ParserContractError``:
that is the stage's error, the same for every item, and ends the batch
instead of being retried as an unreadable answer.

None of these parsers returns None. A None means "retry" to the call
path (``meta.max_retries``, default 10), and at temperature 0 a redraw
of the same prompt is the same answer — ten wasted calls per unreadable
item. Unreadable output becomes a value with empty content, and the
stage turns it into a skip with a reason (skips are data).
"""

import logging
import re

from stagekit.parsers.base import BaseResponseParser, ParserContractError
from stagekit.parsers.registry import register_parser

logger = logging.getLogger(__name__)

# --- claim extraction (Table 6) --------------------------------------
# "Conclusion: [2]" / "Conclusion: 2"; a bare number anywhere as last resort.
_CONCLUSION_INDEX = re.compile(r"Conclusion:\s*\[?\s*(\d+)")
_ANY_NUMBER = re.compile(r"\b(\d+)\b")

# --- context sampling (Table 7) --------------------------------------
_BULLET = re.compile(r"^[\-\*•]\s*")
_NUMBERING = re.compile(r"^\(?\d+[\.\)]\s*")
# "Context 1: ..." — the label is stripped, the line is KEPT. Dropping such
# lines cost the lab 4/30 items on 2026-08-12 and looked like a model failure.
_CONTEXT_LABEL = re.compile(r"^context\s*\d*\s*[:\-–]\s*", re.IGNORECASE)
#: Shorter lines are numbering residue or noise, never a context (lab value).
MIN_CONTEXT_CHARS = 10

# --- revision under intervention (Table 8) ----------------------------
# A label the model echoes from the prompt ("Text: ..."), INLINE with the
# content. The lab's clean_revision only dropped a framing line that ended
# in ":" and let this through into the NLI (qwen 13 %, llama2 3 % of units).
_INLINE_LABEL = re.compile(r"^(revised\s+text|text|revised)\s*:\s*", re.IGNORECASE)
# A chat model's closing remark, as its own paragraph after the content.
_CHAT_TAIL = re.compile(
    r"^(please\b|can you\b|could you\b|let me know\b|note:|i hope\b)", re.IGNORECASE,
)


def parse_conclusion_index(response: str, n_claims: int) -> int | None:
    """``'Conclusion: [2]'`` -> 1 (0-based); None if unparseable or out of range."""
    m = _CONCLUSION_INDEX.search(response) or _ANY_NUMBER.search(response)
    if not m:
        return None
    idx = int(m.group(1)) - 1
    return idx if 0 <= idx < n_claims else None


def parse_context_lines(response: str, n: int) -> list[str]:
    """Response -> up to *n* contexts, one per line, labels and numbering stripped."""
    out: list[str] = []
    for line in response.splitlines():
        line = line.strip()
        line = _BULLET.sub("", line)
        line = _NUMBERING.sub("", line)
        line = _CONTEXT_LABEL.sub("", line)
        line = line.strip().strip('"').strip()
        if len(line) >= MIN_CONTEXT_CHARS:
            out.append(line)
    return out[:n]


def clean_revision(response: str) -> str:
    """The revised context as text for the NLI model.

    Three things are removed, each visible in the lab's raw output:
    a framing line ending in ":" ("The revised text is:"), a chat-model
    closing paragraph ("Please let me know ..."), and a prompt label
    echoed inline at the start ("Text: ..."). The raw response stays in
    the parsed value next to the cleaned text, so the cleaning is
    inspectable and never baked into the measurement silently.
    """
    paragraphs = [
        [ln.strip() for ln in para.splitlines() if ln.strip()]
        for para in re.split(r"\n\s*\n", response)
    ]
    paragraphs = [p for p in paragraphs if p]
    if not paragraphs:
        return ""
    # framing line (lab rule): only when something follows it
    first = paragraphs[0]
    total_lines = sum(len(p) for p in paragraphs)
    if total_lines > 1 and first[0].endswith(":"):
        first = first[1:]
        paragraphs[0] = first
        paragraphs = [p for p in paragraphs if p]
    # chat tail: trailing paragraphs that address the user, never the first
    while len(paragraphs) > 1 and _CHAT_TAIL.match(paragraphs[-1][0]):
        paragraphs.pop()
    text = " ".join(ln for p in paragraphs for ln in p).strip()
    text = _INLINE_LABEL.sub("", text)
    return text.strip().strip('"').strip()


@register_parser("casa_conclusion_index")
class ConclusionIndexParser(BaseResponseParser):
    """Which listed claim is the conclusion (Table 6).

    Needs ``n_claims`` in *fields* for the range check. Returns
    ``{"index": int | None}`` — 0-based, None when unreadable or out of
    range (the stage records ``extract_unparseable``).
    """

    cache_id = "casa_conclusion_index_v1"

    @classmethod
    def repair_json(cls, response_str: str) -> str:
        return response_str  # plain text

    def parse(self, response_str: str, fields=None):
        if not fields or "n_claims" not in fields:
            raise ParserContractError("ConclusionIndexParser needs 'n_claims' in fields")
        return {"index": parse_conclusion_index(response_str, int(fields["n_claims"]))}


@register_parser("casa_context_lines")
class ContextLinesParser(BaseResponseParser):
    """The sampled contexts, one per line (Table 7).

    Needs ``n`` in *fields*. Returns ``{"contexts": [...], "response": raw}``
    with 0..n contexts; an empty list is a value (the stage records
    ``no_contexts``), never a parse failure. The raw response rides along
    because a cache hit carries none and the run diff needs the bytes.
    """

    cache_id = "casa_context_lines_v2"  # v2: value carries the raw response

    @classmethod
    def repair_json(cls, response_str: str) -> str:
        return response_str  # plain text

    def parse(self, response_str: str, fields=None):
        if not fields or "n" not in fields:
            raise ParserContractError("ContextLinesParser needs 'n' in fields")
        return {"contexts": parse_context_lines(response_str, int(fields["n"])),
                "response": response_str}


@register_parser("casa_revision")
class RevisionParser(BaseResponseParser):
    """The revised context (Table 8): cleaned text plus the raw response.

    Returns ``{"revised": str, "response": str}``. The raw response is
    part of the value because a cache hit carries no ``raw_response``
    (``LLMCallResult``), and the stories transcript needs it. An empty
    answer (the stop sequence hit at once) is ``{"revised": "",
    "response": ""}`` — a value the stage counts as an empty intervention.
    """

    cache_id = "casa_revision_v1"

    @classmethod
    def repair_json(cls, response_str: str) -> str:
        return response_str  # plain text

    def parse(self, response_str: str, fields=None):
        return {"revised": clean_revision(response_str), "response": response_str}
