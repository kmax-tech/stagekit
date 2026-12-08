"""Parsers for the three LLM steps of CASA (plain text, not JSON).

Ported from the counterfactual-worlds lab area 06-casa-repro
(``scripts/casa.py``: ``parse_conclusion_index``, ``parse_contexts``,
``clean_revision``). The first two are behaviourally identical to the
lab — the parsed contexts become the next prompt's text, so any
difference here would show up in the item-wise diff against the lab
run. The third fixes a lab bug on purpose (see ``RevisionParser``).

Two further parsers read the answers of a chat model
(``casa_context_lines_chat``, ``casa_revision_chat``): the prompts are
the same, the answer comes with a Markdown heading, remarks after the
text, or as a refusal. They are a deviation from the published method in
how an answer is read, chosen per stage in the config, and leave the two
parsers above untouched (the stored reproduction runs keep their ids).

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
from typing import NamedTuple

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


# --- chat answers (a model that answers in Markdown) ---------------------
# Every rule below was read off answers of claude-haiku-4-5 through the
# claude CLI (2026-12-07; tests/fixtures/casa/chat-answers-claude-haiku-4-5.jsonl).
_MD_HEADING = re.compile(r"^#{1,6}\s")
_MD_RULE = re.compile(r"^(-{3,}|\*{3,}|_{3,})$")
_MD_LIST_ITEM = re.compile(r"^([\-\*•]|\(?\d+[\.\)])\s")
# A line that is nothing but a short bold label ("**Context 1: Urgency**").
# A whole paragraph set in bold is text, and so is a bold sentence: a label
# does not end in ".", "!" or "?".
_BARE_BOLD_LABEL = re.compile(r"\*\*[^*]{0,59}[^*.!?]\*\*:?")
# The one heading a revision may open with: "# Revised Text", "## Revised version:".
_REVISION_HEADING = re.compile(r"^#{1,6}\s*revised\s+(text|version)\s*:?$", re.IGNORECASE)
# A remark of the model about its revision, opening a paragraph after the
# text: a label with a colon ("**Note:**", "**Changes made:**", "Note:"),
# or a sentence about the revision or to the user. "Note that ..." has no
# colon after the label and is text.
_REMARK_LABEL = re.compile(
    r"^\*{0,2}[^*:\n]{0,30}\b(notes?|changes?|revised|revisions?|alternatives?)\b[^*:\n]{0,30}:",
    re.IGNORECASE,
)
_REMARK_SENTENCE = re.compile(
    r"^\*?(the|this) revision\b|^would you like\b|^alternatively\b|^if you(['’]d| would)\b", re.IGNORECASE,
)
# A refusal or a question back instead of a text: "I can't revise the text
# ...", "I appreciate the task, but ...". The second half keeps a text in
# the first person ("I can't stand the heat") from counting as one.
_REFUSAL = re.compile(
    r"^I\s+(can(no|['’])t|am\s+(unable|not\s+able)\s+to|['’]m\s+(unable|not\s+able)\s+to|won['’]t|"
    r"appreciate|notice|need\s+to|should)\b"
    r".{0,120}?\b(revis\w*|request\w*|task|statement|help|assist|comply|fulfil\w*|clarify)\b",
    re.IGNORECASE,
)

#: Why ``clean_chat_revision`` returned no text.
UNREADABLE_REASONS = ("empty", "refusal", "unrecognized_frame")


class CleanedRevision(NamedTuple):
    """A chat model's revision as read by ``clean_chat_revision``.

    Attributes:
        text: The revised context; "" when the answer is unreadable.
        unreadable: None, or one of ``UNREADABLE_REASONS``.
    """

    text: str
    unreadable: str | None


def _is_remark(line: str) -> bool:
    return bool(_REMARK_LABEL.match(line) or _REMARK_SENTENCE.match(line) or _CHAT_TAIL.match(line))


def _paragraphs(text: str) -> list[list[str]]:
    """Non-empty paragraphs of *text*, each as its stripped non-empty lines."""
    paragraphs = [[ln.strip() for ln in para.splitlines() if ln.strip()] for para in re.split(r"\n\s*\n", text)]
    return [p for p in paragraphs if p]


def parse_chat_context_lines(response: str) -> list[str]:
    """Every context a chat answer holds, one per line, Markdown frame removed.

    Dropped: Markdown headings, horizontal rules, a line ending in ":"
    (an introduction or a bare label), and everything after a rule that
    follows the first context (the model's closing remark). Emphasis
    markers (``**``) are removed, their words kept; bullets, numbering and
    a "Context 1:" label are stripped as in ``parse_context_lines``.

    Returns:
        All contexts read, in order; the caller cuts to the number asked for.
    """
    out: list[str] = []
    for raw_line in response.splitlines():
        line = raw_line.strip()
        if _MD_RULE.match(line):
            if out:
                break  # what follows the contexts is a remark
            continue
        if _MD_HEADING.match(line):
            continue
        line = line.replace("**", "")
        line = _BULLET.sub("", line)
        line = _NUMBERING.sub("", line)
        line = _CONTEXT_LABEL.sub("", line)
        line = line.strip().strip('"').strip()
        if line.endswith(":"):
            continue
        if len(line) >= MIN_CONTEXT_CHARS:
            out.append(line)
    return out


# Several versions of the revision in one answer (Gemma-3-27B through vLLM,
# 2026-12-07; tests/fixtures/casa/chat-answers-gemma3-27b.jsonl): labels
# "**Option 1 (Direct Integration):**", "**Option 2: Subtle**", or two
# versions with a line "**OR**" between them.
_OPTION_LABEL = re.compile(r"^\*\*Option\s*(\d+)\b[^\n]*?\*\*:?\s*(.*)$")
_BOLD_OR = re.compile(r"^\*\*OR\*\*$")
_BLOCKQUOTE = re.compile(r"^>\s*")


def first_version(response: str) -> str | None:
    """The first of several versions a revision answer offers, or None.

    The choice goes by position, never by content (decided 2026-12-08:
    of several versions the first is the revision). Two forms count as
    several versions:

    - a line labelled "**Option 1 …**" and a later line labelled
      "**Option 2 …**". The first version is the text on the label's own
      line, or else the one paragraph after it; list items after that
      paragraph are its explanation. Anything else between the two labels
      (a second paragraph, a heading) is not guessed at: None.
    - a line "**OR**" with exactly one paragraph before it.

    Returns:
        The first version as written (a blockquote mark removed), still to
        be cleaned by ``clean_chat_revision``; None when the answer does
        not offer several versions in one of the two forms.
    """
    lines = [ln.strip() for ln in response.splitlines()]
    labels = [(i, m) for i, ln in enumerate(lines) if (m := _OPTION_LABEL.match(ln))]
    first = next(((i, m) for i, m in labels if m.group(1) == "1"), None)
    if first is not None:
        start, label = first
        second = next((i for i, m in labels if i > start and m.group(1) == "2"), None)
        if second is None:
            return None
        between = _paragraphs("\n".join(lines[start + 1:second]))
        on_label_line = label.group(2).strip()
        if on_label_line:
            texts, rest = [on_label_line], [ln for para in between for ln in para]
        elif between:
            texts, rest = between[0][:1], between[0][1:] + [ln for para in between[1:] for ln in para]
        else:
            return None
        if any(not _MD_LIST_ITEM.match(ln) for ln in rest):
            return None
        return _BLOCKQUOTE.sub("", texts[0]).strip()
    separators = [i for i, ln in enumerate(lines) if _BOLD_OR.match(ln)]
    if separators:
        before = _paragraphs("\n".join(lines[:separators[0]]))
        if len(before) == 1 and len(before[0]) == 1:
            return _BLOCKQUOTE.sub("", before[0][0]).strip()
    return None


def clean_chat_revision(response: str) -> CleanedRevision:
    """A chat model's revision as text for the NLI model, or the reason it has none.

    Only frame that is recognised is removed; an answer with anything else
    around the text is unreadable rather than guessed at. In order:

    1. The answer is cut at its first horizontal rule. Every part after a
       rule has to open with a remark (``_REMARK_LABEL``,
       ``_REMARK_SENTENCE``), else ``unrecognized_frame``.
    2. A heading at the start has to be "Revised Text" / "Revised
       version" and is dropped; any other heading is ``unrecognized_frame``.
    3. A first paragraph that refuses or asks back is ``refusal``.
    4. A first line ending in ":" with text after it is dropped (the lab's
       framing-line rule), then paragraphs at the end that open with a
       remark, never the first.
    5. Nothing left is ``empty``; a heading, a list item or a bare bold
       label left in the text is ``unrecognized_frame``.
    6. The paragraphs are joined by a space, emphasis markers and a
       leading "Text:" label removed.
    """
    parts: list[list[str]] = [[]]
    for line in response.splitlines():
        if _MD_RULE.match(line.strip()):
            parts.append([])
        else:
            parts[-1].append(line)
    # 1
    for later in parts[1:]:
        opening = next((ln.strip() for ln in later if ln.strip()), "")
        if opening and not _is_remark(opening):
            return CleanedRevision("", "unrecognized_frame")
    paragraphs = _paragraphs("\n".join(parts[0]))
    # 2
    if paragraphs and _MD_HEADING.match(paragraphs[0][0]):
        if not _REVISION_HEADING.match(paragraphs[0][0]):
            return CleanedRevision("", "unrecognized_frame")
        paragraphs[0] = paragraphs[0][1:]
        paragraphs = [p for p in paragraphs if p]
    # 3
    if paragraphs and _REFUSAL.match(paragraphs[0][0]):
        return CleanedRevision("", "refusal")
    # 4
    if sum(len(p) for p in paragraphs) > 1 and paragraphs[0][0].endswith(":"):
        paragraphs[0] = paragraphs[0][1:]
        paragraphs = [p for p in paragraphs if p]
    while len(paragraphs) > 1 and _is_remark(paragraphs[-1][0]):
        paragraphs.pop()
    # 5
    if not paragraphs:
        return CleanedRevision("", "empty")
    lines = [ln for p in paragraphs for ln in p]
    if any(_MD_HEADING.match(ln) or _MD_LIST_ITEM.match(ln) or _BARE_BOLD_LABEL.fullmatch(ln) for ln in lines):
        return CleanedRevision("", "unrecognized_frame")
    # 6
    text = " ".join(lines).replace("**", "").strip()
    text = _INLINE_LABEL.sub("", text).strip().strip('"').strip()
    return CleanedRevision(text, None) if text else CleanedRevision("", "empty")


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



@register_parser("casa_context_lines_chat")
class ChatContextLinesParser(BaseResponseParser):
    """The sampled contexts of a chat model's answer (``parse_chat_context_lines``).

    Needs ``n`` in *fields*. Returns ``{"contexts": [...], "n_read": int,
    "response": raw}``: at most n contexts, and how many the answer held
    before the cut. An empty list is a value, as in ``ContextLinesParser``.
    """

    cache_id = "casa_context_lines_chat_v1"

    @classmethod
    def repair_json(cls, response_str: str) -> str:
        return response_str  # plain text

    def parse(self, response_str: str, fields=None):
        if not fields or "n" not in fields:
            raise ParserContractError("ChatContextLinesParser needs 'n' in fields")
        contexts = parse_chat_context_lines(response_str)
        return {"contexts": contexts[: int(fields["n"])], "n_read": len(contexts), "response": response_str}


@register_parser("casa_revision_chat")
class ChatRevisionParser(BaseResponseParser):
    """The revised context of a chat model's answer (``clean_chat_revision``).

    Returns ``{"revised": str, "unreadable": str | None, "first_of_several":
    bool, "response": raw}``. With ``unreadable`` set (one of
    ``UNREADABLE_REASONS``) ``revised`` is "" and ``casa_intervene``
    records a skip instead of a unit, so the answer never reaches the NLI
    model. ``first_of_several`` is True when the answer offered several
    versions and ``revised`` is the first (``first_version``).
    """

    cache_id = "casa_revision_chat_v2"  # v2: of several versions the first is read

    @classmethod
    def repair_json(cls, response_str: str) -> str:
        return response_str  # plain text

    def parse(self, response_str: str, fields=None):
        first = first_version(response_str)
        cleaned = clean_chat_revision(first if first is not None else response_str)
        return {"revised": cleaned.text, "unreadable": cleaned.unreadable,
                "first_of_several": first is not None, "response": response_str}
