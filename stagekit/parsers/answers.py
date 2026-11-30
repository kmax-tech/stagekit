"""Parsers for plain-text answers, kept as the model gave them: never repaired.

``answer_text`` wraps the text; ``ab_letter`` reads one of two letters by a
strict rule. Both override ``repair_json`` to return their input, so an
answer is never changed before it is read (``BaseResponseParser.repair_answer``).
"""

from __future__ import annotations

import re
from typing import Any

from stagekit.parsers.base import BaseResponseParser
from stagekit.parsers.registry import register_parser

#: The whole answer is A or B, optionally in markdown emphasis or quotes and
#: followed by punctuation: `A`, `**B**`, `A.`, `'B'!`. Upper case only.
#: The rule of argmining27's experiment 11 (lib/scenario_rating.py:35).
BARE_LETTER = re.compile(r"""[*_`'"]*([AB])[*_`'"]*[.,:;!]*[*_`'"]*""")


@register_parser("answer_text")
class AnswerTextParser(BaseResponseParser):
    """The answer as the model gave it: ``{"answer": <text>}``, nothing stripped."""

    cache_id = "answer_text_v1"

    @classmethod
    def repair_json(cls, response_str: str) -> str:
        """Plain text: nothing to repair."""
        return response_str

    def parse(self, response_str: str, fields: dict[str, Any] | None = None) -> dict[str, str]:
        """Wrap the text; an empty answer is an answer."""
        return {"answer": response_str}


@register_parser("ab_letter")
class ABLetterParser(BaseResponseParser):
    """The letter an A/B answer gives: ``{"letter": "A" | "B" | None}``.

    A or B only when the whole answer, stripped of surrounding white space,
    is that letter — markdown emphasis, quotes and trailing punctuation
    around it allowed: ``**B**``, ``'B'!``, ``A.`` (``BARE_LETTER``);
    anything else — a sentence, lower case,
    "Answer: A", an empty answer — is None, an unreadable answer and no
    failed call. A different reading rule is a research decision: register
    a parser of your own with the same ``{"letter": ...}`` shape.
    """

    cache_id = "ab_letter_v1"

    @classmethod
    def repair_json(cls, response_str: str) -> str:
        """Plain text: nothing to repair."""
        return response_str

    def parse(self, response_str: str, fields: dict[str, Any] | None = None) -> dict[str, str | None]:
        """``{"letter": "A"}`` or ``{"letter": "B"}`` for a bare letter, else ``{"letter": None}``."""
        match = BARE_LETTER.fullmatch(response_str.strip())
        return {"letter": match.group(1) if match else None}
