"""Parsers of the query chain: one JSON object per answer, one field read.

All four read leniently (``parse_json_lenient``: the whole answer as JSON,
else the last line starting with ``{``) and return None for an answer
without the field, with an empty text, or, for the verdict, with a label
other than the two allowed.
"""

from typing import ClassVar

from stagekit.parsers.base import BaseResponseParser, parse_json_lenient
from stagekit.parsers.registry import register_parser

#: the two labels the classification prompt allows
VERDICT_LABELS = ("fallacy", "non-fallacy")


class _OneTextParser(BaseResponseParser):
    """Reads the non-empty string under ``answer_key`` and returns it as ``{value_key: text}``."""

    answer_key: ClassVar[str]
    value_key: ClassVar[str]

    def parse(self, response_str: str, fields=None):
        return parse_json_lenient(response_str, self._extract_candidate, parser_name=type(self).__name__)

    def _extract_candidate(self, obj) -> dict | None:
        text = obj.get(self.answer_key)
        if isinstance(text, str) and text.strip():
            return {self.value_key: text.strip()}
        return None


@register_parser("jeong_counterargument")
class CounterargumentParser(_OneTextParser):
    """Step 1, variant cg: ``{"counterargument": "..."}`` -> ``{"augmentation": "..."}``."""

    cache_id = "jeong_counterargument_v1"
    answer_key = "counterargument"
    value_key = "augmentation"


@register_parser("jeong_explanation")
class ExplanationParser(_OneTextParser):
    """Step 1, variant ex: ``{"explanation": "..."}`` -> ``{"augmentation": "..."}``."""

    cache_id = "jeong_explanation_v1"
    answer_key = "explanation"
    value_key = "augmentation"


@register_parser("jeong_query")
class QueryParser(_OneTextParser):
    """Step 2: ``{"query": "<one question>"}``."""

    cache_id = "jeong_query_v1"
    answer_key = "query"
    value_key = "query"


@register_parser("jeong_verdict")
class VerdictParser(BaseResponseParser):
    """Step 3: ``{"fallacy_status": "fallacy" | "non-fallacy"}``, the label lowercased."""

    cache_id = "jeong_verdict_v1"

    def parse(self, response_str: str, fields=None):
        return parse_json_lenient(response_str, self._extract_candidate, parser_name=type(self).__name__)

    def _extract_candidate(self, obj) -> dict | None:
        label = obj.get("fallacy_status")
        if isinstance(label, str) and label.lower() in VERDICT_LABELS:
            return {"fallacy_status": label.lower()}
        return None
