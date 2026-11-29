"""Prompt templates and their rendering, in one of two placeholder styles.

``"dollar"`` (the default): ``string.Template`` — ``$name`` or ``${name}``
is a field, ``$$`` a literal dollar sign, braces are plain text.
``"format"``: ``str.format`` — ``{name}`` is a field, ``{{`` and ``}}``
are literal braces, a dollar sign is plain text; what labkit protocols and
their experiments write, so a template file can be a protocol's Prompt
block word for word. A field is a plain name in either style.
"""

import hashlib
import string
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, get_args

PlaceholderStyle = Literal["dollar", "format"]
PLACEHOLDER_STYLES: tuple[str, ...] = get_args(PlaceholderStyle)


def placeholders(template_str: str, style: PlaceholderStyle) -> list[str]:
    """The field names TEMPLATE_STR's placeholders name in STYLE, sorted, each once.

    Raises:
        ValueError: For an unknown style, or a template the style cannot
            render: a ``$`` that is no placeholder (dollar), an unmatched
            brace, or a ``{}`` / ``{0}`` / ``{a.b}`` / ``{a[0]}`` placeholder
            that is no plain field name (format).
    """
    if style == "dollar":
        parsed = string.Template(template_str)
        if not parsed.is_valid():
            raise ValueError("a '$' that is no placeholder (write '$$')")
        return sorted(set(parsed.get_identifiers()))
    if style == "format":
        try:
            names = [f for _, f, _, _ in string.Formatter().parse(template_str) if f is not None]
        except ValueError as exc:
            raise ValueError(f"not a str.format template: {exc} (write '{{{{' or '}}}}' for a brace)") from exc
        not_names = sorted({n for n in names if not n.isidentifier()})
        if not_names:
            raise ValueError(f"placeholders that are no field name: {['{' + n + '}' for n in not_names]}")
        return sorted(set(names))
    raise ValueError(f"placeholder style {style!r} is none of {list(PLACEHOLDER_STYLES)}")


@dataclass
class PromptTemplate:
    """A named prompt text whose placeholders a call fills (``PromptRenderer``).

    Attributes:
        required_fields: The fields its placeholders name (``placeholders``);
            ``check_prompt`` refuses a list that differs.
        placeholder_style: ``"dollar"`` or ``"format"`` (module docstring).
    """

    name: str
    template_str: str
    required_fields: List[str]
    placeholder_style: PlaceholderStyle = "dollar"

    @property
    def version(self) -> str:
        """The first 8 hex digits of the sha256 of the text — for ``"format"``
        of the style and the text, since the same text renders otherwise
        there; a dollar template's version is the text's alone, as every
        stored ``prompt_version`` was computed."""
        keyed = self.template_str if self.placeholder_style == "dollar" else f"format\0{self.template_str}"
        return hashlib.sha256(keyed.encode()).hexdigest()[:8]

    @property
    def literal_text(self) -> str:
        """The text with its literal braces as the model sees them, placeholders
        as written: a format template's ``{{`` and ``}}`` become ``{`` and
        ``}``; a dollar template's text unchanged. What the parser's check for
        an echoed example reads (``BaseResponseParser._is_template_example``)."""
        if self.placeholder_style == "dollar":
            return self.template_str
        return "".join(
            literal + ("" if field is None else "{" + field + "}")
            for literal, field, _, _ in string.Formatter().parse(self.template_str)
        )


class PromptRenderer:
    @staticmethod
    def render(template: PromptTemplate, fields: Dict[str, Any]) -> str:
        """TEMPLATE with its placeholders filled from FIELDS, in its style.

        Raises:
            ValueError: When a required field is missing or None, or a
                placeholder names a field FIELDS lacks.
        """
        missing = [
            key for key in template.required_fields
            if key not in fields or fields[key] is None
        ]
        if missing:
            raise ValueError(
                f"Missing required fields for template: {missing}\n"
                f"Provided fields: {list(fields.keys())}"
            )

        try:
            if template.placeholder_style == "format":
                return template.template_str.format(**fields)
            return string.Template(template.template_str).substitute(fields)
        except KeyError as e:
            raise ValueError(
                f"Template placeholder missing in fields: {e}\n"
                f"Provided fields: {list(fields.keys())}"
            ) from e
